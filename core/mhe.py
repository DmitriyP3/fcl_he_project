"""Threshold CKKS: every clinic holds a share of the secret key.

Thin wrapper around the `mhe` program (Go, Lattigo v6 multiparty package);
build it with `python scripts/build_mhe.py`.

The collective public key is assembled from public key shares, so nobody
holds the full secret key. A ciphertext is decrypted jointly: each clinic
issues a decryption share smudged with Gaussian noise (noise flooding), and
the shares of t clinics (t-out-of-N, default N-out-of-N) are combined.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .crypto import CommStats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def binary() -> str:
    """Path to the mhe executable, or an empty string if it is not built."""
    for name in ("mhe.exe", "mhe"):
        p = os.path.join(ROOT, "mhe", name)
        if os.path.isfile(p):
            return p
    return shutil.which("mhe") or ""


def available() -> bool:
    return bool(binary())


def helper(name: str) -> str:
    """Path to a helper program built next to mhe ("pairmask" or "cancel"), or an empty string."""
    for f in (f"mhe_{name}.exe", f"mhe_{name}"):
        p = os.path.join(ROOT, "mhe", f)
        if os.path.isfile(p):
            return p
    return ""


def run_helper(name: str, *args) -> str:
    exe = helper(name)
    if not exe:
        raise RuntimeError(f"mhe_{name} is not built: python scripts/build_mhe.py")
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"mhe_{name}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()


def run(*args) -> str:
    exe = binary()
    if not exe:
        raise RuntimeError("mhe is not built: python scripts/build_mhe.py")
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"mhe {args[0]}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()


def write_vec(path: str, v: np.ndarray) -> None:
    np.asarray(v, dtype="<f8").tofile(path)


def read_vec(path: str) -> np.ndarray:
    return np.fromfile(path, dtype="<f8").astype(np.float64)


class ThresholdAggregator:
    """Same interface as crypto.Aggregator with the key split between clinics.

    All parties are simulated on one machine; each works in its own directory
    and talks to the others only through files.

    threshold  number of clinics needed to decrypt (t-out-of-N); None means all.
    offline    clinics that sent their update but do not take part in decryption.
    log_scale  log2 of the CKKS scale; log_smudge is log2 of the standard deviation
               of the smudging noise in a decryption share. That noise reaches the
               decrypted value scaled by 2^(log_smudge - log_scale), so strong
               smudging needs a large scale.
    """

    def __init__(self, n_parties: int, log_smudge: int = 64, log_scale: int = 100,
                 workdir: str = None, threshold: int = None, offline=(), sign: bool = False):
        self.n = n_parties
        self.log_smudge = log_smudge
        self.log_scale = log_scale
        self.t = threshold or n_parties
        self.offline = set(offline)
        online = [i for i in range(n_parties) if i not in self.offline]
        if len(online) < self.t:
            raise ValueError(f"{len(online)} clinics online, {self.t} needed to decrypt")
        self.active = online[:self.t]
        self._own = workdir is None
        self.dir = workdir or tempfile.mkdtemp(prefix="mhe_")
        self.stats = CommStats()
        self.real_ckks = True
        self.drift_abs_max = 0.0
        self.drift_l2_sum = 0.0
        self.share_bytes = 0
        self.keygen_ms = 0.0
        t0 = time.perf_counter()
        run("setup", "-dir", self.dir, "-parties", n_parties, "-logsmudge", log_smudge,
            "-logscale", log_scale, "-threshold", self.t)
        for i in range(n_parties):
            run("keyshare", "-dir", self.dir, "-state", self._state(i), "-party", i)
        run("combinekeys", "-dir", self.dir)
        if sign:      # signing keys first: they also sign the box keys that Shamir shares are sealed for
            for i in range(n_parties):
                run("signkey", "-dir", self.dir, "-state", self._state(i), "-party", i)
            for i in range(n_parties):   # one machine: the folder is trusted at setup (clinic_tool needs fingerprints)
                run("pin", "-dir", self.dir, "-state", self._state(i), "-trust-dir")
        if self.t < n_parties:
            for i in range(n_parties):
                run("tsharegen", "-dir", self.dir, "-state", self._state(i))
            for i in range(n_parties):
                run("tsharecombine", "-dir", self.dir, "-state", self._state(i))
        # signed updates: every clinic signs its ciphertext with Ed25519 for (clinic, round); before any
        # decryption share the clinics check every signature and that the server's sum is exactly the
        # sum of the verified ciphertexts, so the server cannot substitute, duplicate or replay updates
        self.sign = sign
        self.round = 0
        self.verified = 0
        self.keygen_ms = (time.perf_counter() - t0) * 1000

    @staticmethod
    def sig_context(party: int, rnd: int) -> str:
        return f"update|party={party}|round={rnd}"

    def _state(self, i: int) -> str:
        return os.path.join(self.dir, f"clinic{i}")

    def _f(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def aggregate(self, updates: list[np.ndarray]) -> np.ndarray:
        if len(updates) != self.n:
            raise ValueError(f"expected {self.n} updates, got {len(updates)}")
        t0 = time.perf_counter()
        self.round += 1
        cts = []
        for i, u in enumerate(updates):
            write_vec(self._f(f"u{i}.f64"), u)
            run("encrypt", "-dir", self.dir, "-in", self._f(f"u{i}.f64"), "-out", self._f(f"u{i}.ct"))
            os.remove(self._f(f"u{i}.f64"))
            if self.sign:
                run("sign", "-state", self._state(i), "-in", self._f(f"u{i}.ct"),
                    "-context", self.sig_context(i, self.round), "-out", self._f(f"u{i}.sig"))
            cts.append(self._f(f"u{i}.ct"))
        t1 = time.perf_counter()
        run("add", "-dir", self.dir, "-out", self._f("sum.ct"), *cts)
        t2 = time.perf_counter()
        if self.sign:
            self.verify_round(cts)
        shares = []
        extra = (["-active", ",".join(map(str, self.active))] if self.t < self.n else [])
        for k, i in enumerate(self.active):
            run("decshare", "-dir", self.dir, "-state", self._state(i),
                "-in", self._f("sum.ct"), "-out", self._f(f"share{k}.bin"), *extra)
            shares.append(self._f(f"share{k}.bin"))
        run("combinedec", "-dir", self.dir, "-in", self._f("sum.ct"),
            "-out", self._f("sum.f64"), *shares)
        t3 = time.perf_counter()
        total = read_vec(self._f("sum.f64"))
        up = sum(os.path.getsize(c) for c in cts)
        down = os.path.getsize(self._f("sum.ct")) * self.n
        self.share_bytes = os.path.getsize(shares[0])
        self.stats.add_round(up, down, (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
        self.stats.ciphertexts_per_client_per_round = int(np.ceil(len(updates[0]) / 4096))
        exact = np.sum(np.stack(updates, axis=0), axis=0)
        err = total - exact
        self.drift_abs_max = max(self.drift_abs_max, float(np.abs(err).max()))
        self.drift_l2_sum += float(np.sqrt(np.sum(err * err)))
        return total / self.n

    def verify_round(self, cts: list[str]) -> None:
        """Checks of the clinics before they issue decryption shares: a valid signature of every clinic
        for this round, one update per clinic, and the server's sum equal to the sum of these updates."""
        if len(cts) != self.n:
            raise RuntimeError(f"expected updates of {self.n} clinics, got {len(cts)}")
        for i, ct in enumerate(cts):
            run("verify", "-dir", self.dir, "-state", self._state(i), "-party", i, "-in", ct,
                "-context", self.sig_context(i, self.round), "-sig", self._f(f"u{i}.sig"))
        run("add", "-dir", self.dir, "-out", self._f("check.ct"), *cts)
        with open(self._f("check.ct"), "rb") as a, open(self._f("sum.ct"), "rb") as b:
            if a.read() != b.read():
                raise RuntimeError("the server's sum is not the sum of the signed updates")
        self.verified += 1

    def partial_decrypt(self, k: int) -> np.ndarray:
        """Decrypt the last sum with only the first k shares."""
        run("combinedec", "-dir", self.dir, "-in", self._f("sum.ct"), "-out", self._f("partial.f64"),
            "-allow-partial", *[self._f(f"share{i}.bin") for i in range(k)])
        return read_vec(self._f("partial.f64"))

    def backend_name(self) -> str:
        return "threshold-ckks-lattigo"

    def scheme(self) -> str:
        return f"{self.t}-of-{self.n}"

    def server_has_secret_key(self) -> bool:
        return False

    def drift_summary(self) -> dict:
        r = max(1, self.stats.n_rounds)
        return {"drift_abs_max": self.drift_abs_max, "drift_l2_per_round": self.drift_l2_sum / r,
                "error_amplify": 1.0, "log_smudge": self.log_smudge, "log_scale": self.log_scale}

    def close(self) -> None:
        if self._own:
            shutil.rmtree(self.dir, ignore_errors=True)
