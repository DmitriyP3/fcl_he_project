#!/usr/bin/env python3
"""Демонстрация работы системы для защиты: веб-интерфейс на http://127.0.0.1:8800

Три клиники последовательно, задача за задачей, обучают классификатор медицинских снимков. Снимки не покидают
клиник: каждая клиника считает суммы G = Σffᵀ, C = Σfyᵀ и число снимков n по признакам замороженного ViT-Small,
шифрует их пороговым CKKS (Lattigo, mhe/), сервер складывает шифртексты без секретного ключа, клиники вместе
расшифровывают только сумму и строят классификатор LDA. Всё настоящее: признаки MedMNIST+ из data/, ключи и
шифртексты из mhe.exe. Видеокарта не нужна.

    python apps/demo/server.py            # откроет браузер
    python apps/demo/server.py --no-browser --port 8800
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (ROOT, os.path.join(ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("FCL_PROFILE", "v2")

from core import mhe  # noqa: E402
from core.analytic import client_stats, feature_map, lda_weights, pack, unpack  # noqa: E402

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
FEATURES = os.path.join(ROOT, "data", "features_primary_v2.npz")
N_CLINICS = 3
N_TASKS = 3
PUBLIC = 600                           # обучающих снимков вне клиник: эталон атаки, не-члены, калибровка
D = 384
LOG_SCALE, LOG_SMUDGE = 100, 64        # as the threshold mode of the experiments

DATASETS = {
    "blood": {"key": "karaganda_bloodmnist", "flag": "bloodmnist", "title": "Клетки крови (BloodMNIST)",
              "modality": "микроскопия мазка крови",
              "classes": ["базофил", "эозинофил", "эритробласт", "незрелый гранулоцит", "лимфоцит", "моноцит",
                          "нейтрофил", "тромбоцит"]},
    "path": {"key": "almaty_pathmnist", "flag": "pathmnist", "title": "Гистология толстой кишки (PathMNIST)",
             "modality": "гистология, окраска H&E",
             "classes": ["жировая ткань", "фон", "детрит", "лимфоциты", "слизь", "гладкая мышца",
                         "нормальная слизистая", "строма опухоли", "аденокарцинома"]},
}
CLINICS = ["Клиника 1", "Клиника 2", "Клиника 3"]


def log_line(log, text, **kw):
    log.append({"t": time.strftime("%H:%M:%S"), "text": text, **kw})


def fsize(path):
    return os.path.getsize(path)


def human(b):
    t = (f"{b / 1024 / 1024:.2f} МиБ" if b >= 1024 * 1024 else f"{b / 1024:.1f} КиБ" if b >= 1024
         else f"{b} Б")
    return t.replace(".", ",")


def auc(score, lab):
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s = np.asarray(score)[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = int(lab.sum())
    n0 = len(lab) - n1
    return float((r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc(score, lab, points=60):
    thr = np.quantile(score, np.linspace(1, 0, points))
    out = []
    for t in thr:
        pred = score >= t
        tpr = float((pred & (lab == 1)).sum() / max(1, (lab == 1).sum()))
        fpr = float((pred & (lab == 0)).sum() / max(1, (lab == 0).sum()))
        out.append([round(fpr, 4), round(tpr, 4)])
    return [[0.0, 0.0]] + out + [[1.0, 1.0]]


def det_equiv(ev, U, n, z):
    dl = 0.0
    for _ in range(2000):
        new = float((ev / (ev / (1 + dl) + z)).sum() / n)
        if abs(new - dl) < 1e-12:
            break
        dl = 0.5 * dl + 0.5 * new
    return (U / (ev / (1 + dl) + z)) @ U.T


def p2_predict(public, plug, n, lam):
    """Предсказатель P2 (experiments/leakage_law.py): AUC атаки на сумму n снимков только по эталонным снимкам."""
    S = public.T @ public / len(public)
    ev, U = np.linalg.eigh(S)
    ev = np.clip(ev, 1e-12, None)
    B = det_equiv(ev, U, n, lam / n) / n
    h = np.einsum("ij,jk,ik->i", plug, B, plug)
    return auc(np.r_[-h / (1 + h), -h], np.r_[np.ones(len(h)), np.zeros(len(h))].astype(int))


class Gallery:
    """Миниатюры тестовых снимков: те же снимки, по которым посчитаны признаки (seed 0, 800 тестовых)."""

    def __init__(self):
        self.items = {}
        self.ready = threading.Event()

    def load(self):
        try:
            import medmnist_images as MI
            from PIL import Image
            z = np.load(FEATURES, allow_pickle=True)
            for name, ds in DATASETS.items():
                yte = z[ds["key"] + "_yte"]
                split, n_all = MI.medmnist_split(ds["flag"], "test")
                idx = np.random.default_rng(0).choice(n_all, min(800, n_all), replace=False)
                rng = np.random.default_rng(7)
                pick = []
                for k in range(len(ds["classes"])):
                    rows = np.flatnonzero(yte == k)
                    pick += list(rng.choice(rows, min(4, len(rows)), replace=False))
                pick = sorted(pick)
                ims = MI.images(ds["flag"], "test", idx[pick], split)
                out = []
                for row, im in zip(pick, ims):
                    buf = io.BytesIO()
                    Image.fromarray(im).resize((112, 112)).save(buf, format="PNG")
                    out.append({"row": int(row), "label": int(yte[row]),
                                "png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
                self.items[name] = out
        except Exception:
            traceback.print_exc()
        finally:
            self.ready.set()


GALLERY = Gallery()


class Demo:
    def __init__(self):
        self.lock = threading.Lock()
        self.z = np.load(FEATURES, allow_pickle=True)
        self.reset()

    def reset(self):
        self.seq = getattr(self, "seq", 0)
        self.prog = {"stage": -1, "log": [], "seq": self.seq}
        self.dir = None
        self.ds = None
        self.task = 0

    # ------------------------------------------------------------------ consortium
    def setup(self, dataset, n, t):
        if dataset not in DATASETS:
            raise ValueError("неизвестный набор")
        n, t = int(n), int(t)
        if n not in (150, 300, 600) or t not in (2, 3):
            raise ValueError("число снимков 150 / 300 / 600, порог 2 или 3")
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)
        self.reset()
        ds = DATASETS[dataset]
        self.name, self.ds, self.n, self.t = dataset, ds, n, t
        K = len(ds["classes"])
        self.K = K
        Xtr = feature_map(self.z[ds["key"] + "_Xtr"])
        ytr = self.z[ds["key"] + "_ytr"].astype(int)
        self.Xte = feature_map(self.z[ds["key"] + "_Xte"])
        self.yte = self.z[ds["key"] + "_yte"].astype(int)
        rng = np.random.default_rng(2026)
        # задачи: новые диагнозы приходят группами классов
        order = list(range(K))
        self.task_classes = [sorted(order[k * K // N_TASKS:(k + 1) * K // N_TASKS]) for k in range(N_TASKS)]
        perm = rng.permutation(len(ytr))
        used = np.zeros(len(ytr), dtype=bool)
        reserve = perm[:PUBLIC]          # эталонные снимки: не попадают ни в одну клинику
        perm = perm[PUBLIC:]
        self.parts = {}               # (clinic, task) -> (F, y)
        per_task = n // N_TASKS
        for k, cls in enumerate(self.task_classes):
            pool = [i for i in perm if ytr[i] in cls and not used[i]]
            for c in range(N_CLINICS):
                take = np.array(pool[c * per_task:(c + 1) * per_task], dtype=int)
                used[take] = True
                self.parts[(c, k)] = (Xtr[take], ytr[take])
        used[reserve] = False
        rest = np.flatnonzero(~used)
        self.public = Xtr[rest]       # снимки, не попавшие ни в одну клинику: эталон для прогноза и не-члены
        self.public_y = ytr[rest]
        self._tcache = {}
        self.dir = tempfile.mkdtemp(prefix="fcl_demo_")
        self.srv = os.path.join(self.dir, "server")
        os.makedirs(self.srv)
        self.st = [os.path.join(self.dir, f"clinic{c}") for c in range(N_CLINICS)]
        log = []
        self.seq += 1
        self.prog = {"stage": 0, "log": log, "seq": self.seq}
        t0 = time.perf_counter()
        mhe.run("setup", "-dir", self.srv, "-parties", N_CLINICS, "-threshold", t, "-logscale", LOG_SCALE,
                "-logsmudge", LOG_SMUDGE)
        log_line(log, f"Параметры CKKS: кольцо 2¹³, масштаб 2^{LOG_SCALE}, шум сглаживания 2^{LOG_SMUDGE}; "
                      f"расшифровка {t} из {N_CLINICS}")
        keys = []
        for c in range(N_CLINICS):
            t1 = time.perf_counter()
            mhe.run("keyshare", "-dir", self.srv, "-state", self.st[c], "-party", c)
            keys.append({"clinic": CLINICS[c], "ms": round((time.perf_counter() - t1) * 1000),
                         "private": sorted(os.listdir(self.st[c]))})
            log_line(log, f"{CLINICS[c]}: создала свою долю секретного ключа (остаётся у неё) и публичную долю")
        mhe.run("combinekeys", "-dir", self.srv)
        log_line(log, "Сервер собрал общий публичный ключ из публичных долей. Секретного ключа у сервера нет.")
        if t < N_CLINICS:
            for c in range(N_CLINICS):
                mhe.run("tsharegen", "-dir", self.srv, "-state", self.st[c])
            for c in range(N_CLINICS):
                mhe.run("tsharecombine", "-dir", self.srv, "-state", self.st[c])
            log_line(log, f"Доли Шамира разосланы в зашифрованном виде: расшифровать смогут любые {t} клиники")
        self.G = np.zeros((D, D))
        self.C = np.zeros((D, K))
        self.cnt = np.zeros(K)
        self.own = [{"G": np.zeros((D, D)), "C": np.zeros((D, K)), "cnt": np.zeros(K)} for _ in range(N_CLINICS)]
        self.history = []
        srv_files = [{"name": f, "size": human(fsize(os.path.join(self.srv, f)))} for f in sorted(os.listdir(self.srv))]
        return {"log": log, "ms": round((time.perf_counter() - t0) * 1000), "keys": keys, "server_files": srv_files,
                "secret_on_server": any("secret" in f["name"] or f["name"].endswith(".key") for f in srv_files),
                "tasks": [{"k": k + 1, "classes": [ds["classes"][i] for i in cls]}
                          for k, cls in enumerate(self.task_classes)],
                "clinics": [{"name": CLINICS[c], "per_task": per_task} for c in range(N_CLINICS)],
                "dataset": {"title": ds["title"], "modality": ds["modality"], "K": K, "n": n, "t": t}}

    # ------------------------------------------------------------------ one task
    def _vec(self, F, y):
        G, C = client_stats(F, y, self.K)
        cnt = np.bincount(y, minlength=self.K).astype(float)
        return np.concatenate([pack(G, C), cnt]), G, C, cnt

    def _acc(self, G, C, cnt, seen):
        W, b = lda_weights(G, C, cnt)
        m = np.isin(self.yte, seen)
        pred = np.argmax(self.Xte[m] @ W + b, axis=1)
        return float((pred == self.yte[m]).mean())

    def run_task(self):
        if self.dir is None:
            raise ValueError("сначала создайте консорциум")
        if self.task >= N_TASKS:
            raise ValueError("все задачи уже пройдены")
        k = self.task
        r = k + 1
        log = []
        self.seq += 1
        self.prog = {"stage": 0, "log": log, "seq": self.seq}
        vecs, cts, plains = [], [], []
        enc_ms = []
        for c in range(N_CLINICS):
            F, y = self.parts[(c, k)]
            v, G, C, cnt = self._vec(F, y)
            o = self.own[c]
            o["G"] += G
            o["C"] += C
            o["cnt"] += cnt
            plains.append(v)
            fin = os.path.join(self.st[c], f"upd_r{r}.f64")
            mhe.write_vec(fin, v)
            self.prog["stage"] = 1
            ct = os.path.join(self.srv, f"upd_{c}_r{r}.ct")
            t1 = time.perf_counter()
            mhe.run("encrypt", "-dir", self.srv, "-in", fin, "-out", ct)
            enc_ms.append((time.perf_counter() - t1) * 1000)
            os.remove(fin)
            cts.append(ct)
            head = open(ct, "rb").read(4096)[1024:1024 + 48].hex()
            vecs.append({"clinic": CLINICS[c], "images": int(len(y)),
                         "classes": [self.ds["classes"][i] for i in sorted(set(y.tolist()))],
                         "values": int(len(v)), "plain_bytes": human(len(v) * 8), "ct_bytes": human(fsize(ct)),
                         "ct_hex": " ".join(head[i:i + 2] for i in range(0, len(head), 2)),
                         "enc_ms": round(enc_ms[-1])})
            nv = f"{len(v):,}".replace(",", " ")
            log_line(log, f"{CLINICS[c]}: {len(y)} снимков → суммы G (384×384), C (384×{self.K}), n → "
                          f"{nv} чисел → шифртекст {human(fsize(ct))}")
        self.prog["stage"] = 2
        t1 = time.perf_counter()
        total_ct = os.path.join(self.srv, f"sum_r{r}.ct")
        mhe.run("add", "-dir", self.srv, "-out", total_ct, *cts)
        add_ms = (time.perf_counter() - t1) * 1000
        log_line(log, f"Сервер сложил {N_CLINICS} шифртекста, не расшифровывая их ({add_ms:.0f} мс)")
        active = list(range(self.t))
        extra = ["-active", ",".join(map(str, active))] if self.t < N_CLINICS else []
        shares = []
        self.prog["stage"] = 3
        t1 = time.perf_counter()
        for c in active:
            sh = os.path.join(self.srv, f"share_{c}_r{r}.bin")
            mhe.run("decshare", "-dir", self.srv, "-state", self.st[c], "-in", total_ct, "-out", sh, *extra)
            shares.append(sh)
            log_line(log, f"{CLINICS[c]}: выдала долю расшифровки с шумом сглаживания ({human(fsize(sh))})")
        out = os.path.join(self.st[0], f"sum_r{r}.f64")
        mhe.run("combinedec", "-dir", self.srv, "-in", total_ct, "-out", out, *shares)
        dec_ms = (time.perf_counter() - t1) * 1000
        total = mhe.read_vec(out)[:len(plains[0])]
        exact = np.sum(plains, axis=0)
        err = float(np.abs(total - exact).max() / np.abs(exact).max())
        log_line(log, f"Расшифрована только сумма трёх клиник; отличие от точной суммы {err:.1e} (шум CKKS)")
        self.prog["stage"] = 4
        nG = D * (D + 1) // 2 + D * self.K
        Gs, Cs = unpack(total[:nG], D, self.K)
        self.G += Gs
        self.C += Cs
        self.cnt += np.round(total[nG:])
        seen = sorted(c for kk in range(k + 1) for c in self.task_classes[kk])
        acc_fed = self._acc(self.G, self.C, self.cnt, seen)
        acc_alone = [self._acc(o["G"], o["C"], o["cnt"], seen) for o in self.own]
        Gp = sum(o["G"] for o in self.own)
        Cp = sum(o["C"] for o in self.own)
        cp = sum(o["cnt"] for o in self.own)
        acc_pool = self._acc(Gp, Cp, cp, seen)
        per_task = []
        for kk in range(k + 1):
            W, b = lda_weights(self.G, self.C, self.cnt)
            m = np.isin(self.yte, self.task_classes[kk])
            per_task.append(float((np.argmax(self.Xte[m] @ W + b, axis=1) == self.yte[m]).mean()))
        rec = {"task": r, "acc_fed": acc_fed, "acc_alone": acc_alone, "acc_pool": acc_pool, "per_task": per_task,
               "seen": [self.ds["classes"][i] for i in seen]}
        self.history.append(rec)
        self.task += 1
        self.prog["stage"] = 5
        return {"log": log, "clinics": vecs, "add_ms": round(add_ms), "dec_ms": round(dec_ms),
                "enc_ms": round(float(np.mean(enc_ms))), "sum_bytes": human(fsize(total_ct)),
                "share_bytes": human(fsize(shares[0])), "rel_err": err, "decrypting": [CLINICS[c] for c in active],
                "history": self.history, "done": self.task >= N_TASKS,
                "new_classes": [self.ds["classes"][i] for i in self.task_classes[k]]}

    # ------------------------------------------------------------------ diagnosis
    def _temperature(self, G, C, cnt, seen):
        """Одна температура softmax по отложенным обучающим снимкам (их нет ни в клиниках, ни в тесте)."""
        key = (id(G), self.task, float(cnt.sum()))
        if key in self._tcache:
            return self._tcache[key]
        W, b = lda_weights(G, C, cnt)
        m = np.isin(self.public_y, seen)
        s = (self.public[m] @ W + b)[:, seen]
        y = np.searchsorted(seen, self.public_y[m])
        best = (np.inf, 1.0)
        for T in np.logspace(-1, 3, 81):
            z = s / T
            z = z - z.max(axis=1, keepdims=True)
            nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(axis=1))).mean()
            best = min(best, (nll, float(T)))
        self._tcache[key] = best[1]
        return best[1]

    def predict(self, row):
        if not self.history:
            raise ValueError("сначала обучите хотя бы одну задачу")
        row = int(row)
        x = self.Xte[row]
        seen = sorted(c for kk in range(self.task) for c in self.task_classes[kk])

        def probs(G, C, cnt):
            W, b = lda_weights(G, C, cnt)
            T = self._temperature(G, C, cnt, seen)
            s = np.full(self.K, -np.inf)
            s[seen] = (x @ W + b)[seen] / T
            s = s - s[seen].max()
            p = np.where(np.isfinite(s), np.exp(s), 0.0)
            return (p / p.sum()).tolist()
        fed = probs(self.G, self.C, self.cnt)
        alone = probs(self.own[0]["G"], self.own[0]["C"], self.own[0]["cnt"])
        return {"true": int(self.yte[row]), "true_name": self.ds["classes"][int(self.yte[row])],
                "known": int(self.yte[row]) in seen, "fed": fed, "alone": alone, "classes": self.ds["classes"],
                "seen": seen}

    # ------------------------------------------------------------------ server view
    def server_view(self):
        """Открытая матрица G Клиники 2 против её шифртекста; повторное шифрование тех же сумм."""
        k = self.task - 1
        F, y = self.parts[(1, k)]
        v, G, _, _ = self._vec(F, y)
        a = np.sqrt(np.abs(G))
        a = a.reshape(192, 2, 192, 2).mean(axis=(1, 3))
        a = (255 * a / np.quantile(a, 0.995)).clip(0, 255)
        teal = np.array([13, 92, 99], dtype=float)
        rgb = (255 - a[..., None] / 255 * (255 - teal)).astype(np.uint8)
        ct1 = os.path.join(self.srv, f"upd_1_r{self.task}.ct")
        fin = os.path.join(self.st[1], "again.f64")
        ct2 = os.path.join(self.st[1], "again.ct")
        mhe.write_vec(fin, v)
        mhe.run("encrypt", "-dir", self.srv, "-in", fin, "-out", ct2)
        b1 = np.frombuffer(open(ct1, "rb").read(), dtype=np.uint8)
        b2 = np.frombuffer(open(ct2, "rb").read(), dtype=np.uint8)
        os.remove(fin)
        os.remove(ct2)
        head = 4096
        L = min(len(b1), len(b2)) - head
        changed = float((b1[head:head + L] != b2[head:head + L]).mean())
        mid = len(b1) // 2
        noise = b1[mid:mid + 192 * 192].reshape(192, 192)
        return {"g_png": png(rgb), "ct_png": png(noise), "reenc_changed": changed,
                "ct_size": human(len(b1)), "g_size": human(len(v) * 8)}

    # ------------------------------------------------------------------ leakage
    def leakage(self, lam=0.01):
        if not self.history:
            raise ValueError("сначала обучите хотя бы одну задачу")
        # Клиника 1 расшифровала общую сумму и вычла свою часть: у неё сумма двух других клиник
        Go = self.G - self.own[0]["G"]
        others = np.vstack([self.parts[(c, k)][0] for c in (1, 2) for k in range(self.task)])
        n = len(others)
        rng = np.random.default_rng(11)
        pub = self.public[rng.permutation(len(self.public))]
        ne = min(400, n, len(pub) // 2)
        nonm = pub[:ne]
        ref = np.vstack([pub[ne:], self.Xte])   # эталон: снимки вне клиник (тестовые тоже не в клиниках)
        mem = others[rng.choice(n, ne, replace=False)]
        A = np.linalg.inv(Go + lam * np.eye(D))
        X = np.vstack([mem, nonm])
        lab = np.r_[np.ones(ne), np.zeros(ne)].astype(int)
        score = -np.einsum("ij,jk,ik->i", X, A, X)
        a = auc(score, lab)
        pred = p2_predict(ref, ref[:min(1000, len(ref))], n, lam)
        return {"n_others": n, "auc": a, "roc": roc(score, lab), "pred_p2": pred, "lam": lam,
                "members": int(ne), "reference": int(len(ref)), **self.server_view(),
                "verdict": ("высокая" if a >= 0.8 else "заметная" if a >= 0.6 else "низкая")}


def png(arr):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def audit():
    """Проверенные результаты аудита инструмента: каждое число читается из файла результатов."""
    R = os.path.join(ROOT, "results", "deep_prompts")

    def J(name):
        p = os.path.join(R, name)
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

    def f2(v):
        return f"{v:.2f}".replace(".", ",")
    rows = []
    c = J("cancel_stats.json")
    if c:
        cr = c["crypto"]
        rows.append({"attack": "Гашение чужих шифртекстов одной клиникой",
                     "before": f"сумма жертвы получена точно (ошибка {cr['C1_no_masks_max_rel_err']:.0e}); "
                               f"членство AUC {c['leak']['L1_cancel_auc_min_n_below_d']:.2f}",
                     "fix": "попарные маски", "after": f"вместо суммы жертвы — шум ({cr['runs']} прогона)",
                     "cost": f"≤ {f2(cr['C3_pairmask_s_max'])} с", "file": "cancel_stats.json"})
    q = J("pq_hndl_stats.json")
    if q:
        rows.append({"attack": "Запись трафика и будущий взлом X25519 (смоделирован)",
                     "before": f"расшифрованы все суммы ({q['H1']['sum_decrypted']}/{q['H1']['runs']})",
                     "fix": "гибрид X25519 + ML-KEM-768",
                     "after": f"ни одной суммы ({q['H4']['sum_decrypted']}/{q['H4']['runs']})",
                     "cost": f"≤ {f2(q['H7']['round_s_per_clinic_max'])} с", "file": "pq_hndl_stats.json"})
    m, k = J("masked_tool_stats.json"), J("keyauth_tool_stats.json")
    if m and k:
        rows.append({"attack": "Подмена общего ключа сервером",
                     "before": f"сервер читает сумму раунда (ошибка {m['H3']['max_rel_err_sum']:.0e})",
                     "fix": "проверка долей ключа по отпечаткам",
                     "after": f"отклонено ({k['K2']['a']}/{k['K2']['runs']}; браузер "
                              f"{k['W2']['substituted_cpk']}/{k['W2']['runs']})",
                     "cost": f"≤ {f2(k['K3']['key_check_first_s_max'])} с", "file": "keyauth_tool_stats.json"})
    sfc, sfd = J("share_forgery_resign_stats.json"), J("share_forgery_crossset_stats.json")
    if sfc and sfd:
        b, a = sfd["SF2d_before"], sfd["SF2d_after"]
        rows.append({"attack": "Подмена итога раунда долей расшифровки",
                     "before": "честные клиники применили подделку (ошибка "
                               f"{sfc['before']['rel_err_vs_target_max']:.0e}; при t < N {b['met']})",
                     "fix": "обязательства, квитанции, один набор расшифровки",
                     "after": f"отклонено, виновник назван (при t < N {a['met']})",
                     "cost": f"≤ {f2(max(sfc['after']['added_s_native_max'], sfd['SF3d']['max_added_cost_s']))} с",
                     "file": "share_forgery_*_stats.json"})
    sc = J("sum_check_stats.json")
    if sc:
        fa = max(v for cell in sc["U1"]["per_cell"].values() for v in cell.values()) if isinstance(
            next(iter(sc["U1"]["per_cell"].values())), dict) else 0.0
        rows.append({"attack": "Раздутые суммы ×2…×10 (отравление)",
                     "before": "проверки сумм не было",
                     "fix": "проверка сумм tr(CᵀG⁺C) ≤ N",
                     "after": f"поймано {100 * sc['U2']['min']:.0f} % (150 снимков на клинику); "
                              f"ложных тревог {100 * fa:.0f} %",
                     "cost": f"≤ {sc['E3']['native_s_max']:.3f} с".replace(".", ","), "file": "sum_check_stats.json"})
    return {"rows": rows, "note": "Числа прочитаны из файлов results/deep_prompts/*_stats.json "
                                  "(протоколы и поправки — в таблице протоколов статьи B)."}


DEMO = Demo()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            path = "/index.html"
        if path.startswith("/api/"):
            from urllib.parse import parse_qsl, urlsplit
            return self.api(path, {}, dict(parse_qsl(urlsplit(self.path).query)))
        f = os.path.normpath(os.path.join(STATIC, path.lstrip("/")))
        if not f.startswith(STATIC) or not os.path.isfile(f):
            return self._send(404, {"error": "нет такого файла"})
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}.get(os.path.splitext(f)[1],
                                                                                    "application/octet-stream")
        self._send(200, open(f, "rb").read(), ctype)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            body = {}
        self.api(self.path.split("?")[0], body)

    def api(self, path, body, query=None):
        query = query or {}
        try:
            if path == "/api/config":
                return self._send(200, {"datasets": {k: {"title": v["title"], "classes": v["classes"],
                                                         "modality": v["modality"]} for k, v in DATASETS.items()},
                                        "mhe": mhe.available()})
            if path == "/api/gallery":
                GALLERY.ready.wait(90)
                name = query.get("ds") or (DEMO.name if DEMO.ds else "blood")
                return self._send(200, {"items": GALLERY.items.get(name, [])})
            if path == "/api/progress":
                pr = DEMO.prog
                return self._send(200, {"stage": pr["stage"], "log": list(pr["log"]), "seq": pr["seq"]})
            if path == "/api/audit":
                return self._send(200, audit())
            with DEMO.lock:
                if path == "/api/setup":
                    return self._send(200, DEMO.setup(body.get("dataset", "blood"), body.get("n", 150),
                                                      body.get("t", 3)))
                if path == "/api/task":
                    return self._send(200, DEMO.run_task())
                if path == "/api/predict":
                    return self._send(200, DEMO.predict(body.get("row", 0)))
                if path == "/api/leak":
                    return self._send(200, DEMO.leakage(float(body.get("lam", 0.01))))
            return self._send(404, {"error": "нет такого запроса"})
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not mhe.available():
        raise SystemExit("нет mhe.exe: соберите его командой python scripts/build_mhe.py")
    threading.Thread(target=GALLERY.load, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Демонстрация: {url}  (Ctrl+C — остановить)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if DEMO.dir:
            shutil.rmtree(DEMO.dir, ignore_errors=True)


if __name__ == "__main__":
    main()
