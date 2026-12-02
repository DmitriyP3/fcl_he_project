"""Experiment configuration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from .profile import FEATURE_DIM, features_file


@dataclass
class PoolConfig:
    """L2P-style prompt pool."""
    M: int = 10        # number of pool slots
    N: int = 4         # slots selected per input (top-N)
    L_p: int = 5       # prompt length
    D_k: int = FEATURE_DIM   # key dimension (= CLS size of the backbone, core/profile.py)
    D: int = FEATURE_DIM     # prompt dimension

    @property
    def keys_size(self) -> int:
        return self.M * self.D_k

    @property
    def prompts_size(self) -> int:
        return self.M * self.L_p * self.D

    @property
    def total_floats(self) -> int:
        return self.keys_size + self.prompts_size


@dataclass
class TrainConfig:
    """Local training."""
    lr: float = 1e-3
    lam: float = 0.5           # weight of the key-alignment loss
    batch_size: int = 64
    batches_per_round: int = 20
    rounds_per_task: int = 20
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


@dataclass
class CKKSConfig:
    """CKKS parameters (TenSEAL): N = 8192 gives 4096 slots and 128-bit security
    with the (60, 40, 40, 60) modulus chain."""
    poly_modulus_degree: int = 8192
    coeff_mod_bit_sizes: tuple[int, ...] = (60, 40, 40, 60)
    scale_bits: int = 40
    # Multiplier applied to the measured CKKS error (sensitivity scenario); 1.0 = normal.
    error_amplify: float = 1.0

    @property
    def slots(self) -> int:
        return self.poly_modulus_degree // 2


@dataclass
class DefenseConfig:
    """Update transform applied before sending.

    none | global (total norm -> C) | percomponent (key/prompt norms -> C_K, C_P)
    | dp (clip to C, add N(0, (sigma*C)^2) per coordinate).
    """
    mode: str = "none"
    C: float = 0.3
    sigma: float = 0.0
    C_K: float = 0.3
    C_P: float = 0.3


@dataclass
class DPSGDConfig:
    """DP-SGD with Poisson sampling; z = 0 disables it.

    clip_mode = "group" clips head, prompts and keys separately
    (McMahan et al., ICLR 2018); the noise multiplier stays z.
    """
    z: float = 0.0
    clip: float = 1.0
    delta: float = 1e-5
    clip_mode: str = "global"
    clip_head: float = 1.0
    clip_prompt: float = 0.03
    clip_key: float = 1.0


@dataclass
class ExperimentConfig:
    seed: int = 1
    n_clients: int = 3
    n_tasks: int = 3
    crypto_mode: str = "plaintext"     # plaintext | ckks | threshold (method 2 only)
    # til: task id known at test time (one head per task);
    # cil: task id unknown (one head over all classes of the client).
    protocol: str = "til"
    # uniform: plain FedAvg; usage: per-slot weighting by selection counts
    # (counts travel inside the same ciphertexts, clients divide after decryption).
    aggregation: str = "uniform"
    # Control run for the temporal scenario: every phase trains on task 0.
    control_same_task: bool = False
    # Record what the server observes (temporal scenario).
    record_observations: bool = False
    max_train_per_client: int = 2000   # per task
    max_test_per_client: int = 500     # per task

    pool: PoolConfig = field(default_factory=PoolConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ckks: CKKSConfig = field(default_factory=CKKSConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    dpsgd: DPSGDConfig = field(default_factory=DPSGDConfig)

    features_path: str = features_file("primary")
    out_dir: str = "results"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)
