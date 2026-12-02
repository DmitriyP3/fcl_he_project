# Homomorphic encryption for federated continual learning on medical images

Clinics learn a sequence of diagnostic tasks together. Images never leave a
clinic; the aggregation server only adds CKKS ciphertexts and never holds a
secret key. The code compares two choices of *what* to encrypt:

- **Method 1, prompt-pool exchange.** Clinics share updates of an L2P-style
  prompt pool (11 520 values, 3 ciphertexts per round, tens of rounds per task).
- **Method 2, sufficient statistics.** Clinics share the sums
  `G = Σ f fᵀ` and `C = Σ f yᵀ` of frozen ViT-Tiny features (about 20 000
  values, 5–6 ciphertexts, one exchange per task) and solve the ridge system
  `W = (G + λI)⁻¹ C` after decryption. The result equals training on the pooled
  data of all clinics and tasks and does not depend on the task order. The same
  sums plus the class counts also give LDA with equal class priors, which is
  more accurate on small, imbalanced clinics.
- **Method 1 with deep prompts and the hybrid, for new patients with the same
  diagnoses** (`experiments/deep_prompts.py`). When every task is a new portion
  of images of all classes, clinics exchange deep prompts (VPT-deep: 5 tokens in
  each of the 12 blocks, 11 520 values, the size of the L2P pool) and a cosine
  head every round. The hybrid then runs method 2 on the prompt-adapted features
  and keeps method 1 only if it beats method 2 on the clinics' validation images
  by more than one standard error (counts added through the same encrypted
  aggregator). Learning rate, head initialisation and number of rounds are
  chosen by a pilot seed on validation images; the test split takes no part.
  When every task brings new classes, prompts do not help and method 2 with LDA
  is used.
- **Earlier hybrid.** A real L2P pool trained on the first task only, then
  method 2 on the prompt-adapted features (`l2p_real.py --hybrid`).

Method 2 also runs under threshold CKKS (Lattigo multiparty): every clinic
holds a share of the secret key, decryption needs `t` of `N` shares, and the
clinic updates are signed so that the server cannot substitute or replay them.

## Repository layout

```
core/                     library code (NumPy + TenSEAL only)
  config.py               all parameters: pool, training, CKKS, DP-SGD, protocol
  data.py                 features -> clinics -> sequential tasks
  datasets.py             federations (MedMNIST subsets per clinic)
  pool.py                 method 1: simplified prompt pool, clinic model, DP-SGD step
  federation.py           method 1: tasks -> rounds -> evaluation
  crypto.py               plaintext or CKKS aggregation; the server has no secret key
  analytic.py             method 2: statistics, packing, DP, FCL loop, participant attack
  align.py                gradient-trained head with classifier alignment (iterative exchange)
  he_files.py             CKKS over files for separate processes (npz, no pickle)
  mhe.py                  threshold CKKS: wrapper around the Go program in mhe/
  metrics.py              average accuracy, forgetting, BWT, update clipping
  attack.py               membership inference against prompt updates
  leakage.py              task-schedule leakage, permutation test, bootstrap
  dp_accountant.py        (eps, delta) accounting via RDP
mhe/                      threshold CKKS (Go, Lattigo v6): key shares, decryption
                          shares, t-of-N, Ed25519-signed updates
apps/
  clinic_tool.py          method 2 as a tool: clinics and server as separate processes
  system.py               method 1 as a system: train, save the model, diagnose an image
  featurizer.py           image -> frozen ViT-Tiny feature
experiments/
  run_experiment.py       method 1: all scenarios
  run_analytic.py         method 2: all parts (A-H, L, S, T)
  ablation_pool.py        is the shared pool needed? (fed / local / frozen / zero)
  l2p_real.py             full L2P with prompts inside ViT-Tiny (GPU); --hybrid, --classifiers, --aligned
  deep_prompts.py         method 1 with deep prompts and the hybrid, new patients per task (GPU);
                          baselines LoRA / whole network / L2P pool, CKKS and threshold CKKS
  prompt_privacy.py       membership inference against deep-prompt updates; DP-SGD
  compare_temporal.py     task-schedule leakage: main run vs. control
  comm_compare.py         ciphertext sizes: pool vs. whole model vs. features
  bench_server.py         aggregation server load test
scripts/                  feature extraction, dataset preparation, figures, checks
tests/                    pytest: unit, regression, integration, end-to-end
run_all.py                every experiment in one command
smoke_test.py             the whole pipeline on small synthetic data
```

## Installation

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # for a CUDA build of torch see pytorch.org
python scripts/build_mhe.py          # threshold CKKS; downloads Go into .tools/ if needed
python scripts/check_setup.py
```

`requirements-lock.txt` pins the exact environment used for the reported
numbers. `core/` and `tests/` need only NumPy and TenSEAL; torch, timm and
medmnist are used to turn images into features and for full L2P.

## Data

Features are 192-d CLS tokens of a frozen, ImageNet-pretrained ViT-Tiny
(`vit_tiny_patch16_224`, timm).

```bash
python scripts/prepare_features.py --federation primary  --mode real
python scripts/prepare_features.py --federation external --mode real
```

| Data | Used for | Source |
|---|---|---|
| MedMNIST v2 (PathMNIST, PneumoniaMNIST, BloodMNIST, DermaMNIST, OrganAMNIST, TissueMNIST) | main experiments | https://medmnist.com |
| Kather et al. 2016, colorectal histology, 8 classes, 10 slides (CC BY 4.0) | independent check of method 2, split by slide | https://zenodo.org/records/53169 |
| NLM malaria cell images, 200 patients (public domain) | independent check of method 2, split by patient | https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html |
| CRC-VAL-HE-7K, COVID-19 Radiography Database | native-resolution images (not independent of MedMNIST) | `python scripts/prepare_external_cohort.py --list` |

Independent datasets are unpacked into `data/independent/` and processed with
`python scripts/prepare_independent.py`. Train and test are split by slide or
patient, so no group appears in both.

## Reproducing the results

```bash
python run_all.py                    # everything, a few hours (GPU used for L2P)
python run_all.py --skip-l2p         # without the GPU part
python run_all.py --quick            # rehearsal in minutes; numbers are not for reporting
```

Results are written to `results/` as JSON, logs to `logs/`, figures to
`figures/`. Individual experiments:

```bash
python experiments/run_experiment.py --scenario crypto --protocol cil --seeds 1 2 3
python experiments/run_analytic.py --parts A B T
python experiments/ablation_pool.py --part single
python experiments/l2p_real.py --hybrid --modes fed local --seeds 1 2 3 4 5
python experiments/deep_prompts.py --seeds 0 --lrs 0.001 0.003 0.01 --out results/deep_prompts/pilot.json
python experiments/deep_prompts.py --pilot results/deep_prompts/pilot.json --seeds 1 2 3 4 5
```

DP class sums (confirmation protocol `results/deep_prompts/confirm_means_dp_protocol.json`,
fixed in commit d5d674b before the runs). The runs (CPU, several hours) and the statistics:

```bash
python experiments/confirm_means_dp.py --test fresh6 --regimes n150_noniid n150_noniid_c10 n150_noniid_c30 n150_noniid_c50 n1000 --spaces c384 d384 --eps 0.5 1 2 4 --n-perm 1000 --out results/deep_prompts/confirm_means_dp.json
python experiments/means_dp_stats.py --runs results/deep_prompts/confirm_means_dp_runs.npz --summary results/deep_prompts/confirm_means_dp.json --out results/deep_prompts/confirm_means_dp_stats.json
```

The pre-registered `means_dp_stats.py` takes about eleven hours; `means_dp_stats_fast.py` draws the same
random numbers in matrix form and gives the same file (checked by `tests/test_means_privacy.py`), so the
statistics of the paper (P1: +12.6 pp with fifty clinics at ε = 1) are reproduced from the stored runs by

```bash
python experiments/means_dp_stats_fast.py --runs results/deep_prompts/confirm_means_dp_runs.npz --summary results/deep_prompts/confirm_means_dp.json --out results/deep_prompts/confirm_means_dp_stats.json
```

Method 1 scenarios: `single`, `crypto`, `sensitivity`, `attack`, `defense`,
`external`, `temporal`, `aggregation`, `dpsgd`. Method 2 parts: A (clinics of
different specialties), B (one specialty; plaintext vs. CKKS; independent
data), C (DP cost), E (number of clinics), F (CKKS error margin), G (membership
inference by a participating clinic), H (five tasks, sensitivity to λ),
L (ridge and LDA from the sums against the gradient-trained head with and
without classifier alignment), S (large scale), T (threshold CKKS).

Plaintext CPU experiments are deterministic for a given seed; CKKS adds small
random encryption noise, so encrypted runs may differ in the last digits. GPU training in
`l2p_real.py` is not bit-exact between runs; differences stay within the
spread over seeds.

## Method 2 as a tool

`apps/clinic_tool.py` runs clinics and the server as separate processes that
exchange files. Any image collection with one sub-folder per class works.

```bash
python apps/clinic_tool.py init      --dir cons --classes ADI BACK DEB LYM MUC MUS NORM STR TUM
python apps/clinic_tool.py keygen    --dir cons
python apps/clinic_tool.py features  --dir cons --images path/to/clinicA --out A.npz
python apps/clinic_tool.py encrypt   --dir cons --state stateA --features A.npz --out updA.npz
python apps/clinic_tool.py aggregate --dir cons --updates updA.npz updB.npz updC.npz --out sum.npz
python apps/clinic_tool.py apply     --dir cons --state stateA --sum sum.npz
python apps/clinic_tool.py predict   --dir cons --state stateA --image scan.png
```

Threshold mode: `init --scheme threshold --parties N [--threshold-t t]`; see
`python apps/clinic_tool.py --help`.

## Tests

```bash
python -m pytest -v
python smoke_test.py
```

The tests cover: equality of method 2 with pooled training and its independence
of the task order; identical results under CKKS; absence of the secret key on
the server; LDA from the sums against LDA on pooled data; classifier
alignment of the gradient head; the threshold scheme (exact sum, no decryption without a share,
3-of-5 with two clinics offline, rejection of substituted or replayed
ciphertexts); the privacy accountant against reference values; a regression
test of the DP-SGD step; and end-to-end runs of `clinic_tool.py` as separate
processes. CI runs lint, the tests on Linux and Windows, and the smoke test.

## Threat model and limitations

- The server sees only ciphertexts. A participating clinic decrypts the sum and
  therefore sees the sum of the other clinics' contributions; only differential
  privacy protects against it, at a cost in accuracy that is large for small
  clinics.
- With the single-key CKKS mode (method 1 and the default mode of method 2) all
  clinics share one secret key. The threshold mode removes the shared key for
  method 2 only. Signatures prevent substitution and replay by the server but
  not denial of service or collusion of `t` clinics; signing keys are assumed to
  be exchanged authentically when the consortium is created.
- `core/pool.py` is a simplified prompt pool (prompts are added to the CLS
  feature), not full L2P; full L2P is in `experiments/l2p_real.py`.
- The iterative method forgets because its head is trained task by task.
  `core/align.py` repairs this with classifier alignment (SLCA) on class
  statistics that stay inside the clinic; the membership and schedule attacks
  were measured for pool updates, not for the head updates exchanged there.
- Deep prompts (`deep_prompts.py`) need 15 encrypted exchanges per task against
  one for method 2, and validation images in every clinic for the hybrid's
  choice; with small clinics this choice rests on few images. Under CKKS the
  accuracy of method 1 is close to, but not identical with, the plaintext run:
  training amplifies the encryption error. The threshold mode of method 1 is a
  simulation of the key shares on one machine.
- Method 2 is a linear classifier on a frozen backbone; its accuracy is bounded
  by the features. The analytic classifier itself is known (AFL, AFCL); this
  work studies its combination with HE and DP, the CKKS error and the leakage
  to participants.
- Federation helps clinics of the same specialty, not clinics of different ones.
- Clinics are simulated on one machine; `clinic_tool.py` uses separate
  processes and files but no network.
- MedMNIST images are 28×28 upscaled to 224. The two independent datasets come
  from one laboratory each; this is not a clinical external validation.
