# Homomorphic encryption for federated continual learning on medical images

Clinics learn a sequence of diagnostic tasks together (federated continual
learning, FCL). Images never leave a clinic. The aggregation server only adds
CKKS ciphertexts and holds no secret key. In the threshold mode (Lattigo
multiparty CKKS) every clinic holds a share of the key, and no party holds the
whole key.

The backbone is a frozen ViT-Small (384-d CLS feature) on MedMNIST+ images at
224×224 (profile `FCL_PROFILE=v2`). The older ViT-Tiny / 28×28 profile `v1` is
the default only so that the original regression tests keep their numbers.

The repository studies three questions:

1. **What to encrypt.** There are three options:
   - **Iterative updates (method 1):** deep prompts (VPT-deep) or LoRA,
     several encrypted rounds per task.
   - **One-shot sufficient statistics (method 2):** clinics send
     `G = Σ f fᵀ`, `C = Σ f yᵀ` and the class counts once per task. After
     decryption they solve LDA or ridge. This equals training on the pooled
     data of all clinics and tasks.
   - **The hybrid:** prompts or LoRA trained iteratively, mixed with the
     one-shot classifier by a validation-likelihood rule (`mix-r2`).
2. **How much leaks to a participating clinic** that decrypts the sums, and
   can it be predicted before the exchange?
3. **What to decrypt.** The options are the sums themselves, or only the
   solved classifier. In the second case (the *masked solve*) the sums stay
   encrypted and the clinics decrypt randomly masked products. Differential
   privacy (DP) on top is also studied.

## Main findings

The summaries come from `results/deep_prompts/*_stats.json`. Every confirmatory
claim has a pre-specified protocol file next to it.

- **New classes per task.** One exchange of sums per task is the best option
  we found. Prompt pools and L2P lose accuracy because they forget.
- **New patients, same diagnoses (adding sums).** Adding the one-shot sums to
  iteratively trained prompts raised the final average accuracy in all four
  protocols (+2.5 to +6.4 percentage points). Adding them to LoRA raised it in
  four of five protocols (+1.1 to +4.9).
- **New patients, same diagnoses (against LoRA).** No difference from LoRA was
  found when LoRA was trained on the same images. This includes the
  validation images that the hybrid uses.
- **Encryption hides the clinics' data from the server, not from
  participants.** A clinic that decrypts the sums can detect the other clinics'
  members, up to AUC 1.00 for small clinics.
- **Leakage predictor.** A random-matrix predictor (`leakage_law.py`, P2)
  forecast the AUC of the leverage attack on the Gram sum. Its mean absolute
  error was 0.0095 on six held-out datasets; on the 120 informative cells
  (measured AUC 0.55–0.95; post hoc, `leakage_law_informative.py`) it was
  0.0135, against 0.099 for the Gaussian baseline P0. This is the AUC of a
  specific attack, a lower bound on leakage, not a certificate. Predicting
  tracing power before release is older (Sankararaman et al., 2009); the
  random-matrix prediction for Gram sums is what is new here.
- **Calibrated attack on the Gram sum** (`gram_tracing.py`, protocol
  `gram_tracing_protocol.json`, all six hypotheses supported). Dividing each
  candidate's leverage by its expected value under public images makes the
  attack much stronger: at the cohort size n* of the earlier rule it reached
  AUC 0.73–0.74, so **n* is not a safe size**. Its own predictor (PG) had mean
  absolute error 0.006 on four held-out datasets and 0.010 up to 28 000 images.
  The Gram matrices that analytic FL methods send to the server in the clear
  reveal membership exactly (AUC 1.000) when a client has fewer images than
  feature dimensions.
- **Recheck with stronger attacks** (`recheck_strong.py`, protocol
  `recheck_strong_protocol.json`, pushed before the runs, all hypotheses
  supported). The calibrated attack raises the leakage of the decrypted sums
  from 0.97 to 1.00 (0.65 to 0.76 with fifty clinics), which lowers ρ of the
  masked solve to 0.563. Tracing on class sums whitened with public images
  leaks 0.12 AUC more than the predictor PM describes; the new predictor PMW
  forecasts it with mean absolute error 0.007. Use PMW, not PM.
- **Ciphertext cancellation** (`cancel_attack.py`, protocol
  `cancel_attack_protocol.json`, pushed before the runs, all six hypotheses
  supported). Signatures do not stop a deviating clinic from submitting its
  own ciphertext minus the other honest clinics' ciphertexts: the honest
  threshold decryption then gave it one victim's statistics exactly (relative
  error <= 8e-9, 3-10 clinics), and `clinic_tool.py` was vulnerable. Membership
  stays at AUC 1.000 for any number of clinics, against 0.80 for an honest
  participant (20 clinics of 300 images). Pairwise one-time masks in R_Q
  (`mhe/pairmask`, now the default) reduce the attack to noise, which `apply`
  refuses, at <= 0.20 s per clinic (max 0.192 s) and no loss of precision. The mask
  mechanism itself is published (Bonawitz et al. 2017 for secure aggregation;
  over multiparty HE: Hyb-Agg, arXiv 2511.23252, and DMSA-FL 2026, see the
  protocol); claimed is only the cancellation attack on threshold-HE
  aggregation as used in FL and its effect on the leakage law, which we did
  not find in the literature we checked.
- **Harvest now, decrypt later** (`pq_hndl.py`, protocol
  `pq_hndl_protocol.json`, pushed before the runs, all seven hypotheses
  supported). CKKS is believed quantum-safe, but the threshold scheme moved
  three secrets under classical X25519 only: the Shamir shares of the key
  (t-of-N), the decryption shares sealed for the clinics, and the seeds of the
  pairwise masks. Someone who records the server's folder today and can later
  compute X25519 private keys (simulated by handing over those keys and
  nothing else) decrypted the sum of every round with one clinic's key (12/12
  runs) and, with t < N, rebuilt the key shares and decrypted every clinic's
  single update (6/6; N 3, 5, 10). Clinics that collude later removed the
  X25519 masks of a victim's update (6/6). With N-of-N only the sums fall. A
  hybrid layer (`mhe/pq`: X25519 + ML-KEM-768, FIPS 203, for the sealed
  shares and a second mask layer) stopped all of it (0/12, 0/6; the victim's
  update decrypts to noise ~1e24). With ML-KEM broken too, the same steps
  succeed (control). The layer costs <= 0.64 s per clinic and round and
  <= 0.45 s at setup (max 0.443 s); share files grow by 0.03 %. PQ TLS to the server would
  not help, since the server relays and records the end-to-end sealed files.
  The CKKS parameters of aggregation (logQP 180) meet the post-quantum
  128-bit bound of the HE standard (202 for n = 2^13); those of the masked
  solve (218) meet only the classical one at n = 2^13; a rerun at n = 2^14
  (`masked_solve_logn14_check.py`, outside a protocol, 2 runs) kept the
  solve exact (deviation of W <= 1.3e-6, predictions 100 % equal) at
  ~510 s instead of 350 s per three tasks. Post-quantum secure aggregation and
  hybrid KEMs are known; the HNDL analysis of threshold-HE aggregation in FL
  was not found in the literature we checked.
- **A clinic in a browser tab** (`web_clinic.py`, `apps/web_clinic`, protocol
  `web_clinic_protocol.json`, pushed before the runs, all five hypotheses
  supported). A clinic takes part in the encrypted federation (method 2) from
  an ordinary browser tab with nothing installed: its images go through the
  frozen ViT-S in ONNX Runtime Web, and its sums are encrypted, masked and
  decrypted by the same `mhe`, `pairmask` and `pq` programs, compiled from
  the unchanged Go sources to WebAssembly and run on an in-memory file
  system. In a mixed consortium with native clinics (headless Edge; Path,
  Derma, OCT, Tissue; N 3 and 5; with and without the ML-KEM layer; 16 runs)
  the browser and a native clinic decrypted the same sum to identical values;
  the error against the plaintext sum was at most 1.1e-10; the browser's
  features matched PyTorch (cosine >= 0.99994); the LDA from the decrypted sum
  gave the same prediction as the all-Python run on >= 99.3 % of held-out
  images (accuracy within 0.1 p.p.). The page is served from its own origin
  and the aggregator, another origin, never serves code; none of the browser
  clinic's secrets (key share, box, signing and ML-KEM keys) and no part of
  its plaintext appeared in anything the aggregator received (a positive
  control was found every time). One round in the browser took <= 30 s for
  150 images (features about 21 s, cryptography <= 8.2 s; 64 s with one
  inference thread); the first download is 128 MB, 87 MB of it the model.
  Browser-based FL exists (a proof of concept for OCT images, Alam et al.
  2026) and HE libraries compile to WASM; a threshold-HE clinic running
  entirely in a browser and interoperating with native clinics was not found
  in the literature we checked. Only method 2 runs in the browser, not the
  gradient part of the hybrid.
- **Checks against a deviating participant in the tools** (`tool_guard_check.py`,
  protocol `tool_guard_protocol.json` with amendments 1 and 2, each pushed
  before the step it covers; T2–T7 and S2–S3 supported, **T1 and S1 not**).
  `clinic_tool.py` and the browser clinic app now:
  - sign the number of new images in each update;
  - refuse to encrypt, or to issue a decryption share, when another clinic
    would be isolated (the rest add fewer than `--min-others` images; a
    two-clinic consortium needs explicit consent);
  - after decryption compare the trace of the Gram sum with the declared
    counts, and block when they disagree;
  - with `apply --holdout`, keep the joint model only if it is not worse than
    the clinic's own model by more than 0.02 on its labelled hold-out images.

  In 8 runs (OrganSMNIST, DermaMNIST; native and browser):
  - thin rounds were postponed or refused with nothing written;
  - a clinic that lied about its count was detected by every honest clinic;
  - a count changed by the server was refused at the signature;
  - 24/24 honest clinic-runs rejected a poisoned round. A kept poisoned model
    would have had 14–24 % test accuracy; the clinics kept 68–76 %.

  The browser app keeps its state in IndexedDB across restarts and offers a
  password-encrypted backup (PBKDF2, 600 000 iterations + AES-256-GCM). The
  checks cost <= 0.18 s natively and <= 0.27 s in the browser.

  **T1 failed:** in two DermaMNIST runs, one honest clinic of three rejected an
  honest joint model (a false rejection). A simulation of 200 rounds per cell
  (DermaMNIST, OrganSMNIST, OCTMNIST; 3 and 5 clinics) measured:
  - the false rejection rate is up to 18.8 % (DermaMNIST, 3 clinics, ridge);
  - the test accuracy given up by false rejections is <= 0.004 on average
    (S3);
  - poisoning with 1–2× the honest images was rejected in >= 99.5 % of
    clinic-rounds (S2);
  - a paired test (z > 0) rejected fewer honest models but kept moderate
    poisoning. It did better than the simple rule only where weak poisoning
    still helped the joint model (S1 failed in 2 of 24 cells, by 0.004).

  Under DP (ε 1) the count check tolerates 1165–1504 images, so it is nearly
  void. Still open: fabricated statistics that match the declared count, Sybil
  clinics, and poisoning below the tolerance.

  **The thin-round rule protects only against exact isolation, not membership.**
  With the default threshold of 1, a single image from a third clinic satisfies
  the rule, and a small clinic's membership in such a sum is as exposed as in
  any honest sum of a few small clinics (see the leakage results above).
- **Sum check against an inflated C** (`core/sumcheck.py`, protocol
  `sum_check_protocol.json` with amendments 1–4; U1–U3, E2, E3 supported,
  **E1 not**). For unit-norm features with one label each, the decrypted sum
  must satisfy tr G = N, Σ‖C_k‖ ≤ N and tr(CᵀG⁺C) ≤ N (N declared; no class
  counts needed). `clinic_tool.py` and the browser app check this at `apply`
  after the trace check and block the consortium otherwise.
  - Simulation (Derma-, OrganS-, OCT-, TissueMNIST; 3 and 5 clinics of 150
    images; 200 rounds per cell): no false alarm on honest rounds with or
    without DP; boosts of C by 2–10, with true or shifted labels, caught in
    every round; no harmful boosted round passed both this check and the
    hold-out rule. The DP rows of the harm fields mean nothing: with the
    fixed ridge 0.01 the hold-out rule rejects 98.5–100 % of honest DP rounds
    there (`sum_check_E1_note.json`).
  - End to end (4 native, 2 browser runs): every honest clinic blocked a
    two-fold boost with shifted labels; the check takes <= 0.012 s natively
    and <= 33 ms in the browser.
  - **E1 failed** in one browser run: the clinic whose model was compared
    with the plaintext result rejected the honest joint model through its
    hold-out rule (a false rejection, as in tool_guard T1). Counting every
    clinic, the hold-out rule falsely rejected the honest model in 2 of 6
    runs; `sum_check_stats.py` looks only at the compared clinic and misses
    the second rejection (clinic 2 of dermamnist seed 771; see
    `results/deep_prompts/sum_check_E1_note.json`). The sum check itself
    passed honest rounds at every clinic in 6 of 6 runs.
  - **Weak and large-round boosts pass.** A 1.25–1.5× boost with shifted
    labels passes with five clinics and was harmful and missed by both checks
    in up to 26 % of rounds. With many more images in a sum than feature
    dimensions the honest tr(CᵀG⁺C)/N falls (to 0.46 in the size sweep), and
    a two-fold boost passed with shifted labels from 1500 images and without
    from 3000 (reported, not tested). Under DP the allowance hides a
    three-fold boost. Fabricated statistics with a consistent G are not
    detected. The paper's main regime (3 clinics × 1000 images) is above
    900 images, the largest round size at which two-fold boosts with shifted
    labels were caught in every dataset of the size sweep.
  - **A forged G** (amendments 3 and 4; V1–V4 supported). An independent
    review showed that a clinic could send, next to a two-fold C, an
    indefinite G of the right trace, which passed the first version in up to
    89 % of simulated rounds. The check now also requires the smallest
    eigenvalue of G to be at least −(1e-6·N + 1e-4) and refuses such sums in
    every simulated round of up to 750 images and in 4 of 4 end-to-end runs
    (2 native, 2 browser), without false alarms (also below the feature
    dimension with noise 1e-6, where the first version failed about half the
    time). The check sees only the summed G, so in larger rounds the honest
    clinics' G can hide an indefinite forgery: a second review passed it in
    95–100 % of rounds of 5 × 1000 images (its numbers, not re-run by us).
    **Still open:** a
    positive semidefinite forged G passed in up to 100 % of rounds (OrganS, 5
    clinics) and duplicated images with an honestly doubled count always
    pass, so the check bounds C only next to an honest G. It cannot tell which
    clinic cheated, and a refused round blocks the honest clinics too. The
    noise allowance also costs weak boosts: at TissueMNIST with 3 clinics a
    1.25× boost with shifted labels went from caught always to never caught
    (harmful and missed by both checks in 12.5 % of rounds).
- **Masked solve.** It gives the same classifier, checked under threshold
  CKKS, but reduces membership leakage by **less than half**: ρ = 0.593, and
  the strongest attack's AUC falls from 0.97 to 0.78. Small non-IID clinics
  stay at about 0.87–0.88.
- **DP and the hybrid.** Under DP, the hybrid was worse than a clinic working
  alone at every ε we tried.
- **DP class means.** They gave +12.6 to +14.0 percentage points over working
  alone with 30–50 clinics. However, no setting with a gain withstood all of
  our attacks.
- **Attack AUCs are lower bounds.** Every new round of attacks so far found
  more leakage.

## Repository layout

```
core/                     library code (NumPy + TenSEAL only)
  profile.py              backbone profile v1 / v2 (FCL_PROFILE)
  analytic.py             method 2: statistics, packing, ridge / LDA / prototypes, DP, FCL loop
  crypto.py, he_files.py  CKKS aggregation (TenSEAL); CKKS over files for separate processes
  mhe.py                  threshold CKKS: wrapper around the Go program in mhe/
  masks.py                secret masks of the masked solve (CSPRNG, Haar), mask checks
  dp_accountant.py        (eps, delta) accounting via RDP
  metrics.py              average accuracy, forgetting, BWT, update clipping
  config.py, data.py, datasets.py
  pool.py, federation.py, attack.py, leakage.py, align.py   method 1 of profile v1 (baselines)
mhe/                      threshold CKKS (Go, Lattigo v6): key shares, t-of-N, Ed25519-signed
                          updates and keys, sealed decryption shares, masked solve (solve.go);
                          pairmask/ (pairwise masks, used by clinic_tool), cancel/ (the attack, tests only),
                          pq/ (hybrid X25519 + ML-KEM-768 sealing and mask layer; build: scripts/build_pq.py),
                          msolve/ (ring degree 2^14, deterministic encryption for the masked-solve tool) and
                          sig/ (ML-DSA-65 next to Ed25519), both built by scripts/build_helpers.py
apps/
  clinic_tool.py          method 2 as a tool: clinics and server as separate processes
  clinic_masked.py        the masked solve as a tool (LDA, sums never decrypted), key authentication,
                          hybrid ML-DSA signatures with --pq, checks against a deviating participant
  key_auth.py             key authentication: signed key shares, collective key recombined and checked
  system.py               method 1 (profile v1) as a service
  featurizer.py           image -> frozen ViT feature
  web_clinic/             a clinic in a browser tab: ONNX features, sums, mhe/pairmask/pq/sig in WASM;
                          app.html + clinic_app.js = the clinic (carries clinic_tool's protocol itself),
                          index.html + clinic.js = the measurement harness of web_clinic_protocol
                          (build: scripts/build_web.py and build_web_app.py -> apps/web_clinic/build/, not in git)
experiments/              one script per study; see the table below
scripts/                  feature extraction, dataset preparation, mhe build, checks
tests/                    pytest: unit, regression, integration, end-to-end
local/paper/queue_*.sh    run queues referenced by the protocols (kept at these paths)
run_all.py, smoke_test.py profile-v1 pipeline in one command; whole pipeline on synthetic data
```

| Study | Scripts | Protocols and results (`results/deep_prompts/`) |
|---|---|---|
| New patients: prompts, LoRA, whole network, hybrid | `deep_prompts.py`, `hybrid_rules.py`, `confirm_stats.py`, `multicentre.py`, `posthoc_lorabig.py` | `confirm*_protocol.json`, `confirm*_stats.json` |
| Method 2 classifiers, CKKS error, DP cost | `run_analytic.py` | `results/analytic/` |
| Leakage of prompt updates | `prompt_privacy.py` | `privacy_confirm.json` |
| Leakage of the hybrid, DP | `hybrid_privacy.py`, `hybrid_personal.py`, `hybrid_dp_tuned.py` | `hybrid_*protocol.json` |
| Class sums and DP class means | `confirm_means_only.py`, `confirm_means_dp.py`, `means_privacy.py`, `means_dp_stats*.py`, `dp_means_attacks.py` | `confirm_means_*`, `attack_suite_B_*` |
| What to decrypt: masked solve | `decrypt_model_privacy.py`, `masked_solve_check.py`, `decrypt_model_lira.py`, `decrypt_model_mask.py`, `masked_solve_twosided_check.py`, `attack_suite.py` | `decrypt_model_*`, `attack_suite_*` |
| Masked solve as a tool; key authentication; ML-DSA; deviating participant | `masked_tool_check.py` (`apps/clinic_masked.py`, `apps/key_auth.py`) | `masked_tool_*` |
| Leakage predictor | `leakage_law.py`, `leakage_law_posthoc.py` | `leakage_law_*` |
| Calibrated Gram attack, audit of analytic FL uploads | `gram_tracing.py` | `gram_tracing_*` |
| Recheck of R0/ρ and whitened tracing (PMW) | `recheck_strong.py` | `recheck_strong_*` |
| Ciphertext cancellation and pairwise masks | `cancel_attack.py`, `mhe/cancel`, `mhe/pairmask` | `cancel_*` |
| Harvest now, decrypt later; hybrid ML-KEM | `pq_hndl.py`, `mhe/pq` | `pq_hndl_*` |
| Clinic in a browser tab (mixed consortium) | `web_clinic.py`, `apps/web_clinic`, `scripts/build_web.py` | `web_clinic_*` |
| Key authentication in clinic_tool and the browser clinic app | `keyauth_tool_check.py`, `keyauth_tool_stats.py`, `apps/web_clinic/app.html` | `masked_tool_protocol_amendment1.json`, `keyauth_tool_*` |
| Checks against a deviating participant; browser persistence and backup; hold-out rule | `tool_guard_check.py`, `tool_guard_stats.py`, `holdout_rule_sim.py`, `holdout_rule_stats.py`, `core/acceptance.py` | `tool_guard_*`, `holdout_rule_*` |
| Sum check against an inflated C (and a forged G) | `sum_check_sim.py`, `sum_check_e2e.py`, `sum_check_size.py`, `sum_check_stats.py`, `sum_check_adaptive{,_e2e,_stats}.py`, `core/sumcheck.py` | `sum_check_*` |
| Development check behind the noise floor 1e-4 (amendment 4) | `sum_check_floor_dev.py` | `sum_check_floor_dev.json` |
| Predictor errors on informative cells (post hoc) | `leakage_law_informative.py` | `leakage_law_informative.json` |
| Prompt pool and its ablation (profile v1); L2P (profiles v1 and v2) | `run_experiment.py`, `ablation_pool.py`, `l2p_real.py` | `results/` (other folders), `results/l2p_real/` |

Each protocol file records when it was fixed, the hypotheses, the seeds and
test images, the exact commands or queue, and the sha256 of the code it was
run with. Protocols from commit 70a48ea (1 December 2026) onward were
committed before their runs, and those since 4 December were also pushed
before their runs. Earlier protocols can only be dated by their file times.

`python scripts/check_protocol_hashes.py` compares every recorded hash with
the current files. No protocol file has changed (36 hashed). Of the 257 hashes
of code and result files, 56 (21 files) no longer match.

44 of them are files changed through protocol amendments, either of their own
protocol or, for `clinic_tool.py` and `clinic_app.js` in earlier protocols, of
a later one. There are fourteen such files:
- `dp_means_attacks.py`, `decrypt_model_lira.py` and `hybrid_means_only.py`;
- `clinic_tool.py`, its test and `tests/test_key_auth.py`, changed by
  `masked_tool_protocol_amendment1.json` (hashes before the change) and
  `..._amendment2.json` (the new hashes);
- the same `clinic_tool.py` and test, plus `tests/test_clinic_tool_keys.py`
  and the browser files `app.html`, `clinic_app.js`, `clinic.js` and
  `tests/test_web_app.py`, changed by `tool_guard_protocol.json` (hashes
  before the change) and its amendment 1 (the new hashes);
- `clinic_tool.py` and `clinic_app.js` again, changed by
  `sum_check_protocol.json` (hashes before the change) and its amendment 1
  (the new hashes); `sum_check_stats.py`, hashed in amendment 1 and fixed by
  amendment 2 (after the runs, before the statistics: a crash on a reported
  field);
- `core/sumcheck.py`, `tests/test_sumcheck.py`, `clinic_tool.py` and
  `clinic_app.js` once more, changed by `sum_check_protocol_amendment3.json`
  (hashes before the change, 584642d) and its amendment 4 (the new hashes,
  73dd57b; hashes of the files as stored in git, LF).

11 are hashes of six code files that were later extended for other
protocols or only reformatted (`hybrid_privacy.py`, `deep_prompts.py`,
`hybrid_personal.py`, `hybrid_dp_tuned.py`, `mhe/main.go`, `mhe/solve.go`).
1 is a result file that the runs extended. The hashed
versions are in the git history (`git show <commit>:<path>`):

| Protocol (`*.sha256`) | Script | Commit with the hashed version |
|---|---|---|
| `hybrid_privacy_protocol` | `experiments/hybrid_privacy.py` | 7c0dcb8 |
| `hybrid_privacy_full_protocol` | `experiments/hybrid_privacy.py`, `experiments/deep_prompts.py` | cef5220 |
| `hybrid_privacy_noisefix_protocol` | `experiments/hybrid_privacy.py` | ef8af5d |
| `hybrid_privacy_eps_protocol` | `experiments/hybrid_privacy.py`; `experiments/hybrid_personal.py` | ef8af5d; c8dcf20 |
| `hybrid_dp_more_protocol` | `experiments/hybrid_dp_tuned.py`, `experiments/hybrid_personal.py` | 0c65865 |
| `hybrid_means_only_protocol` | `experiments/hybrid_means_only.py` | fa9b376 |
| `lorabig_protocol` | `experiments/deep_prompts.py` | c1afd6d |
| `review11_posthoc_protocol` | `experiments/decrypt_model_lira.py` | d930443 (then amended) |
| `attack_suite_protocol` | `experiments/dp_means_attacks.py` | 6d853f3 (then amended) |
| `decrypt_model_protocol` | `mhe/main.go`, `mhe/solve.go` (extended by `review12_posthoc_protocol`, which hashes the new versions) | 755bc06 |
| `cancel_attack_protocol` | `apps/clinic_tool.py`, `tests/test_clinic_tool.py` | 7b49883 (then `cancel_attack_protocol_amendment1.json`, fa47aa0; `pq_hndl_protocol_amendment1.json`, e37833f; `masked_tool_protocol_amendment2.json`, 9a45d38) |
| `masked_tool_protocol` (+ amendment 1, hashes before the change) | `apps/clinic_tool.py`, `tests/test_key_auth.py`, `tests/test_clinic_tool.py` | 082a1ca (amendment 1: d95e5aa; new versions hashed in amendment 2: 9a45d38) |
| `masked_tool_protocol_amendment1` / `_amendment2`; `web_clinic_protocol` | `apps/web_clinic/clinic.js`; `app.html`, `clinic_app.js`, `tests/test_clinic_tool_keys.py`, `tests/test_web_app.py` | 9d9efeb (`clinic.js`); 9a45d38 (the others) |
| `tool_guard_protocol` (hashes before the change) | `apps/clinic_tool.py`, `apps/web_clinic/{app.html,clinic_app.js,clinic.js}`, `tests/test_clinic_tool.py`, `tests/test_clinic_tool_keys.py`, `tests/test_web_app.py` | c984a4e (new versions hashed in amendment 1: 75d1409) |
| `tool_guard_protocol_amendment1`, `sum_check_protocol`, `sum_check_protocol_amendment1` | `tests/test_web_app.py` (adapted to full-length fingerprints and share commitments; the page and the tool did not change) | 75d1409 |
| `sum_check_protocol` (hashes before the change); `sum_check_protocol_amendment1` | `apps/clinic_tool.py`, `apps/web_clinic/clinic_app.js`; `experiments/sum_check_stats.py` | a063f38 (new versions hashed in amendment 1: aa73331); aa73331 (fixed in amendment 2: cafdf82) |
| `sum_check_protocol`, `_amendment1`, `_amendment3` (hashes before the change) | `core/sumcheck.py`, `tests/test_sumcheck.py`, `apps/clinic_tool.py`, `apps/web_clinic/clinic_app.js` | aa73331 (new versions hashed in amendment 4: 73dd57b) |

`hybrid_privacy_eps_protocol.sha256` also hashes the starting state of
`hybrid_privacy_full_eps.json`, a result file that the runs then extended.
Some hashes were taken of a Windows checkout (`core.autocrlf true`), whose
text files have CRLF line endings. If `git show <commit>:<path> | sha256sum`
does not match, check `git show <commit>:<path> | sed 's/$/\r/' | sha256sum`.

## Installation

Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # for a CUDA build of torch see pytorch.org
python scripts/build_mhe.py          # threshold CKKS; downloads Go into .tools/ if needed
python scripts/check_setup.py
```

`requirements-lock.txt` pins the exact environment. `core/` and `tests/` need
only NumPy, SciPy and TenSEAL. torch, timm and medmnist are needed to turn
images into features and to train prompts or LoRA (GPU).

## Data

| Data | Used for | Source |
|---|---|---|
| MedMNIST+ 224×224 (Path, Blood, Derma, OCT, Pneumonia, Tissue, OrganA/C/S) | main experiments | https://medmnist.com, Zenodo 10519652 |
| PBC (Barcelona) and Raabin-WBC (split by smear); Kather 2016 and CRC-VAL-HE-7K | two-institution federations | `experiments/multicentre.py` |
| Kather et al. 2016, 8 classes, 10 slides (CC BY 4.0) | independent check of method 2, split by slide | https://zenodo.org/records/53169 |
| NLM malaria cell images, 200 patients | independent check of method 2, split by patient | https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html |

Features: `FCL_PROFILE=v2 python scripts/prepare_features.py` (images streamed by
`scripts/medmnist_images.py`, files `data/features_*_v2.npz`); without the
variable the same script gives the profile-v1 features.

## Reproducing

Every confirmatory result is reproduced by the commands in its protocol file,
for example:

```bash
python -c "import json; print(json.load(open('results/deep_prompts/attack_suite_protocol.json'))['commands'])"
```

Commands for some of the studies:

```bash
FCL_PROFILE=v2 python experiments/leakage_law.py --help
FCL_PROFILE=v2 python experiments/attack_suite.py --help
FCL_PROFILE=v2 python experiments/deep_prompts.py --help        # GPU
python experiments/run_analytic.py --parts L                     # method 2 classifiers
python run_all.py --quick                                        # profile-v1 rehearsal
```

DP class sums (the protocol `confirm_means_dp_protocol.json` was committed
before the runs in d5d674b). The pre-registered `means_dp_stats.py` takes about
eleven hours. `means_dp_stats_fast.py` draws the same random numbers in matrix
form and gives the same file; `tests/test_means_privacy.py` checks this.

```bash
python experiments/means_dp_stats_fast.py --runs results/deep_prompts/confirm_means_dp_runs.npz --summary results/deep_prompts/confirm_means_dp.json --out results/deep_prompts/confirm_means_dp_stats.json
```

Where the numbers of the paper (paper_v2) come from. Most numbers are read from
these files by the paper's build script; the ones below are typed into the text
and come from:

| Number in the paper | File |
|---|---|
| server's targeted test on ciphertexts 0.49–0.53; participant on decrypted prompt updates 0.69; hybrid's sums 0.97–1.00 | `results/deep_prompts/hybrid_privacy*.json`, `privacy_confirm.json` |
| DP-SGD of prompts: attack ≤ 0.57, BloodMNIST FAA 92.2 → 40.0 % | `results/deep_prompts/privacy_confirm.json` (Blood 150 non-IID, ε = 8, `lr0.03` rows) |
| new classes: LDA 78.0 %, vs prototypes / ridge / SLCA / clinic alone (+6.1, +3.9, +1.0, +7.3; SLCA best on test −0.4, 9/21) | `results/analytic/analytic_results.json` (part L) |
| L2P 42.3–56.8 % against LDA 86.8–93.4 % (15 rounds) | `results/l2p_real/l2p_real.json` |
| L2P with 30 rounds per task and tuned learning rates, own heads, against LDA (LB, seeds 131–135) | `results/l2p_real/l2p_budget.json` |
| L2P with pool and head exchanged, rounds and learning rate tuned, against LDA (LB2, seeds 161–165) | `results/l2p_real/l2p_shared_head.json` |
| traffic (6.0 / 23.7 / 30.0 / 8361.8 MiB; 5291 ciphertexts for ViT-Small) | ciphertext counts in `results/deep_prompts/confirm*.json` (`ciphertexts_per_client_per_round`) × the ciphertext size in `results/comm/comm_compare.json` |
| CKKS = plaintext in 270 of 270 runs; hybrid's FAA changes 0.61 pp against plaintext twins | `results/analytic/analytic_results.json`; `results/deep_prompts/confirm*_plain.json` against `confirm*.json` |
| Table 3 (new patients) | `confirm2_stats.json`, `confirm3_stats.json`, `confirm_views_stats.json`, `confirm4_stats.json`, `confirm_sites_blood_stats.json`, `confirm_sites_histo_stats.json` |
| equal labelled data, ten seeds, two groups (ED; Holm over eight comparisons) | `equal_data_s10_stats.json`, `equal_data_s10_holm8.json` (seeds 121–123 alone: `equal_data_stats.json`, `equal_data_S_stats.json`) |
| second network DINO ViT-S/16: equal data, leakage predictors (BB) | `backbone2_equal_stats.json`; `backbone2_leakage_stats.json` |
| DINO with its own learning rates, ten seeds, two groups; mixture against the sums alone (BT; Holm over twelve comparisons) | `backbone2_tuned_stats.json` |
| fixed mixture against the one-shot sums alone; collapsed LoRA runs (post hoc) | `equal_data_vs_oneshot_posthoc.json` (`scripts/equal_data_vs_oneshot.py`) |
| same images one hospital (CT plane) after another and mixed; fixed mixture against both of its parts (OC; Holm over eight tests) | `order_cost_stats.json` |
| gain of the fixed mixture by clinic size and class skew (SZ, seeds 181–188); LoRA at 400 images with learning rate 0.003 (post hoc) | `size_skew_stats.json`; `size_skew_lr003_posthoc_stats.json` |
| the same gain with learning rates 0.003 and 0.01 for every clinic size (SR, seeds 181–184) | `size_skew_rates_posthoc_stats.json` |
| equal data on seeds 124–130 alone; new classes with the dataset as the unit (post hoc) | `robustness_checks.json` (`scripts/robustness_checks.py`) |
| what each part of the fixed mixture adds (post hoc) | `mixture_parts_posthoc.json` (`scripts/mixture_parts.py`) |
| attacks on the clinic tool before and after each fix, 30 runs each, 10 with a browser clinic (AR) | `attack_repeats_stats.json` |
| P2 vs P3 with few reference images; patient-level membership | `leakage_mref_stats.json`; `patient_membership_stats.json` |

Plaintext runs of profile v2 (deterministic GPU mode) repeat bit for bit for
a given seed. CKKS adds random encryption noise, so encrypted runs differ
slightly between repetitions.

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

In threshold consortia every update declares, and signs, its number of new
images. Before a round, each clinic announces that number. `encrypt` then
postpones the round if another clinic would be isolated, and `apply --holdout`
keeps the joint model only if it passes the clinic's hold-out check:

```bash
python apps/clinic_tool.py announce --dir cons --state stateA --features A.npz --out cons/ann_0_r1.json
python apps/clinic_tool.py encrypt  --dir cons --state stateA --features A.npz --out updA.npz --announcements cons/ann_*_r1.json
python apps/clinic_tool.py apply    --dir cons --state stateA --updates upd*.npz --shares share*.npz --holdout holdoutA.npz
```

`init` refuses two clinics unless `--min-others 0` is given. The protocol
is described at the top of `apps/clinic_tool.py`.

The same clinic can run in a browser tab (`apps/web_clinic/app.html`, built by
`python scripts/build_web.py` and `python scripts/build_web_app.py`, which need
Go and the packages onnx, onnxscript and onnxruntime). The page carries
clinic_tool's protocol itself (threshold N-of-N, pairwise masks, optional
`--pq`) and writes the same files, so browser and clinic_tool clinics form one
consortium. It accepts only the steps of that protocol (keyshare, pin, pqkey,
pqpair, pqopen, encrypt, decshare, apply), checks the key material before
using it, never runs a command it is sent and never publishes a state or
plaintext file; the fingerprints it pins are typed into the page (or read from
the clinic's own disk), never taken from the job channel. It also runs the
participant checks of clinic_tool (`announce`, the isolation rule, the count
check and the hold-out check). It keeps its state in the browser's IndexedDB
across restarts. The **Backup** button writes the state to a file encrypted
under a password typed into the page (PBKDF2-SHA256, 600 000 iterations, then
AES-256-GCM). The file is restored only into an empty state, and only if no
update of the clinic newer than the backup is on the server. The browser may
still evict IndexedDB (`navigator.storage.persist()` was refused in headless
Edge), so keep the backup file. A file picker for the images is not built:
the images are read from `/data/clinic<P>/` on the page's own origin.

Threshold mode: `init --scheme threshold --parties N [--threshold-t t] [--pq]`;
see `python apps/clinic_tool.py --help` (`--pq` adds the hybrid X25519 +
ML-KEM-768 layer against harvest-now-decrypt-later).

The masked solve is a separate tool, `apps/clinic_masked.py` (protocol
`masked_tool`; build `python scripts/build_helpers.py` as well): after each
round every clinic holds the LDA of all data so far, while the sums stay
encrypted; ring degree 2^14 (128-bit post-quantum bound of the HE standard);
N-of-N only. See `python apps/clinic_masked.py --help` for setup and rounds.
It always checks the key material (`apps/key_auth.py`); `--pq` adds ML-KEM
sealing and hybrid Ed25519 + ML-DSA-65 signatures.

## Tests

```bash
python -m pytest -q                  # also with FCL_PROFILE=v2
python smoke_test.py
```

The tests check the following:
- method 2 equals pooled training and does not depend on the task order;
- CKKS gives identical results, and the server holds no secret key;
- the threshold scheme works:
  - the sum is exact;
  - nothing decrypts without a share;
  - 3-of-5 works with two clinics offline;
  - substituted or replayed ciphertexts and keys are rejected;
  - a clinic that cancels other clinics' ciphertexts gets the victim's
    statistics without pairwise masks and noise (refused) with them;
  - sealed decryption shares cannot be combined by the server;
  - a substituted collective key, key share or consortium description is
    refused before anything is encrypted, and with `--pq` ML-DSA stops a
    forged Ed25519 box key and an update without its ML-DSA signature
    (`tests/test_clinic_tool_keys.py`);
  - with X25519 keys alone the recorded folder gives every sum and, for
    t < N, every single update; with the hybrid ML-KEM layer it gives
    nothing, and a hybrid-sealed file needs both keys of its recipient;
- a clinic in headless Edge takes part in a round with a native clinic and
  leaks no secret to the aggregator (opt-in: `FCL_WEB_TEST=1`; needs Edge and
  `scripts/build_web.py`);
- the browser clinic app takes part in a round with a clinic_tool clinic,
  refuses a substituted key or description, jobs outside its protocol and
  file names outside the server's folder (opt-in: `FCL_WEB_TEST=1`,
  `tests/test_web_app.py`; needs `scripts/build_web_app.py` as well);
- the participant checks of `clinic_tool.py` (`tests/test_clinic_tool_guard.py`)
  work as follows:
  - two clinics need explicit consent;
  - a thin round is postponed, and a thin sum is refused;
  - the declared image count is signed, and a false count blocks the
    clinics;
  - the hold-out check rejects a poisoned round and keeps an honest one;
  - DP noise passes the count check;
  - a clinic that sends an inflated C is caught by the sum check and the
    honest clinics block (`tests/test_clinic_tool_sumcheck.py`;
    `tests/test_sumcheck.py` for `core/sumcheck.py`);
- the hold-out acceptance rule (`core/acceptance.py`) matches its definition;
- the masked solve returns the exact LDA;
- the attacks and the leakage predictor behave as specified;
- the privacy accountant matches reference values;
- `clinic_tool.py` runs end to end as separate processes;
- `clinic_masked.py` gives the plaintext LDA after every round and refuses a
  substituted Z or shift, a clinic's own product, cancelled and replayed
  updates, an unmasked matrix, isolating empty rounds, negative counts, a
  substituted collective key or consortium description and (with `--pq`) a
  key with a forged Ed25519 signature; a clinic with hold-out images does not
  adopt a poisoned model.

CI runs lint (ruff, gofmt, go vet) and the tests on Linux and Windows.

## Threat model and limitations

- **What the server and the participants see.** The server sees only
  ciphertexts. A participating clinic that decrypts sums sees the sum of the
  other clinics' contributions; with the masked solve it sees the released
  classifiers. Both leak membership, measured above. Only DP bounds this
  leakage, and in our settings DP cost more accuracy than the federation
  gained, or did not withstand all attacks.
- **Keys and collusion.**
  - In the single-key CKKS mode all clinics share one secret key.
  - Threshold mode removes the shared key for method 2.
  - Collusion of `t` clinics (or, for the masked solve, the server with one
    clinic) reveals the sums.
  - Signatures prevent substitution and replay, but not denial of service.
  - Pairwise masks stop ciphertext cancellation and the decryption of single
    updates by `t` colluders; they do not stop a clinic from sending garbage,
    and if only one honest clinic has new data in a round, the sum is its
    data. Since `tool_guard`, `clinic_tool.py` and the browser app refuse such
    a round. Every update signs its number of images, `encrypt --announcements`
    postpones a thin round before anything is written, and `decshare` refuses
    a thin sum. If a clinic declared images it did not send, honest clinics
    find out at `apply` and block. This stops only the exact recovery of one
    clinic's statistics: one image from a third clinic meets the default
    threshold, and membership leaks as in any small sum, whatever the
    threshold. The count check compares only trace(G) with the declared
    total; the sum check bounds C by G and that total (it catches strong
    inflation of C in rounds of a few hundred images, not weak or very large
    ones, and not under DP). A clinic listed for a round that sends
    nothing forces the round to be repeated (`--peers`).
  - The gaps of the masks found by a code review after the protocol (a set
    of clinics refused only if it was the clinic's last one; records written
    before the update was saved) are fixed by
    `cancel_attack_protocol_amendment1.json`. The images of a masked update
    stay spent when its round is repeated with other `--peers`: sending them
    again would let a deviating clinic, for t < N, take the difference of two
    decrypted sums and get the dropped clinic's statistics (checked in a
    2-of-5 run; regression test). Their cost: a failed round's images are
    lost to the model.
  - Signing keys and key fingerprints are assumed to be exchanged
    authentically.
  - **Collective public key (found 07.12, closed by
    `masked_tool_protocol_amendment1.json`).** Until that amendment
    `clinic_tool.py` did not check `mhe_cpk.bin` or the consortium
    description in the server's folder, and the key shares were unsigned: a
    server that put the public key of its own secret there decrypted the sum
    of every round alone (measured: relative error 4.9e-10; single updates
    stayed noise thanks to the pairwise masks), and one that edited
    `consortium.json` could switch `--pq` or the masks off. Now `keyshare`
    signs the share and records the description, and every clinic checks the
    key material before `tshare`, `pqpair`, `pqopen`, `encrypt`, `decshare`
    and `apply`; a state made by an older version is refused until
    `python apps/key_auth.py after-keyshare` is run. In single-key mode a
    clinic encrypts under its own `secret.ctx`, never under `public.ctx`.
    The browser clinic app does the same checks; the measurement harness
    `index.html` of `web_clinic_protocol` does not and is not a clinic (it
    also writes any file name the aggregator lists, `../state/...` included).
    Confirmed (`keyauth_tool_stats.json`, all hypotheses): honest rounds
    3.4e-10; every substitution refused by every clinic with no update written;
    with `--pq` ML-DSA stopped a forged Ed25519 key; the browser app decrypted
    the same sum as clinic_tool and refused every attack; key check <= 0.37 s.
  - Post-quantum: `clinic_tool.py` uses `mhe/pq` with `init --pq`
    (`pq_hndl_protocol_amendment1.json`; then `pqkey`, `pqpair`, `pqopen`
    at every clinic after `pin`); without `--pq` it seals with X25519
    alone. Ed25519 signatures are not post-quantum (this matters for an
    attacker who is active during the stream, not for recorded traffic);
    with `--pq`, `clinic_tool.py`, `clinic_masked.py` and the browser app
    add ML-DSA-65 (hybrid signatures; a consortium created with `--pq`
    before amendment 1 of `masked_tool` has no `pqsig` and keeps Ed25519
    alone). The
    masked solve's parameters are 128-bit only classically at n = 2^13
    (`mhe setup` fixes it); `clinic_masked.py` uses n = 2^14.
  - **Deviating participant.** Poisoning and free-riding are closed only
    partly.
    - `clinic_masked.py` refuses negative or cancelling class counts, and
      rounds in which the other clinics add fewer than `--min-others` images.
    - `clinic_tool.py` and the browser app do the same through signed image
      counts and announcements. They also check the trace of the decrypted Gram
      sum against the declared counts. Under DP (ε 1) this check tolerates
      over a thousand images, so it is nearly void.
    - With `--holdout`, all three keep the joint model only if it is not worse
      than the clinic's own model by more than 0.02 on the clinic's labelled
      hold-out images. Otherwise they fall back to the clinic's own data. This
      rule rejects honest joint models too: up to 18.8 % of rounds in
      simulation (DermaMNIST, 3 clinics), at an average cost of <= 0.004
      accuracy.
    - These checks do not catch fabricated statistics that match the
      declared count, Sybil clinics, or subtle or targeted poisoning. With
      N−1 colluding clinics, the victim's statistics are always isolated; this
      is a limit of any aggregation of sums.
    - Each clinic's number of new images per round is visible to the server
      and to the other clinics.
  - Browser clinic: whoever serves the page can serve code that takes the
    images or the key share. The aggregator is kept on another origin and
    never serves code, but the page's host (hospital IT or a release host with
    published hashes) must be trusted; browser extensions with access to the
    page are out of scope. The state, key share included, persists in the
    page origin's IndexedDB. Anyone with access to that browser profile can
    read it. The password backup protects only the exported file, and only as
    strongly as the password. The refusal of a stale backup relies on the
    updates that the aggregator lists, so a server that hides them can roll a
    restored clinic back. The page harness (`index.html`, `clinic.js`)
    starts only when the page and the aggregator are both on loopback.
    Measured in headless Edge on one desktop PC only. The app takes part in
    N-of-N consortia only (no t < N, no DP noise, no masked solve).
- **Method 2 is not new.** It is a linear classifier on a frozen backbone, and
  the analytic classifier itself is known (AFL, AFCL, Fed3R). The work studies
  its use with HE in continual learning, the leakage to participants, and what
  to decrypt.
- **"New patients" are random portions of one distribution.** Domain shift was
  tested separately: CT views and two hospitals.
- **Federation helps clinics of the same specialty**, not clinics of different
  ones.
- **Simulated clinics.** Clinics are simulated on one machine. `clinic_tool.py`
  uses separate processes and files, but no network.
- **Public datasets only.** The data are public, curated 2D datasets. This is
  not a clinical external validation.
