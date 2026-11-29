# datasense_net63_v1 — Faz 1: DataSense-63 retraining (2026-11-29)

**Goal:** a version of the 84-class models whose inputs can all be produced from a live
Raspberry Pi pcap capture. 8 of the 71 DataSense inputs were removed and local-only ×5,
centralized and Flower FedAvg were retrained with the matched validation_v1 protocol, seeds 42/52/62.

* Removed (exactly): `log_data-ranges_avg/max/min/std_deviation`, `log_data-types_count`,
  `log_interval-messages`, `log_messages_count`, `network_fragmentation-score`.
* Contract: [FEATURE_CONTRACT_datasense63.json](FEATURE_CONTRACT_datasense63.json),
  [feature_contract_datasense63.csv](feature_contract_datasense63.csv). The 63 features keep the DataSense schema order.
  They are the same **set** as `testbed_pipeline/feature_contract.py` on `claude/testbed-pipeline` (testbed_net_v1), but
  **not the same order**. A live extractor must reorder its columns to this contract before inference.
* Protocol (identical to `results/pre_pi_research_v1` reference runs except the input list): 63→64→32→84 ReLU
  (8,948 parameters), batch 128, Adam 0.001, local/centralized 15 epochs with persistent Adam, Flower 1.40
  **simulation** (Ray), 5 clients, 15 rounds × 1 local epoch, all clients every round, weights n_i/22450,
  Adam reset per round, client shuffle seed `seed+100*round+client_id`, one PyTorch thread, deterministic algorithms.
  Final checkpoint only; there is no validation-based selection. Class IDs and the family map are derived from training only (benign=0, attack subtypes sorted).
* Data: `data/validation_v1/` train (22,450), client_1..5_train (4,430/6,216/2,901/5,103/3,800, unchanged), validation (6,486).
  SHA-256 hashes are in [audit/data_audit.json](audit/data_audit.json) and are identical to the 71-feature study's inputs.
  The protected test files were not opened.

## Layout

| path | content |
|---|---|
| `study/net63_{local_cN,centralized,flower}_s{42,52,62}/` | 21 runs: `config.json`, `model.pt`, `training_history.csv` (+ `client_rounds.csv`, `client_identity_audit.json`, Flower logs), `metrics.json` (includes formal HCM), `predictions.csv`, subtype/family/detection `*_report.csv` + `*_confusion.csv`, `sample_hcm.csv`, `locally_unseen*.csv`, `evaluation_masks.csv` |
| `control71/` | same-environment seed-42 71-feature reproduction of centralized, local c1 and Flower. All three are **bitwise identical** to the saved references (0 prediction mismatches, max state difference 0.0): [reproduction_vs_baseline71.csv](control71/reproduction_vs_baseline71.csv) |
| `comparison/` | [COMPARISON.md](comparison/COMPARISON.md), [summary_63_vs_71.csv](comparison/summary_63_vs_71.csv), [per_seed_63_vs_71.csv](comparison/per_seed_63_vs_71.csv), [locally_unseen_summary_63_vs_71.csv](comparison/locally_unseen_summary_63_vs_71.csv), [per_observed_subtype_63_vs_71.csv](comparison/per_observed_subtype_63_vs_71.csv) |
| `verification_*.json` | 267 read-only checks, all passed: 6,486 predictions/run, re-inference equality, metric recomputation, 5 categories sum to 6,486, HCM TP+FN = 11,782, sample HCM sums, 84×84 confusion sums, checkpoint schema 63 in/84 out, FedAvg 15 rounds/75 updates/weights n_i/22450, input hashes, app-copy hashes |
| `logs/` | exact commands (`*.cmd`) and stdout logs per stage, unit-test log (17 tests OK) |
| `environment.json`, `requirements.freeze.txt` | runtime, package versions, git commit, source hashes |
| `PROJECT_STATUS_before.md` | byte copy of PROJECT_STATUS.md before this milestone |

Code: [scripts/38_datasense_net63.py](../../scripts/38_datasense_net63.py) (stages contract → control71 → study → compare → verify),
[datasense63_app/](../../datasense63_app/) (hash-checked copy of `pre_pi_app/researchfl`; the only change is the allowed results root in `server_app.py`),
[tests/test_datasense_net63.py](../../tests/test_datasense_net63.py). Training, preprocessing, evaluation and HCM call the unchanged
`pre_pi_app/researchfl` and `scripts/hcm_eval.py`. The historical sources were not edited.

## Main results (mean over 3 seeds; delta = 63 − 71)

| metric | centralized 71 → 63 (Δ) | Flower 71 → 63 (Δ) |
|---|---|---|
| exact subtype accuracy | 0.6982 → 0.6937 (−0.0045) | 0.6472 → 0.6474 (+0.0003) |
| subtype macro F1 (28 observed) | 0.3811 → 0.3849 (+0.0038) | 0.1263 → 0.1388 (+0.0125) |
| attack-only subtype accuracy | 0.2777 → 0.2752 (−0.0025) | 0.1362 → 0.1366 (+0.0004) |
| derived family accuracy | 0.8500 → 0.8464 (−0.0036) | 0.7809 → 0.7677 (−0.0132) |
| derived family macro F1 (7 observed) | 0.6226 → 0.6193 (−0.0033) | 0.3879 → 0.3622 (−0.0257) |
| attack detection recall | 0.7754 → 0.7824 (+0.0069) | 0.7189 → 0.7064 (−0.0125) |
| benign false-positive rate | 0.0117 → 0.0175 (+0.0058) | 0.0003 → 0.0001 (−0.0002) |
| formal HCM F1 | 0.7392 → 0.7355 (−0.0037) | 0.6640 → 0.6553 (−0.0086) |
| formal HCM MCC | 0.6639 → 0.6589 (−0.0050) | 0.5455 → 0.5305 (−0.0150) |

The seed-to-seed SD (centralized exact acc. ≈0.010, Flower ≈0.003–0.014) is of the same order as most deltas. The
8 dropped inputs therefore made **at most a small contribution** under this protocol. The largest consistent loss is Flower
derived-family accuracy/macro F1 and detection recall, which is negative for all 3 seeds. Centralized HCM F1/MCC are also negative for all 3 seeds, but by less than 0.01.
The exception is client-relative transfer to client 4's known-family missing subtypes (subset C4, 168 rows). There Flower drops from 0.2639
(71) to 0.0040 (63) exact accuracy. Per-subtype changes of up to ±0.36 recall occur only on 12-row classes. Three seeds
on one fixed split are not significance tests, and seed variability is not independent-session uncertainty.

## Limitations

* This model was produced to be **Pi-deployable**. Semantic parity between a live pcap extractor and DataSense's network
  features is **still not verified**. Removing the 8 inputs only removes the features that were structurally impossible to produce. The 7 `log_*`
  features were dropped structurally (there is no sensor/log stream), and `network_fragmentation-score` was dropped because its formula is unknown.
* Validation covers 28/84 subtypes and 7/8 families (no web). Episode IDs are heuristic, and the benign rows are a temporal holdout.
* Flower runs are a simulation on one WSL2 x86 machine. No Pi, network or energy measurement was made in this phase.
* Environment: WSL2, Python 3.12.3, torch 2.15.0+cpu, flwr 1.40.0, ray 2.55.1. The reference runs used torch 2.14.1; control71 shows
  the difference has no effect for these runs. `ray==2.55.1` (the flwr[simulation] pin) was installed into the venv for this phase.
  A pre-install freeze was kept at `~/pip_freeze_before_ray_2026-11-29.txt`.
* `data/` lives outside the git checkout (`../../data`). A local, git-excluded symlink `data -> ../../data` was used so that
  all recorded paths remain `data/validation_v1/...`.

No failures occurred in this phase's stages. The only adjustment was the ray install above.
