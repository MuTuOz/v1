"""Faz 1 - DataSense-63: retrain/evaluate the 84-class models on the 63 features
that a live Raspberry Pi pcap capture can produce (8 DataSense inputs dropped).

Reuses pre_pi_app/researchfl (training, preprocessing, evaluation, formal HCM via
scripts/hcm_eval.py) and the script-28 protocol unchanged except for the input
feature list. Federated runs use datasense63_app/ (a hash-checked copy of
researchfl whose only change is the allowed results root). Outputs go to the new
directory results/datasense_net63_v1/; nothing historical is written.
Protected test files (test_episode.csv, test_web_diagnostic.csv) are never opened.

Stages (run in order):
  contract   feature contract, data/class audit, input hashes, environment
  control71  seed-42 71-feature reproduction control (centralized, local c1, flower)
  study      63-feature local x5 / centralized / flower for seeds 42, 52, 62
  compare    63 vs 71 comparison tables (global, per seed, unseen, HCM, categories)
  verify     read-only integrity checks -> verification.json
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/datasense_net63_v1"
BASE71 = ROOT / "results/pre_pi_research_v1"
APP = ROOT / "datasense63_app"
sys.path.insert(0, str(ROOT / "pre_pi_app"))

import numpy as np
import pandas as pd
import torch
from researchfl.common import CLASSES, FEATURES, FAMILY_OF, MLP, SCHEMA, class_weights, dump, prepare, save_checkpoint, sha, train_epochs, train_path
from researchfl.evaluation import evaluate_checkpoint, score, unseen_analysis

DROPPED = ["log_data-ranges_avg", "log_data-ranges_max", "log_data-ranges_min",
           "log_data-ranges_std_deviation", "log_data-types_count", "log_interval-messages",
           "log_messages_count", "network_fragmentation-score"]
FEATURES63 = [f for f in FEATURES if f not in DROPPED]
SEEDS = [42, 52, 62]
PORT = 39163
FLWR_HOME = Path.home() / ".flwr/datasense_net63_v1"
PROTECTED = ["test_episode.csv", "test_web_diagnostic.csv"]
DATA_FILES = ["train.csv", "validation.csv"] + [f"client_{i}_train.csv" for i in range(1, 6)]
# Expected true-path length: benign leaf depth 1, attack leaves depth 3.
EXPECTED_TP_FN = 3838 + 3 * 2648
KEYS = ["exact_subtype_accuracy", "subtype_macro_f1_observed", "attack_only_subtype_accuracy",
        "attack_only_subtype_macro_f1", "family_accuracy", "family_macro_f1_observed",
        "attack_detection_recall", "benign_false_positive_rate", "hcm_f1"]
HCM_KEYS = ["precision", "recall", "f1", "mcc", "accuracy", "specificity"]
CATS = ["exact_correct", "correct_family_wrong_subtype", "attack_predicted_benign",
        "benign_predicted_attack", "wrong_attack_family"]

assert len(FEATURES) == 71 and len(FEATURES63) == 63 and all(d in FEATURES for d in DROPPED)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def class_counts():
    t = pd.read_csv(ROOT / "data/validation_v1/train.csv", usecols=["label4"])
    return [int((t.label4 == s).sum()) for s in CLASSES]


def config(experiment_id, group, mode, features, seed=42, client_id=None):
    """Same keys/values as scripts/28 config(); only features and paths differ."""
    return {"experiment_id": experiment_id, "group": group, "mode": mode, "seed": seed,
            "partition": "original", "loss": "unweighted", "client_id": client_id,
            "features": list(features), "feature_set": f"datasense_{len(features)}",
            "batch_size": 128, "learning_rate": .001, "epochs": 15, "rounds": 15, "local_epochs": 1,
            "num_clients": 5, "clients_per_round": 5, "root": str(ROOT),
            "class_counts": json.loads((OUT / "audit/training_class_counts.json").read_text()),
            "optimizer": "Adam", "optimizer_state": "persistent for centralized/local; reset per federated round",
            "checkpoint_policy": "final only; no validation selection", "train_threads": 1,
            "client_shuffle_seed_rule": "federated: seed + 100*round + client_id; local/centralized: seed",
            "architecture": f"{len(features)}->64->32->84 ReLU"}


# --------------------------------------------------------------------------- contract
def contract():
    (OUT / "audit").mkdir(parents=True, exist_ok=False)
    for p in PROTECTED:
        assert not any(p in str(f) for f in [*DATA_FILES])
    t = pd.read_csv(ROOT / "data/validation_v1/train.csv")
    v = pd.read_csv(ROOT / "data/validation_v1/validation.csv")
    clients = [pd.read_csv(ROOT / f"data/validation_v1/client_{i}_train.csv") for i in range(1, 6)]
    assert len(t) == 22450 and len(v) == 6486 and [len(c) for c in clients] == [4430, 6216, 2901, 5103, 3800]
    assert [c for c in t if c.startswith(("network_", "log_"))] == FEATURES
    for d in [v, *clients]:
        assert all(f in d.columns for f in FEATURES63)
    # Class IDs and subtype->family mapping from TRAINING only.
    derived = ["benign"] + sorted(set(t.label4) - {"benign"})
    assert derived == CLASSES and len(CLASSES) == 84
    assert t.groupby("label4").label2.nunique().max() == 1
    assert t.drop_duplicates("label4").set_index("label4").label2.to_dict() == FAMILY_OF
    keys = list(t.columns[:8]); joined = pd.concat(clients, ignore_index=True)
    a = t.sort_values(keys).reset_index(drop=True); b = joined.sort_values(keys).reset_index(drop=True)
    assert not t.duplicated(keys).any() and a[keys].equals(b[keys])
    torch.testing.assert_close(prepare(a, FEATURES63), prepare(b, FEATURES63), rtol=0, atol=0)
    assert set(v.label4) <= set(CLASSES) and v.label4.nunique() == 28
    assert int((v.label2 == "benign").sum()) == 3838 and int((v.label2 != "benign").sum()) == 2648
    counts = class_counts()
    assert counts == json.loads((BASE71 / "audit/training_class_counts.json").read_text())
    dump(OUT / "audit/training_class_counts.json", counts)
    # Cross-check against the testbed_pipeline contract on its own branch (read via git show).
    tb = {"source": "git show origin/claude/testbed-pipeline:testbed_pipeline/feature_contract.py"}
    try:
        src = subprocess.run(["git", "show", "origin/claude/testbed-pipeline:testbed_pipeline/feature_contract.py"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        ns = {}; exec(compile(src, "feature_contract.py", "exec"), ns)
        tb.update({"available": True, "feature_version": ns["FEATURE_VERSION"], "count": len(ns["FEATURES"]),
                   "same_set_as_datasense63": set(ns["FEATURES"]) == set(FEATURES63),
                   "same_order_as_datasense63": ns["FEATURES"] == FEATURES63,
                   "note": "Model input order is the DataSense schema order (this contract). A live extractor "
                           "must reorder its columns to FEATURES63 before inference."})
        assert tb["same_set_as_datasense63"]
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        tb.update({"available": False, "error": str(e)})
    stats = []
    for f in FEATURES63:
        col = t[f].astype(float)
        stats.append({"feature": f, "train_nonzero_fraction": float((col != 0).mean()),
                      "train_nan": int(col.isna().sum()), "train_min": float(col.min()), "train_max": float(col.max())})
    dropped_stats = [{"feature": f, "train_nonzero_fraction": float((t[f].astype(float) != 0).mean()),
                      "train_unique": int(t[f].nunique())} for f in DROPPED]
    dump(OUT / "FEATURE_CONTRACT_datasense63.json", {
        "feature_version": "datasense_net63_v1", "count": 63, "features": FEATURES63,
        "order": "DataSense schema order (flower_subtype_app/seniorfl_subtype/schema.json) with the 8 dropped",
        "dropped": DROPPED, "dropped_count": 8,
        "dropped_reason": "not producible from a live Raspberry Pi pcap capture: 7 log_* inputs need a sensor/log "
                          "stream; network_fragmentation-score has an unknown original formula",
        "dropped_positions_in_71": [FEATURES.index(d) for d in DROPPED],
        "source_schema": "flower_subtype_app/seniorfl_subtype/schema.json",
        "source_schema_sha256": sha(ROOT / "flower_subtype_app/seniorfl_subtype/schema.json"),
        "researchfl_schema_sha256": sha(ROOT / "pre_pi_app/researchfl/schema.json"),
        "schema_features_equal": json.loads((ROOT / "flower_subtype_app/seniorfl_subtype/schema.json").read_text())["features"] == FEATURES,
        "preprocessing": "float64, NaN/+-Inf->0, clip +-1e8, signed log1p, float32 (researchfl.common.prepare)",
        "testbed_pipeline_contract_check": tb,
        "semantic_parity_with_datasense_extractor": "NOT VERIFIED",
        "training_feature_stats": stats, "dropped_feature_training_stats": dropped_stats})
    pd.DataFrame({"index": range(63), "feature": FEATURES63,
                  "index_in_71": [FEATURES.index(f) for f in FEATURES63]}).to_csv(OUT / "feature_contract_datasense63.csv", index=False)
    dump(OUT / "audit/data_audit.json", {
        "training_rows": len(t), "validation_rows": len(v), "client_sizes": [len(c) for c in clients],
        "validation_benign_rows": 3838, "validation_attack_rows": 2648, "observed_validation_subtypes": 28,
        "class_ids_from_training_only": True, "unique_family_per_subtype": True,
        "client_union_equals_train_keys_and_63_feature_tensors": True,
        "partitions_modified": False, "protected_tests_accessed": False,
        "input_sha256": {f"data/validation_v1/{n}": sha(ROOT / "data/validation_v1" / n) for n in DATA_FILES},
        "baseline71_input_sha256_match": True if _baseline_hashes_match() else False,
        "completed_utc": now()})
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
           "cpu_count": os.cpu_count(), "git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "packages": {m: __import__(m).__version__ for m in ["flwr", "ray", "torch", "numpy", "pandas", "sklearn", "psutil"]},
           "baseline71_environment": json.loads((BASE71 / "environment.json").read_text())["packages"],
           "note": "ray 2.55.1 was installed into this venv on 2026-11-29 for this experiment (flwr[simulation] extra); "
                   "pre-install freeze kept at ~/pip_freeze_before_ray_2026-11-29.txt",
           "source_sha256": {p: sha(ROOT / p) for p in ["scripts/38_datasense_net63.py", "scripts/hcm_eval.py",
                             "pre_pi_app/researchfl/common.py", "pre_pi_app/researchfl/evaluation.py",
                             "pre_pi_app/researchfl/client_app.py", "pre_pi_app/researchfl/server_app.py",
                             "datasense63_app/researchfl_net63/server_app.py", "datasense63_app/pyproject.toml"]}}
    dump(OUT / "environment.json", env)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (OUT / "requirements.freeze.txt").write_text(freeze)
    print("CONTRACT PASSED", flush=True)


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return None


def _baseline_hashes_match():
    old = json.loads((BASE71 / "audit/data_audit.json").read_text())["input_sha256"]
    return all(old[f"data/validation_v1/{n}"] == sha(ROOT / "data/validation_v1" / n) for n in DATA_FILES)


# --------------------------------------------------------------------------- training
def check_app_copy():
    for name in ["common.py", "client_app.py", "schema.json"]:
        if sha(ROOT / "pre_pi_app/researchfl" / name) != sha(APP / "researchfl_net63" / name):
            raise RuntimeError(f"datasense63_app copy diverged: {name}")


def fit(c):
    dest = OUT / c["group"] / c["experiment_id"]; dest.mkdir(parents=True, exist_ok=False)
    dump(dest / "config.json", c)
    if c["mode"] == "flower_fedavg":
        launch_flower(c, dest)
    else:
        torch.set_num_threads(c["train_threads"]); torch.manual_seed(c["seed"]); torch.use_deterministic_algorithms(True)
        model = MLP(len(c["features"]))
        path = train_path(ROOT, c, c["client_id"] if c["mode"] == "local_only" else None)
        df = pd.read_csv(path)
        started = time.perf_counter()
        history = train_epochs(model, df, c, c["seed"], c["epochs"], weights=class_weights(c["class_counts"], c["loss"]))
        pd.DataFrame(history).to_csv(dest / "training_history.csv", index=False)
        save_checkpoint(dest / "model.pt", model, c, training_rows=len(df), training_sha256=sha(path),
                        optimizer_steps=sum(h["optimizer_steps"] for h in history),
                        training_wall_seconds=time.perf_counter() - started)
    evaluate_checkpoint(ROOT, dest / "model.pt", dest)
    unseen_analysis(ROOT, dest / "predictions.csv", c["partition"], dest, c["experiment_id"])
    dump(dest / "COMPLETE.json", {"status": "complete", "checkpoint_sha256": sha(dest / "model.pt"),
                                  "prediction_sha256": sha(dest / "predictions.csv"), "completed_utc": now()})
    m = json.loads((dest / "metrics.json").read_text())
    print("COMPLETE", c["experiment_id"], m["exact_subtype_accuracy"], m["hcm_f1"], flush=True)
    return dest


def launch_flower(c, dest):
    check_app_copy()
    FLWR_HOME.mkdir(parents=True, exist_ok=True)
    text = (f'[superlink]\ndefault="net63"\n[superlink.net63]\naddress="127.0.0.1:{PORT}"\ninsecure=true\n'
            'options.num-supernodes=5\noptions.backend.name="ray"\noptions.backend.client-resources.num-cpus=1\n'
            'options.backend.client-resources.num-gpus=0.0\n')
    if not (FLWR_HOME / "config.toml").exists():
        (FLWR_HOME / "config.toml").write_text(text)
    elif (FLWR_HOME / "config.toml").read_text() != text:
        raise ValueError("Dedicated runtime configuration changed")
    env = os.environ.copy()
    env.update({"FLWR_HOME": str(FLWR_HOME), "FLWR_TELEMETRY_ENABLED": "0",
                "PATH": str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"})
    binary = Path(sys.executable).parent
    server_cmd = [str(binary / "flower-superlink"), "--insecure", "--simulation", "--disable-runtime-dependency-installation",
                  "--host", "127.0.0.1", "--port", str(PORT)]
    import tomli_w
    override = dest / "run_config.toml"
    override.write_text(tomli_w.dumps({"project-root": str(ROOT), "experiment-config": str((dest / "config.json").relative_to(ROOT))}))
    cmd = [str(binary / "flwr"), "run", str(APP), "net63", "--run-config", str(override), "--stream"]
    dump(dest / "launch.json", {"server_command": server_cmd, "command": cmd, "cwd": str(ROOT), "flower_home": str(FLWR_HOME),
                                "loopback_only": True, "label": "Flower 1.40 simulation (Ray backend), not physical deployment",
                                "app_copy_sha256": {n: sha(APP / "researchfl_net63" / n) for n in
                                                    ["common.py", "client_app.py", "server_app.py", "schema.json"]}})
    with (dest / "superlink.log").open("x") as sl:
        process = subprocess.Popen(server_cmd, cwd=ROOT, env=env, stdout=sl, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError("SuperLink startup failed")
                try:
                    with socket.create_connection(("127.0.0.1", PORT), timeout=.2):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError("SuperLink readiness timeout")
            with (dest / "simulation.log").open("x") as log:
                run = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            # flwr run --stream returns when the run finishes; wait for the checkpoint write.
            for _ in range(300):
                if (dest / "model.pt").exists():
                    break
                time.sleep(.2)
            if run.returncode or not (dest / "model.pt").exists():
                raise RuntimeError(f"Flower failed: {dest / 'simulation.log'}")
        finally:
            process.terminate(); process.wait(timeout=60)


def control71():
    """Same-environment reproduction of three seed-42 71-feature reference runs."""
    for mode, cid in [("centralized", None), ("local_only", 1), ("flower_fedavg", None)]:
        eid = f"control71_{'local_c1' if cid else ('flower' if mode == 'flower_fedavg' else 'centralized')}_s42"
        fit(config(eid, "control71", mode, FEATURES, 42, cid))
    rows = []
    for eid, ref in [("control71_centralized_s42", "phase03/ref_centralized_s42"),
                     ("control71_local_c1_s42", "phase01/ref_local_c1_s42"),
                     ("control71_flower_s42", "phase03/ref_flower_s42")]:
        new = pd.read_csv(OUT / "control71" / eid / "predictions.csv"); old = pd.read_csv(BASE71 / ref / "predictions.csv")
        a = torch.load(OUT / "control71" / eid / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
        b = torch.load(BASE71 / ref / "model.pt", map_location="cpu", weights_only=True)["state_dict"]
        rows.append({"control": eid, "reference": f"results/pre_pi_research_v1/{ref}",
                     "prediction_mismatches": int((new.predicted_subtype_id != old.predicted_subtype_id).sum()),
                     "max_abs_state_difference": max(float((a[k] - b[k]).abs().max()) for k in a)})
    pd.DataFrame(rows).to_csv(OUT / "control71/reproduction_vs_baseline71.csv", index=False)
    print(pd.DataFrame(rows).to_string(), flush=True)


def study():
    for seed in SEEDS:
        for i in range(1, 6):
            fit(config(f"net63_local_c{i}_s{seed}", "study", "local_only", FEATURES63, seed, i))
        fit(config(f"net63_centralized_s{seed}", "study", "centralized", FEATURES63, seed))
        fit(config(f"net63_flower_s{seed}", "study", "flower_fedavg", FEATURES63, seed))


# --------------------------------------------------------------------------- compare
def baseline_dir(mode, seed, cid):
    if mode == "local_only":
        return BASE71 / ("phase01" if seed == 42 else "phase03") / f"ref_local_c{cid}_s{seed}"
    return BASE71 / "phase03" / f"ref_{'flower' if mode == 'flower_fedavg' else 'centralized'}_s{seed}"


def flat(folder):
    m = json.loads((folder / "metrics.json").read_text())
    row = {k: m[k] for k in KEYS}
    row.update({f"hcm_{k}": m["hcm_metrics"][k] for k in HCM_KEYS})
    row.update({f"hcm_{k.upper()}": m["hcm_counts"][k] for k in ["tp", "tn", "fp", "fn"]})
    row.update({f"cat_{k}": m["hierarchical_errors"][k] for k in CATS})
    s = pd.read_csv(folder / "sample_hcm.csv"); p = pd.read_csv(folder / "predictions.csv")
    from hcm_eval import Counts, metrics as hm
    att = (p.true_family != "benign").to_numpy()
    am = hm(Counts(*(int(s.loc[att, k].sum()) for k in ["tp", "tn", "fp", "fn"])))
    row.update({"hcm_attack_truth_f1": am["f1"], "hcm_attack_truth_precision": am["precision"], "hcm_attack_truth_recall": am["recall"]})
    return row


def compare():
    dest = OUT / "comparison"; dest.mkdir(exist_ok=False)
    rows = []
    for seed in SEEDS:
        for mode, cid in [("centralized", None), ("flower_fedavg", None)] + [("local_only", i) for i in range(1, 6)]:
            name = {"centralized": "centralized", "flower_fedavg": "flower"}.get(mode, f"local_c{cid}")
            f63 = OUT / "study" / f"net63_{name}_s{seed}"; f71 = baseline_dir(mode, seed, cid)
            assert len(json.loads((f71 / "config.json").read_text())["features"]) == 71
            r63, r71 = flat(f63), flat(f71)
            for k in r63:
                rows.append({"mode": mode, "client_id": cid, "seed": seed, "metric": k, "features71": r71[k], "features63": r63[k],
                             "delta_63_minus_71": None if r63[k] is None or r71[k] is None else r63[k] - r71[k],
                             "dir63": str(f63.relative_to(ROOT)), "dir71": str(f71.relative_to(ROOT))})
    per_seed = pd.DataFrame(rows); per_seed.to_csv(dest / "per_seed_63_vs_71.csv", index=False)
    g = per_seed.groupby(["mode", "client_id", "metric"], dropna=False)
    summary = g.agg(features71_mean=("features71", "mean"), features71_std=("features71", "std"),
                    features63_mean=("features63", "mean"), features63_std=("features63", "std"),
                    delta_mean=("delta_63_minus_71", "mean"), delta_std=("delta_63_minus_71", "std"),
                    delta_min=("delta_63_minus_71", "min"), delta_max=("delta_63_minus_71", "max"),
                    seeds=("seed", "nunique")).reset_index()
    summary.to_csv(dest / "summary_63_vs_71.csv", index=False)
    # Locally unseen (client-relative) comparison, matched masks.
    urows = []
    for seed in SEEDS:
        for mode, cid in [("centralized", None), ("flower_fedavg", None)] + [("local_only", i) for i in range(1, 6)]:
            name = {"centralized": "centralized", "flower_fedavg": "flower"}.get(mode, f"local_c{cid}")
            for fs, folder in [(63, OUT / "study" / f"net63_{name}_s{seed}"), (71, baseline_dir(mode, seed, cid))]:
                u = pd.read_csv(folder / "locally_unseen.csv")
                if mode == "local_only":
                    u = u[u.client_id == cid]
                for _, r in u.iterrows():
                    urows.append({"features": fs, "mode": mode, "model_client_id": cid, "seed": seed, "client_id": int(r.client_id),
                                  "subset": r.subset, "samples": int(r.samples), "exact_subtype_accuracy": r.exact_subtype_accuracy,
                                  "family_accuracy": r.family_accuracy, "attack_detection_recall": r.attack_detection_recall,
                                  "hcm_f1": r.hcm_f1})
    u = pd.DataFrame(urows); u.to_csv(dest / "locally_unseen_63_and_71_per_seed.csv", index=False)
    us = u.groupby(["mode", "client_id", "subset", "features"], dropna=False)[["samples", "exact_subtype_accuracy", "family_accuracy",
                                                                               "attack_detection_recall", "hcm_f1"]].mean().reset_index()
    wide = us.pivot_table(index=["mode", "client_id", "subset", "samples"], columns="features",
                          values=["exact_subtype_accuracy", "family_accuracy", "attack_detection_recall", "hcm_f1"]).reset_index()
    wide.columns = ["_".join(str(x) for x in c if x != "") for c in wide.columns]
    for m in ["exact_subtype_accuracy", "family_accuracy", "attack_detection_recall", "hcm_f1"]:
        wide[f"{m}_delta"] = wide[f"{m}_63"] - wide[f"{m}_71"]
    wide.to_csv(dest / "locally_unseen_summary_63_vs_71.csv", index=False)
    # Per-class (subtype) recall/F1 deltas for centralized and flower, mean over seeds.
    prow = []
    for seed in SEEDS:
        for mode, name in [("centralized", "centralized"), ("flower_fedavg", "flower")]:
            for fs, folder in [(63, OUT / "study" / f"net63_{name}_s{seed}"), (71, baseline_dir(mode, seed, None))]:
                rep = pd.read_csv(folder / "subtype_report.csv", index_col=0).loc[CLASSES]
                for s, r in rep.iterrows():
                    if r["support"] > 0:
                        prow.append({"mode": mode, "seed": seed, "features": fs, "subtype": s, "family": FAMILY_OF[s],
                                     "support": int(r["support"]), "precision": r["precision"], "recall": r["recall"], "f1": r["f1-score"]})
    pc = pd.DataFrame(prow).groupby(["mode", "subtype", "family", "support", "features"])[["precision", "recall", "f1"]].mean().reset_index()
    pcw = pc.pivot_table(index=["mode", "subtype", "family", "support"], columns="features", values=["precision", "recall", "f1"]).reset_index()
    pcw.columns = ["_".join(str(x) for x in c if x != "") for c in pcw.columns]
    for m in ["precision", "recall", "f1"]:
        pcw[f"{m}_delta"] = pcw[f"{m}_63"] - pcw[f"{m}_71"]
    pcw.to_csv(dest / "per_observed_subtype_63_vs_71.csv", index=False)
    write_markdown(summary, wide, pcw, dest)
    print((dest / "COMPARISON.md").read_text(), flush=True)


def write_markdown(summary, wide, pcw, dest):
    lines = ["# DataSense-63 vs DataSense-71 (validation_v1, seeds 42/52/62)", "",
             "Means over 3 seeds; SD ddof=1. delta = 63 - 71. Rates on 0-1 scale. 71-feature numbers are the saved "
             "`results/pre_pi_research_v1` reference runs (not retrained here except the control71 reproduction).", ""]
    show = ["exact_subtype_accuracy", "subtype_macro_f1_observed", "attack_only_subtype_accuracy", "attack_only_subtype_macro_f1",
            "family_accuracy", "family_macro_f1_observed", "attack_detection_recall", "benign_false_positive_rate",
            "hcm_precision", "hcm_recall", "hcm_f1", "hcm_mcc", "hcm_attack_truth_f1",
            "cat_exact_correct", "cat_correct_family_wrong_subtype", "cat_attack_predicted_benign",
            "cat_benign_predicted_attack", "cat_wrong_attack_family", "hcm_TP", "hcm_FN", "hcm_FP", "hcm_TN"]
    for mode in ["centralized", "flower_fedavg"]:
        s = summary[summary["mode"] == mode].set_index("metric").loc[show]
        lines += [f"## {mode}", "", "| metric | 71 mean (sd) | 63 mean (sd) | delta mean [min, max] |", "|---|---:|---:|---:|"]
        for k, r in s.iterrows():
            lines.append(f"| {k} | {r.features71_mean:.4f} ({r.features71_std:.4f}) | {r.features63_mean:.4f} ({r.features63_std:.4f}) | "
                         f"{r.delta_mean:+.4f} [{r.delta_min:+.4f}, {r.delta_max:+.4f}] |")
        lines.append("")
    loc = summary[(summary["mode"] == "local_only")].set_index(["client_id", "metric"])
    lines += ["## local_only (per client, mean over seeds)", "", "| client | metric | 71 | 63 | delta |", "|---|---|---:|---:|---:|"]
    for cid in range(1, 6):
        for k in ["exact_subtype_accuracy", "family_accuracy", "attack_detection_recall", "benign_false_positive_rate", "hcm_f1"]:
            r = loc.loc[(float(cid), k)]
            lines.append(f"| {cid} | {k} | {r.features71_mean:.4f} | {r.features63_mean:.4f} | {r.delta_mean:+.4f} |")
    lines += ["", "## Locally unseen subtype subset A (exact subtype accuracy, mean over seeds)", "",
              "| client | samples | local 71 | local 63 | flower 71 | flower 63 | centralized 71 | centralized 63 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    a = wide[wide.subset == "A_unseen_subtype"]
    for cid in range(1, 6):
        def get(mode):
            r = a[(a["mode"] == mode) & (a.client_id == cid)]
            return r.iloc[0] if len(r) else None
        lo, fl, ce = get("local_only"), get("flower_fedavg"), get("centralized")
        lines.append(f"| {cid} | {int(fl.samples)} | {lo.exact_subtype_accuracy_71:.4f} | {lo.exact_subtype_accuracy_63:.4f} | "
                     f"{fl.exact_subtype_accuracy_71:.4f} | {fl.exact_subtype_accuracy_63:.4f} | {ce.exact_subtype_accuracy_71:.4f} | {ce.exact_subtype_accuracy_63:.4f} |")
    lines += ["", "## Largest per-subtype recall changes (centralized, mean over seeds)", "",
              "| subtype | support | recall 71 | recall 63 | delta |", "|---|---:|---:|---:|---:|"]
    c = pcw[pcw["mode"] == "centralized"].reindex(pcw[pcw["mode"] == "centralized"].recall_delta.abs().sort_values(ascending=False).index).head(10)
    for _, r in c.iterrows():
        lines.append(f"| {r.subtype} | {int(r.support)} | {r.recall_71:.4f} | {r.recall_63:.4f} | {r.recall_delta:+.4f} |")
    (dest / "COMPARISON.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- verify
def verify():
    report = {"checks": [], "started_utc": now()}

    def check(name, ok, **detail):
        report["checks"].append({"check": name, "passed": bool(ok), **detail})
        if not ok:
            print("FAIL", name, detail, flush=True)

    check_app_copy(); check("app_copy_hash_equal", True)
    contract = json.loads((OUT / "FEATURE_CONTRACT_datasense63.json").read_text())
    check("contract_63_features_schema_order", contract["features"] == FEATURES63 and len(set(FEATURES63)) == 63)
    check("contract_dropped_exact_8", contract["dropped"] == DROPPED and set(FEATURES) - set(FEATURES63) == set(DROPPED))
    audit = json.loads((OUT / "audit/data_audit.json").read_text())
    check("input_hashes_unchanged", all(sha(ROOT / k) == v for k, v in audit["input_sha256"].items()))
    val = pd.read_csv(ROOT / "data/validation_v1/validation.csv")
    folders = sorted(p.parent for p in OUT.glob("*/*/COMPLETE.json"))
    check("expected_run_count", len([f for f in folders if f.parent.name == "study"]) == 21, runs=len(folders))
    for folder in folders:
        eid = folder.name; c = json.loads((folder / "config.json").read_text())
        comp = json.loads((folder / "COMPLETE.json").read_text())
        check(f"{eid}:hashes", sha(folder / "model.pt") == comp["checkpoint_sha256"] and sha(folder / "predictions.csv") == comp["prediction_sha256"])
        ck = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        nf = len(c["features"]); sd = ck["state_dict"]
        check(f"{eid}:checkpoint_schema", ck["features"] == c["features"] and ck["classes"] == CLASSES and ck["family_of"] == FAMILY_OF
              and tuple(sd["net.0.weight"].shape) == (64, nf) and tuple(sd["net.4.weight"].shape) == (84, 32)
              and sum(v.numel() for v in sd.values()) == nf * 64 + 64 + 64 * 32 + 32 + 32 * 84 + 84, inputs=nf)
        if c["group"] == "study":
            check(f"{eid}:features_are_63", c["features"] == FEATURES63)
        p = pd.read_csv(folder / "predictions.csv")
        check(f"{eid}:6486_predictions", len(p) == 6486 and p.validation_row.tolist() == list(range(6486))
              and (p.true_subtype.to_numpy() == val.label4.to_numpy()).all())
        model = MLP(nf); model.load_state_dict(sd); model.eval()
        with torch.inference_mode():
            rep = np.concatenate([model(x).argmax(1).numpy() for x in prepare(val, ck["features"]).split(512)])
        check(f"{eid}:inference_reproduced", (rep == p.predicted_subtype_id.to_numpy()).all())
        m = json.loads((folder / "metrics.json").read_text())
        m2 = score(p.true_subtype_id.to_numpy(), p.predicted_subtype_id.to_numpy(), ROOT)
        check(f"{eid}:metrics_recomputed", all(m[k] == m2[k] for k in KEYS) and m["hcm_counts"] == m2["hcm_counts"])
        check(f"{eid}:categories_sum_6486", sum(m["hierarchical_errors"].values()) == 6486)
        h = m["hcm_counts"]; s = pd.read_csv(folder / "sample_hcm.csv")
        check(f"{eid}:hcm_tp_plus_fn", h["tp"] + h["fn"] == EXPECTED_TP_FN, tp_fn=h["tp"] + h["fn"])
        check(f"{eid}:hcm_sample_sum", {k: int(s[k].sum()) for k in ["tp", "tn", "fp", "fn"]} == h)
        cm = pd.read_csv(folder / "subtype_confusion.csv", index_col=0)
        check(f"{eid}:confusion_sum_6486", int(cm.to_numpy().sum()) == 6486 and cm.shape == (84, 84))
        if c["mode"] == "flower_fedavg":
            hist = pd.read_csv(folder / "training_history.csv"); cr = pd.read_csv(folder / "client_rounds.csv")
            sizes = {1: 4430, 2: 6216, 3: 2901, 4: 5103, 5: 3800}
            w_ok = all(abs(r.aggregation_weight - sizes[int(r.client_id)] / 22450) < 1e-12 for r in cr.itertuples())
            check(f"{eid}:fedavg_rounds_updates_weights", len(hist) == 15 and len(cr) == 75 and w_ok
                  and (hist.clients == 5).all() and (hist.selected_training_samples == 22450).all(),
                  max_aggregation_error=float(hist.aggregation_max_abs_error.max()),
                  examples_seen=int(hist.examples_seen.sum()))
        else:
            hist = pd.read_csv(folder / "training_history.csv")
            check(f"{eid}:epochs_15", len(hist) == 15, examples_seen=int(hist.examples.sum()))
    tested = [p for p in (ROOT / "data/validation_v1").iterdir() if p.name in PROTECTED]
    check("protected_tests_not_referenced_by_outputs", not any(n in (folder / "config.json").read_text()
          for folder in folders for n in PROTECTED), protected_files_present_on_disk=[p.name for p in tested])
    report["all_passed"] = all(c["passed"] for c in report["checks"])
    report["check_count"] = len(report["checks"]); report["completed_utc"] = now()
    path = OUT / f"verification_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    dump(path, report)
    print("VERIFY", "PASSED" if report["all_passed"] else "FAILED", report["check_count"], "checks ->", path.name, flush=True)
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["contract", "control71", "study", "compare", "verify"])
    a = p.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    {"contract": contract, "control71": control71, "study": study, "compare": compare, "verify": verify}[a.stage]()
