#!/usr/bin/env python3
"""Recompute the data descriptor's study measures, including the evaluated model runs.

--dataset is the extracted KR-CMC-rPPG directory (metadata/ and pXXX/).
--validation is the validation supplement supplied with that dataset version.
--external contains PURE/RawData, MMPD, and UBFC-PHYS/RawData, obtained from their providers.
The supplement contains cohort totals, exclusion events, counts from the privacy evaluation,
fold-level error sums and out-of-fold errors from the evaluated checkpoints. These inputs
support numerical verification without original faces, clinical records or model weights.
Published comparator specifications and scheduled task durations are source/design facts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))
from summarize_release_benchmark import DISPLAY, FAMILIES, MODELS, TASK_LABELS, make_figure

DATASETS = {"KR-CMC-rPPG": "released", "PURE": "pure", "MMPD": "mmpd",
            "UBFC-rPPG": "ubfc_rppg", "UBFC-Phys": "ubfc_phys"}
BENCHMARK = [(DATASETS[f["training"]], DATASETS[f["test"]]) for f in FAMILIES.values()]
UTILITY_TEST = ("raw", "released", "pure", "ubfc_rppg", "mmpd")
UTILITY = [(train, test) for train in ("raw", "released") for test in UTILITY_TEST]
FILES = {"clinical_counts.json", "qc_exclusions.csv", "privacy_counts.csv",
         "model_error_totals.csv", "oof_errors.csv"}


def check_manifest(inputs):
    manifest = json.loads((inputs / "validation_manifest.json").read_text())
    if manifest["format"] != 1 or set(manifest["sha256"]) != FILES:
        raise ValueError("Incomplete or unsupported validation supplement")
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((inputs / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Validation input checksum mismatch: {name}")
    return manifest


def cohort_metrics(inputs, meta):
    clinical = json.loads((inputs / "clinical_counts.json").read_text())
    total = meta["participants"]
    if clinical["participants"] != total:
        raise ValueError("Clinical counts and release population differ")
    prevalence = {}
    for field in ("dm", "htn", "dyslipidemia"):
        n = clinical["cases"][field]
        if not isinstance(n, int) or not 0 <= n <= total:
            raise ValueError(f"Invalid case count: {field}")
        prevalence[field] = {"n": n, "denominator": total, "percent": 100 * n / total}
    bmi = clinical["bmi"]
    n = bmi["n"]
    if not isinstance(n, int) or not 2 <= n <= total:
        raise ValueError("Invalid BMI observation count")
    mean = bmi["sum"] / n
    sd = math.sqrt((bmi["sum_squares"] - n * mean * mean) / (n - 1))
    if not all(map(math.isfinite, (mean, sd))):
        raise ValueError("Invalid BMI moments")

    events = pd.read_csv(inputs / "qc_exclusions.csv")
    reasons = {"bvp_saturation", "hr_low", "spo2_low", "cms50e_sentinel", "severely_truncated"}
    counts = events.reason.value_counts().to_dict()
    missing = total * len(TASK_LABELS) - sum(meta["sessions_by_task"].values())
    if set(counts) != reasons or sum(counts.values()) != missing or len(events) != missing:
        raise ValueError("QC events and unreleased task slots disagree")
    spo2 = events.loc[events.reason.eq("spo2_low"), "observed_mean_spo2_pct"]
    if len(spo2) != 1 or not 0 <= spo2.iloc[0] <= 100:
        raise ValueError("Expected the documented sensor-contact exclusion")
    return {"clinical_prevalence": prevalence, "bmi": {"n": n, "mean": mean, "sample_sd": sd},
            "qc_excluded": counts, "excluded_session_mean_spo2_pct": float(spo2.iloc[0])}


def privacy_metrics(inputs, participants, sessions):
    df = pd.read_csv(inputs / "privacy_counts.csv")
    ratios = [1.00, 0.30, 0.10, 0.02]
    if sorted(df.keep_ratio) != sorted(ratios):
        raise ValueError("Expected one privacy count row per keep ratio")
    out = []
    for r in df.itertuples(index=False):
        counts = (r.participants, r.trials, r.detected, r.correct)
        if (not all(float(x).is_integer() for x in counts)
                or (r.participants, r.trials) != (participants, sessions)
                or not 0 <= r.correct <= r.detected <= r.trials or r.detected == 0):
            raise ValueError("Invalid counts for privacy evaluation")
        out.append({"keep_ratio": r.keep_ratio, "coefficients": max(1, int(64 * r.keep_ratio)),
                    "participants": r.participants, "trials": r.trials, "detected": r.detected, "correct": r.correct,
                    "detection_pct": 100 * r.detected / r.trials, "accuracy_detected_pct": 100 * r.correct / r.detected,
                    "overall_pct": 100 * r.correct / r.trials})
    return pd.DataFrame(out).sort_values("keep_ratio", ascending=False)


def model_metrics(inputs, refs):
    totals = pd.read_csv(inputs / "model_error_totals.csv", dtype={"fold": str}, keep_default_na=False)
    keys = ["analysis", "train", "test", "model"]
    expected = {(name, train, test, model) for name, pairs in [("benchmark", BENCHMARK), ("utility", UTILITY)]
                for train, test in pairs for model in MODELS}
    if (set(totals[keys].itertuples(index=False, name=None)) != expected
            or totals.duplicated(keys + ["fold"]).any()):
        raise ValueError("Missing, duplicated or unexpected model conditions")
    if (not np.isfinite(totals[["n", "ae_sum"]]).all().all() or (totals.n % 1 != 0).any()
            or (totals.n <= 0).any() or (totals.ae_sum < 0).any()):
        raise ValueError("Invalid model counts or error sums")
    protocol = json.loads((REPO / "protocol/analysis_protocol.json").read_text())
    external_counts = protocol["external_benchmark"]["fixed_session_counts"]
    kr_folds = refs.fold.astype(str).value_counts().to_dict()
    estimates = {}
    for key, group in totals.groupby(keys):
        _, train, test, _ = key
        counts = dict(zip(group.fold, group.n))
        if test in external_counts:
            target = dict.fromkeys(kr_folds, external_counts[test])
        elif train in external_counts:
            target = {"single": len(refs)}
        else:
            target = kr_folds
        if counts != target:
            raise ValueError(f"Unexpected evaluation coverage: {key}")
        if test in external_counts:
            estimates[key] = (group.ae_sum / group.n).mean()
        else:
            estimates[key] = group.ae_sum.sum() / group.n.sum()

    for test in ("released", "pure", "ubfc_rppg", "mmpd"):
        for model in MODELS:
            bench = estimates["benchmark", "released", test, model]
            utility = estimates["utility", "released", test, model]
            if f"{bench:.2f}" != f"{utility:.2f}":
                raise ValueError(f"Shared benchmark and utility condition differs: {test}/{model}")

    errors = pd.read_csv(inputs / "oof_errors.csv")
    unit = ["participant_key", "task"]
    if set(errors.model) != set(MODELS) or errors.duplicated(unit + ["model"]).any():
        raise ValueError("Duplicate or unknown out-of-fold model/session")
    if not np.isfinite(errors.ae).all() or errors.ae.lt(0).any():
        raise ValueError("Invalid session error")
    sessions = set(refs[unit].itertuples(index=False, name=None))
    for model, group in errors.groupby("model"):
        if set(group[unit].itertuples(index=False, name=None)) != sessions:
            raise ValueError(f"Incomplete out-of-fold errors: {model}")
        if not math.isclose(group.ae.mean(), estimates["benchmark", "released", "released", model], abs_tol=1e-10):
            raise ValueError(f"Out-of-fold errors and benchmark totals disagree: {model}")
    return estimates, errors


def write_model_outputs(inputs, ref, out):
    values, errors = model_metrics(inputs, ref)
    bench = []
    for family in FAMILIES.values():
        train, test = family["training"], family["test"]
        bench.append({"training_set": train, "test_set": test,
                      **{DISPLAY[m]: values["benchmark", DATASETS[train], DATASETS[test], m] for m in MODELS}})
    pd.DataFrame(bench).to_csv(out / "table8.csv", index=False, float_format="%.2f")
    utility, deltas = [], []
    for model in MODELS:
        for train in ("raw", "released"):
            utility.append({"model": DISPLAY[model], "train": train,
                            **{test: values["utility", train, test, model] for test in UTILITY_TEST}})
        for test in UTILITY_TEST:
            delta = values["utility", "released", test, model] - values["utility", "raw", test, model]
            deltas.append({"model": DISPLAY[model], "test": test, "delta_mae": delta})
    pd.DataFrame(utility).to_csv(out / "table10.csv", index=False, float_format="%.2f")
    pd.DataFrame(deltas).to_csv(out / "table10_changes.csv", index=False)
    source = inputs / "oof_errors.csv"
    figure, rows = make_figure(errors, {"path": str(source.resolve()),
                                         "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}, ref)
    (out / "figure3_values.json").write_text(json.dumps(figure, indent=2, allow_nan=False))
    pd.DataFrame(rows).to_csv(out / "Figure3_data.csv", index=False)


def run(script, *args):
    subprocess.run([sys.executable, str(REPO / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("dataset", "validation", "external", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    manifest = check_manifest(args.validation)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    marker = out / "INCOMPLETE"
    marker.touch()
    protocol = out / "protocol"
    stats = out / "statistics"
    run("analysis/release_statistics/build_reference_hr.py", "--release-root", args.dataset, "--output-dir", protocol)
    reference_path = protocol / "reference_hr.csv"
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != manifest["reference_sha256"]:
        raise ValueError("The dataset reference and the evaluated model runs do not match")
    run("analysis/release_statistics/summarize_release.py", "--release-root", args.dataset, "--protocol-dir", protocol,
        "--output-dir", stats, "--pure-root", args.external / "PURE/RawData", "--mmpd-root", args.external / "MMPD",
        "--ubfc-phys-root", args.external / "UBFC-PHYS/RawData")
    meta = json.loads((stats / "release_metadata_summary.json").read_text())
    refs = pd.read_csv(reference_path)
    cohort = cohort_metrics(args.validation, meta)
    (out / "clinical_and_qc.json").write_text(json.dumps(cohort, indent=2, allow_nan=False))
    privacy_metrics(args.validation, meta["participants"], len(refs)).to_csv(out / "table9.csv", index=False)
    write_model_outputs(args.validation, refs, out)
    run("analysis/release_figures/render_figure3.py", "--values", out / "figure3_values.json", "--output", out / "figure3")
    marker.rename(out / "COMPLETE")
    print(f"Completed analysis in {out}")


if __name__ == "__main__":
    main()
