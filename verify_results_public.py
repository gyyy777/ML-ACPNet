#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from metric import evaluate_all_metrics


SUMMARY_METRICS = [
    "ACC",
    "SE",
    "SP",
    "AUC",
    "MCC",
    "F1-Score",
    "Hamming Loss",
    "Subset Accuracy",
    "F1_micro",
    "F1_macro",
    "AUC_micro",
    "AUC_macro",
    "AUPRC_micro",
    "AUPRC_macro",
]
COMPLEXITY_METRICS = ["Params(M)", "FLOPs(G)", "Inf-Time(ms)"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute saved fold metrics from released predictions and compare them with archived reports.",
    )
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
        help="Released run directory such as output/acp_mlc_best.",
    )
    parser.add_argument(
        "--model_dir",
        default="ours_protocol",
        help="Model directory under the run directory.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Prediction threshold. Defaults to the run snapshot threshold or 0.5.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-8,
        help="Maximum allowed absolute metric difference.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def fold_sort_key(path: Path) -> int:
    return int(path.name.split("_", 1)[1])


def write_summary_csv(path: Path, metrics_by_fold: list[dict]) -> None:
    rows = []
    for metric_name in SUMMARY_METRICS + COMPLEXITY_METRICS:
        values = [float(item[metric_name]) for item in metrics_by_fold if metric_name in item]
        if not values:
            continue
        rows.append(
            {
                "Model": "Ours",
                "Metric": metric_name,
                "Mean": float(np.mean(values)),
                "Std": float(np.std(values)),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    snapshot = load_json(run_dir / "config_snapshot.json")
    classes = snapshot.get("experiment_overrides", {}).get("classes", [])
    threshold = args.threshold
    if threshold is None:
        threshold = snapshot.get("experiment_overrides", {}).get("protocol_summary", {}).get("eval_threshold", 0.5)
    threshold = float(threshold)

    model_root = run_dir / args.model_dir
    fold_dirs = sorted(model_root.glob("Fold_*"), key=fold_sort_key)
    if not fold_dirs:
        raise FileNotFoundError(f"No fold directories found under {model_root}")

    metrics_by_fold: list[dict] = []
    verification_payload = {
        "run_dir": str(run_dir),
        "model_dir": args.model_dir,
        "threshold": threshold,
        "tolerance": float(args.tolerance),
        "folds": [],
        "max_abs_diff_across_folds": 0.0,
        "summary_differences": {},
    }

    for fold_dir in fold_dirs:
        pred_path = fold_dir / "predictions" / "predictions.pkl"
        report_path = fold_dir / "reports" / "test_report.json"
        payload = load_pickle(pred_path)
        report = load_json(report_path)
        recomputed = evaluate_all_metrics(
            y_true=np.asarray(payload["labels"]),
            y_prob=np.asarray(payload["outputs"]),
            threshold=threshold,
            classes=classes or None,
        )

        for metric_name in COMPLEXITY_METRICS:
            if metric_name in report:
                recomputed[metric_name] = float(report[metric_name])

        abs_diffs = {}
        for metric_name in SUMMARY_METRICS:
            abs_diffs[metric_name] = abs(float(recomputed[metric_name]) - float(report[metric_name]))
        fold_max_diff = max(abs_diffs.values()) if abs_diffs else 0.0
        verification_payload["max_abs_diff_across_folds"] = max(
            verification_payload["max_abs_diff_across_folds"],
            fold_max_diff,
        )
        verification_payload["folds"].append(
            {
                "fold": fold_dir.name,
                "prediction_file": str(pred_path),
                "report_file": str(report_path),
                "max_abs_diff": float(fold_max_diff),
                "metric_abs_diffs": abs_diffs,
            }
        )
        recomputed["Fold"] = fold_dir.name
        metrics_by_fold.append(recomputed)

    summary_csv_path = run_dir / "metrics" / "recomputed_summary_from_predictions.csv"
    summary_csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_summary_csv(summary_csv_path, metrics_by_fold)

    archived_summary_path = run_dir / "metrics" / "final_summary_standard.csv"
    if archived_summary_path.exists():
        archived_summary = pd.read_csv(archived_summary_path)
        recomputed_summary = pd.read_csv(summary_csv_path)
        for metric_name in SUMMARY_METRICS + COMPLEXITY_METRICS:
            old_row = archived_summary[(archived_summary["Model"] == "Ours") & (archived_summary["Metric"] == metric_name)]
            new_row = recomputed_summary[(recomputed_summary["Model"] == "Ours") & (recomputed_summary["Metric"] == metric_name)]
            if old_row.empty or new_row.empty:
                continue
            verification_payload["summary_differences"][metric_name] = {
                "mean_abs_diff": abs(float(old_row.iloc[0]["Mean"]) - float(new_row.iloc[0]["Mean"])),
                "std_abs_diff": abs(float(old_row.iloc[0]["Std"]) - float(new_row.iloc[0]["Std"])),
            }

    verification_path = run_dir / "metrics" / "verification_from_predictions.json"
    with verification_path.open("w", encoding="utf-8") as handle:
        json.dump(verification_payload, handle, indent=2, ensure_ascii=False)

    print(f"Saved recomputed summary to {summary_csv_path}")
    print(f"Saved verification report to {verification_path}")

    if verification_payload["max_abs_diff_across_folds"] > args.tolerance:
        raise SystemExit(
            f"Verification failed: max_abs_diff_across_folds={verification_payload['max_abs_diff_across_folds']:.6g} "
            f"> tolerance={args.tolerance:.6g}"
        )


if __name__ == "__main__":
    main()
