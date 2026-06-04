from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from app.evaluation.probe_inference import run_probe_inference


DEFAULT_CLASSES = ["building", "road", "water_body", "farmland", "forest"]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except ValueError:
        return 0.0


def _metrics(
    rows: list[dict[str, str]],
    *,
    classes: list[str],
    label_ratio_threshold: float,
    thresholds: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    per_class: list[dict[str, Any]] = []
    exact = 0
    jaccards: list[float] = []
    for concept in classes:
        tp = fp = tn = fn = 0
        for row in rows:
            y_true = _float(row, f"{concept}_ratio") > label_ratio_threshold
            y_pred = _float(row, f"pred_{concept}_score") >= thresholds[concept]
            if y_true and y_pred:
                tp += 1
            elif not y_true and y_pred:
                fp += 1
            elif not y_true and not y_pred:
                tn += 1
            else:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append(
            {
                "class": concept,
                "threshold": thresholds[concept],
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Support Positive": tp + fn,
                "Support Negative": tn + fp,
            }
        )
    for row in rows:
        gt = {c for c in classes if _float(row, f"{c}_ratio") > label_ratio_threshold}
        pred = {c for c in classes if _float(row, f"pred_{c}_score") >= thresholds[c]}
        union = gt | pred
        exact += int(gt == pred)
        jaccards.append(1.0 if not union else len(gt & pred) / len(union))
    macro = {
        "rows": len(rows),
        "label_ratio_threshold": label_ratio_threshold,
        "thresholds": thresholds,
        "macro_precision": sum(row["Precision"] for row in per_class) / max(1, len(per_class)),
        "macro_recall": sum(row["Recall"] for row in per_class) / max(1, len(per_class)),
        "macro_f1": sum(row["F1"] for row in per_class) / max(1, len(per_class)),
        "mean_jaccard": sum(jaccards) / max(1, len(jaccards)),
        "exact_match_ratio": exact / max(1, len(rows)),
    }
    return per_class, macro


def _merge_by_patch_id(gt_csv: str | Path, pred_csv: str | Path) -> list[dict[str, str]]:
    gt_rows = {row["patch_id"]: row for row in _read_csv(gt_csv)}
    rows: list[dict[str, str]] = []
    for pred in _read_csv(pred_csv):
        patch_id = pred.get("patch_id") or pred.get("image_id")
        if not patch_id or patch_id not in gt_rows:
            continue
        rows.append({**gt_rows[patch_id], **pred})
    return rows


def _tune_global(
    rows: list[dict[str, str]],
    *,
    classes: list[str],
    label_ratio_threshold: float,
    min_threshold: float,
    max_threshold: float,
    step: float,
) -> tuple[float, list[dict[str, Any]]]:
    best_threshold = 0.5
    best_key = (-1.0, -1.0)
    sweep: list[dict[str, Any]] = []
    steps = int(round((max_threshold - min_threshold) / step)) + 1
    for idx in range(steps):
        threshold = round(min_threshold + idx * step, 6)
        thresholds = {concept: threshold for concept in classes}
        _per, macro = _metrics(rows, classes=classes, label_ratio_threshold=label_ratio_threshold, thresholds=thresholds)
        sweep.append({"threshold": threshold, **{k: v for k, v in macro.items() if k != "thresholds"}})
        key = (float(macro["macro_f1"]), -abs(threshold - 0.5))
        if key > best_key:
            best_key = key
            best_threshold = threshold
    return best_threshold, sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune probe thresholds on a calibration domain and optionally validate on a held-out domain.")
    parser.add_argument("--calibration-csv", required=True, help="Ground-truth calibration CSV with image_path and *_ratio columns.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--label-ratio-threshold", type=float, default=0.005)
    parser.add_argument("--min-threshold", type=float, default=0.05)
    parser.add_argument("--max-threshold", type=float, default=0.95)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-merged-csv", default=None, help="Optional held-out merged CSV with *_ratio and pred_*_score columns.")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prediction_csv = output / "calibration_probe_predictions.csv"
    if not prediction_csv.exists():
        run_probe_inference(
            args.calibration_csv,
            args.checkpoint,
            prediction_csv,
            classes=args.classes,
            image_size=None,
            batch_size=args.batch_size,
        )

    calibration_rows = _merge_by_patch_id(args.calibration_csv, prediction_csv)
    _write_csv(output / "calibration_merged_predictions.csv", calibration_rows)
    threshold, sweep = _tune_global(
        calibration_rows,
        classes=args.classes,
        label_ratio_threshold=args.label_ratio_threshold,
        min_threshold=args.min_threshold,
        max_threshold=args.max_threshold,
        step=args.step,
    )
    thresholds = {concept: threshold for concept in args.classes}
    _write_csv(output / "calibration_global_threshold_sweep.csv", sweep)
    per_class, macro = _metrics(calibration_rows, classes=args.classes, label_ratio_threshold=args.label_ratio_threshold, thresholds=thresholds)
    _write_csv(output / "calibration_metrics_selected_threshold.csv", per_class)

    result: dict[str, Any] = {
        "protocol": "threshold selected only on calibration CSV; validation CSV is read-only held-out reporting",
        "classes": args.classes,
        "label_ratio_threshold": args.label_ratio_threshold,
        "selected_global_threshold": threshold,
        "calibration": macro,
    }
    if args.validation_merged_csv:
        validation_rows = _read_csv(args.validation_merged_csv)
        val_per_class, val_macro = _metrics(validation_rows, classes=args.classes, label_ratio_threshold=args.label_ratio_threshold, thresholds=thresholds)
        _write_csv(output / "validation_metrics_selected_threshold.csv", val_per_class)
        result["validation"] = val_macro

    (output / "threshold_calibration_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
