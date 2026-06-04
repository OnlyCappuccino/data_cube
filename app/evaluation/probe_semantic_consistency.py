from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.evaluation.metrics import average_precision_score, binary_auc, pr_auc, safe_div
from app.evaluation.probe_prediction_loader import merge_evidence_predictions


DEFAULT_CLASSES = ["building", "road", "water_body"]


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


def _semantic_set(row: dict[str, str], classes: list[str], prefix: str) -> set[str]:
    return {c for c in classes if str(row.get(f"{prefix}{c}", "0")).strip() in {"1", "true", "True"}}


def per_class_metrics(
    rows: list[dict[str, str]],
    *,
    classes: list[str] | None = None,
    label_ratio_threshold: float = 0.0,
    pred_score_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    classes = classes or DEFAULT_CLASSES
    out: list[dict[str, Any]] = []
    for concept in classes:
        y_true: list[int] = []
        y_score: list[float] = []
        for row in rows:
            y_true.append(1 if _float(row, f"{concept}_ratio") > label_ratio_threshold else 0)
            y_score.append(_float(row, f"pred_{concept}_score"))
        y_pred = [1 if score >= pred_score_threshold else 0 for score in y_score]
        tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
        fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
        tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
        fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        specificity = safe_div(tn, tn + fp)
        f1 = safe_div(2 * precision * recall, precision + recall)
        roc = binary_auc(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        pra = pr_auc(y_true, y_score)
        out.append(
            {
                "class": concept,
                "label_ratio_threshold": label_ratio_threshold,
                "pred_score_threshold": pred_score_threshold,
                "TP": tp,
                "FP": fp,
                "TN": tn,
                "FN": fn,
                "Accuracy": safe_div(tp + tn, tp + fp + tn + fn),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Specificity": specificity,
                "FPR": safe_div(fp, fp + tn),
                "FNR": safe_div(fn, fn + tp),
                "FDR": safe_div(fp, fp + tp),
                "Omission Error": safe_div(fn, fn + tp),
                "Commission Error": safe_div(fp, fp + tp),
                "Balanced Accuracy": (recall + specificity) / 2.0,
                "Support Positive": sum(y_true),
                "Support Negative": len(y_true) - sum(y_true),
                "ROC-AUC": "NA" if roc is None else roc,
                "ROC-AUC Reason": "single_class_y_true" if roc is None else "",
                "PR-AUC": "NA" if pra is None else pra,
                "Average Precision": "NA" if ap is None else ap,
            }
        )
    return out


def sample_metrics(
    rows: list[dict[str, str]],
    *,
    classes: list[str] | None = None,
    label_ratio_threshold: float = 0.0,
    pred_score_threshold: float = 0.5,
) -> list[dict[str, Any]]:
    classes = classes or DEFAULT_CLASSES
    out: list[dict[str, Any]] = []
    for row in rows:
        gt = {c for c in classes if _float(row, f"{c}_ratio") > label_ratio_threshold}
        pred = {c for c in classes if _float(row, f"pred_{c}_score") >= pred_score_threshold}
        inter = gt & pred
        union = gt | pred
        missing = sorted(gt - pred)
        spurious = sorted(pred - gt)
        if not gt and not pred:
            primary = "Empty-Empty Correct"
        elif pred == gt:
            primary = "Correct"
        elif gt and not pred:
            primary = "Complete Miss"
        elif gt.isdisjoint(pred):
            primary = "Complete Miss"
        else:
            primary = "Partial Match"
        flags = [primary]
        if spurious:
            flags.append("Over-recognition")
        if missing:
            flags.append("Under-recognition")
        out.append(
            {
                "image_id": row.get("image_id", ""),
                "image_path": row.get("image_path", ""),
                "Exact Match Ratio": 1.0 if gt == pred else 0.0,
                "Hamming Loss": (len(missing) + len(spurious)) / max(1, len(classes)),
                "Jaccard Similarity": 1.0 if not union else len(inter) / len(union),
                "Semantic Set Precision": safe_div(len(inter), len(pred)),
                "Semantic Set Recall": safe_div(len(inter), len(gt)),
                "Semantic Set F1": safe_div(2 * len(inter), len(gt) + len(pred)),
                "Over-prediction Count": len(spurious),
                "Under-prediction Count": len(missing),
                "Missing Semantics List": ";".join(missing),
                "Spurious Semantics List": ";".join(spurious),
                "Predicted Semantic Count": len(pred),
                "Ground-truth Semantic Count": len(gt),
                "Semantic Count Error": len(pred) - len(gt),
                "Error Type": primary,
                "Error Type Flags": ";".join(flags),
            }
        )
    return out


def summarize_error_types(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for row in rows:
        for flag in str(row.get("Error Type Flags", "")).split(";"):
            if flag:
                counts[flag] = counts.get(flag, 0) + 1
    total = max(1, len(rows))
    return [{"error_type": k, "count": v, "ratio": v / total} for k, v in sorted(counts.items())]


def threshold_sweep(
    rows: list[dict[str, str]],
    *,
    classes: list[str],
    label_ratio_thresholds: list[float],
    pred_score_thresholds: list[float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for lthr in label_ratio_thresholds:
        for pthr in pred_score_thresholds:
            pcs = per_class_metrics(rows, classes=classes, label_ratio_threshold=lthr, pred_score_threshold=pthr)
            f1_values = [float(r["F1"]) for r in pcs]
            commission_values = [float(r["Commission Error"]) for r in pcs]
            omission_values = [float(r["Omission Error"]) for r in pcs]
            sm = sample_metrics(rows, classes=classes, label_ratio_threshold=lthr, pred_score_threshold=pthr)
            out.append(
                {
                    "label_ratio_threshold": lthr,
                    "pred_score_threshold": pthr,
                    "macro_f1": sum(f1_values) / max(1, len(f1_values)),
                    "macro_commission_error": sum(commission_values) / max(1, len(commission_values)),
                    "macro_omission_error": sum(omission_values) / max(1, len(omission_values)),
                    "mean_jaccard": sum(float(r["Jaccard Similarity"]) for r in sm) / max(1, len(sm)),
                    "exact_match_ratio": sum(float(r["Exact Match Ratio"]) for r in sm) / max(1, len(sm)),
                }
            )
    return out


def evaluate_probe_semantic_consistency(
    evidence_csv: str | Path,
    predictions_csv: str | Path,
    output_dir: str | Path,
    *,
    classes: list[str] | None = None,
    label_ratio_thresholds: list[float] | None = None,
    pred_score_thresholds: list[float] | None = None,
    sample_size: int | None = None,
) -> dict[str, Any]:
    classes = classes or DEFAULT_CLASSES
    label_ratio_thresholds = label_ratio_thresholds or [0.01]
    pred_score_thresholds = pred_score_thresholds or [0.5]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    merged_csv = output / "openearthmap_probe_merged_evidence_predictions.csv"
    merge_info = merge_evidence_predictions(evidence_csv, predictions_csv, merged_csv, classes=classes)
    root_merged_csv = Path("reports") / "openearthmap_probe_merged_evidence_predictions.csv"
    if merged_csv.resolve() != root_merged_csv.resolve():
        root_merged_csv.parent.mkdir(parents=True, exist_ok=True)
        root_merged_csv.write_text(merged_csv.read_text(encoding="utf-8"), encoding="utf-8")
    rows = _read_csv(merged_csv)
    if sample_size is not None:
        rows = rows[:sample_size]
    default_lthr = label_ratio_thresholds[0]
    default_pthr = pred_score_thresholds[0]
    per_class = per_class_metrics(rows, classes=classes, label_ratio_threshold=default_lthr, pred_score_threshold=default_pthr)
    per_sample = sample_metrics(rows, classes=classes, label_ratio_threshold=default_lthr, pred_score_threshold=default_pthr)
    error_summary = summarize_error_types(per_sample)
    sweep = threshold_sweep(
        rows,
        classes=classes,
        label_ratio_thresholds=label_ratio_thresholds,
        pred_score_thresholds=pred_score_thresholds,
    )
    _write_csv(output / "probe_semantic_per_class_metrics.csv", per_class)
    _write_csv(output / "probe_semantic_sample_metrics.csv", per_sample)
    _write_csv(output / "probe_semantic_error_type_summary.csv", error_summary)
    _write_csv(output / "probe_semantic_threshold_sweep.csv", sweep)
    # Compatibility copies requested by the document.
    _write_csv(Path("reports") / "probe_semantic_per_class_metrics.csv", per_class)
    _write_csv(Path("reports") / "probe_semantic_error_type_summary.csv", error_summary)
    macro = {
        "row_count": len(rows),
        "label_ratio_threshold": default_lthr,
        "pred_score_threshold": default_pthr,
        "macro_f1": sum(float(r["F1"]) for r in per_class) / max(1, len(per_class)),
        "macro_precision": sum(float(r["Precision"]) for r in per_class) / max(1, len(per_class)),
        "macro_recall": sum(float(r["Recall"]) for r in per_class) / max(1, len(per_class)),
        "mean_jaccard": sum(float(r["Jaccard Similarity"]) for r in per_sample) / max(1, len(per_sample)),
        "exact_match_ratio": sum(float(r["Exact Match Ratio"]) for r in per_sample) / max(1, len(per_sample)),
    }
    (output / "probe_semantic_macro_micro_metrics.json").write_text(json.dumps(macro, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path("reports") / "probe_semantic_macro_micro_metrics.json").write_text(json.dumps(macro, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"merge": merge_info, "metrics": macro, "output_dir": str(output)}
