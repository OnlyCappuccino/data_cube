from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from app.evaluation.metrics import ndcg_at_k, safe_div
from app.evaluation.probe_prediction_loader import merge_evidence_predictions


DEFAULT_CLASSES = ["building", "road", "water_body"]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, 0.0) or 0.0)
    except ValueError:
        return 0.0


def _target_rows(rows: list[dict[str, str]], concept: str, label_ratio_threshold: float) -> list[dict[str, str]]:
    return [row for row in rows if _float(row, f"{concept}_ratio") > label_ratio_threshold]


def _rank(rows: list[dict[str, str]], concept: str, method: str, label_ratio_threshold: float) -> list[dict[str, str]]:
    if method == "oracle":
        return sorted(rows, key=lambda r: _float(r, f"{concept}_ratio"), reverse=True)
    if method == "probe":
        return sorted(rows, key=lambda r: _float(r, f"pred_{concept}_score"), reverse=True)
    # Metadata-only baseline deliberately ignores semantic masks/probe scores.
    return sorted(rows, key=lambda r: (r.get("region", ""), r.get("image_id", "")))


def retrieval_metrics_for_query(
    rows: list[dict[str, str]],
    concept: str,
    method: str,
    *,
    label_ratio_threshold: float = 0.0,
    k_values: list[int] | None = None,
) -> dict[str, Any]:
    k_values = k_values or [5, 10, 20]
    positives = {row.get("image_id", "") for row in _target_rows(rows, concept, label_ratio_threshold)}
    ranked = _rank(rows, concept, method, label_ratio_threshold)
    item: dict[str, Any] = {
        "query": concept,
        "method": method,
        "support_positive": len(positives),
        "candidate_count": len(rows),
    }
    relevance = [1 if row.get("image_id", "") in positives else 0 for row in ranked]
    for k in k_values:
        top = relevance[:k]
        hits = sum(top)
        item[f"Precision@{k}"] = safe_div(hits, len(top))
        item[f"Recall@{k}"] = safe_div(hits, len(positives))
        item[f"HitRate@{k}"] = 1.0 if hits > 0 else 0.0
        item[f"nDCG@{k}"] = ndcg_at_k(relevance, k)
    return item


def evaluate_semantic_retrieval(
    evidence_csv: str | Path,
    predictions_csv: str | Path,
    output_dir: str | Path,
    *,
    classes: list[str] | None = None,
    label_ratio_threshold: float = 0.0,
    pred_score_threshold: float = 0.5,
    sample_size: int | None = None,
) -> dict[str, Any]:
    del pred_score_threshold
    classes = classes or DEFAULT_CLASSES
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    merged_csv = output / "retrieval_merged_evidence_predictions.csv"
    merge_info = merge_evidence_predictions(evidence_csv, predictions_csv, merged_csv, classes=classes)
    rows = _read_csv(merged_csv)
    if sample_size is not None:
        rows = rows[:sample_size]
    metrics: list[dict[str, Any]] = []
    for concept in classes:
        for method in ("metadata_only", "probe_semantic_cube", "oracle_semantic_cube"):
            normalized = "metadata" if method == "metadata_only" else "probe" if method == "probe_semantic_cube" else "oracle"
            item = retrieval_metrics_for_query(rows, concept, normalized, label_ratio_threshold=label_ratio_threshold)
            item["method"] = method
            metrics.append(item)
    _write_csv(output / "retrieval_metrics.csv", metrics)
    _write_csv(Path("reports") / "retrieval_metrics.csv", metrics)
    summary: dict[str, Any] = {"merge": merge_info, "row_count": len(rows), "label_ratio_threshold": label_ratio_threshold}
    for method in ("metadata_only", "probe_semantic_cube", "oracle_semantic_cube"):
        subset = [r for r in metrics if r["method"] == method]
        summary[method] = {
            "mean_precision@10": sum(float(r["Precision@10"]) for r in subset) / max(1, len(subset)),
            "mean_recall@10": sum(float(r["Recall@10"]) for r in subset) / max(1, len(subset)),
            "mean_ndcg@10": sum(float(r["nDCG@10"]) for r in subset) / max(1, len(subset)),
        }
    (output / "retrieval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(output), "summary": summary}
