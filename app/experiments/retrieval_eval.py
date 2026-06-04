from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _parse_bool_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    text = str(value).strip().lower()
    if text in {"", "none", "null", "nan", "-1", "uncertain", "unknown", "ambiguous"}:
        return None
    if text in {"1", "true", "yes", "y", "positive", "present", "clear_positive", "reviewed_positive"}:
        return 1
    if text in {"0", "false", "no", "n", "negative", "absent"}:
        return 0
    try:
        return 1 if float(text) >= 0.5 else 0
    except ValueError:
        return None


def load_labels(labels_csv: str | Path, positive_column: str, hard_negative_column: str | None = None) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    with Path(labels_csv).open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None or "patch_id" not in reader.fieldnames:
            raise ValueError("labels CSV must contain patch_id")
        for row in reader:
            patch_id = str(row.get("patch_id") or "").strip()
            if not patch_id:
                continue
            rel = _parse_bool_label(row.get(positive_column)) if positive_column in row else None
            hard_type = str(row.get(hard_negative_column) or "").strip() if hard_negative_column and hard_negative_column in row else ""
            labels[patch_id] = {"relevance": rel, "hard_negative_type": hard_type}
    return labels


def load_results(results_csv: str | Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    with Path(results_csv).open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        required = {"query_id", "method", "rank", "patch_id"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError("results CSV must contain query_id, method, rank, patch_id")
        for row in reader:
            try:
                rank = int(float(str(row.get("rank") or "0")))
            except ValueError:
                continue
            patch_id = str(row.get("patch_id") or "").strip()
            if not patch_id:
                continue
            grouped[(str(row.get("query_id") or "q"), str(row.get("method") or "method"))].append(
                {"rank": rank, "patch_id": patch_id}
            )
    for key in grouped:
        grouped[key].sort(key=lambda x: x["rank"])
    return grouped


def _average_precision(rels: list[int]) -> float:
    hits = 0
    total = 0.0
    for i, rel in enumerate(rels, start=1):
        if rel:
            hits += 1
            total += hits / i
    return total / max(1, hits)


def _metrics_for_ranked_list(rows: list[dict[str, Any]], labels: dict[str, dict[str, Any]], ks: tuple[int, ...] = (5, 10, 20, 50)) -> dict[str, Any]:
    judged = []
    hard_types = []
    for row in rows:
        info = labels.get(row["patch_id"])
        if info is None or info.get("relevance") is None:
            # judged-only metrics: unjudged documents are ignored.
            continue
        judged.append(int(info["relevance"]))
        hard_types.append(str(info.get("hard_negative_type") or ""))
    out: dict[str, Any] = {"judged_count": len(judged), "positive_count": int(sum(judged))}
    total_relevant = max(1, sum(1 for item in labels.values() if item.get("relevance") == 1))
    for k in ks:
        top = judged[:k]
        if top:
            out[f"precision@{k}"] = float(sum(top) / len(top))
            out[f"recall@{k}"] = float(sum(top) / total_relevant)
            negatives = [1 - v for v in top]
            out[f"fpr@{k}"] = float(sum(negatives) / len(top))
        else:
            out[f"precision@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
            out[f"fpr@{k}"] = 0.0
    out["ap"] = _average_precision(judged)
    # Hard negative type breakdown at 20.
    k = 20
    breakdown: dict[str, int] = defaultdict(int)
    for rel, htype in zip(judged[:k], hard_types[:k]):
        if rel == 0 and htype:
            breakdown[htype] += 1
    out["hard_negative_breakdown@20"] = dict(breakdown)
    return out


def evaluate_retrieval_results(
    labels_csv: str | Path,
    results_csv: str | Path,
    *,
    positive_column: str = "is_flooded_building",
    hard_negative_column: str = "hard_negative_type",
) -> dict[str, Any]:
    labels = load_labels(labels_csv, positive_column=positive_column, hard_negative_column=hard_negative_column)
    results = load_results(results_csv)
    per_query: dict[str, Any] = {}
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (query_id, method), rows in results.items():
        metrics = _metrics_for_ranked_list(rows, labels)
        per_query[f"{method}/{query_id}"] = metrics
        by_method[method].append(metrics)
    method_summary: dict[str, Any] = {}
    for method, items in by_method.items():
        keys = sorted({k for item in items for k in item.keys() if isinstance(item.get(k), (int, float))})
        method_summary[method] = {k: float(sum(float(item.get(k, 0.0)) for item in items) / max(1, len(items))) for k in keys}
    return {
        "labels_csv": str(labels_csv),
        "results_csv": str(results_csv),
        "label_count": len(labels),
        "method_summary": method_summary,
        "per_query": per_query,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--results-csv", required=True)
    parser.add_argument("--positive-column", default="is_flooded_building")
    parser.add_argument("--hard-negative-column", default="hard_negative_type")
    args = parser.parse_args()
    print(json.dumps(evaluate_retrieval_results(
        args.labels_csv,
        args.results_csv,
        positive_column=args.positive_column,
        hard_negative_column=args.hard_negative_column,
    ), ensure_ascii=False, indent=2))
