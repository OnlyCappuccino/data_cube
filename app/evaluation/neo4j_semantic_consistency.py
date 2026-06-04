from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from app.evaluation.probe_semantic_consistency import (
    DEFAULT_CLASSES,
    _write_csv,
    per_class_metrics,
    sample_metrics,
    summarize_error_types,
    threshold_sweep,
)


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[idx : idx + size] for idx in range(0, len(items), size)]


def _status_score(status: str | None) -> float:
    return 1.0 if (status or "").strip().lower() == "present" else 0.0


def _better_evidence(prev: dict[str, Any] | None, item: dict[str, Any]) -> dict[str, Any]:
    if prev is None:
        return item
    prev_probe = prev.get("probe_score")
    next_probe = item.get("probe_score")
    if next_probe is not None and (prev_probe is None or _float(next_probe) > _float(prev_probe)):
        return item
    status_rank = {"present": 3, "uncertain": 2, "absent": 1}
    prev_rank = status_rank.get(str(prev.get("status") or "").lower(), 0)
    next_rank = status_rank.get(str(item.get("status") or "").lower(), 0)
    if next_rank > prev_rank:
        return item
    if next_rank == prev_rank and _float(item.get("fused_confidence")) > _float(prev.get("fused_confidence")):
        return item
    return prev


def fetch_neo4j_semantic_evidence(
    *,
    uri: str,
    username: str,
    password: str,
    patch_ids: list[str],
    classes: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    evidence: dict[tuple[str, str], dict[str, Any]] = {}
    driver = GraphDatabase.driver(uri, auth=(username, password))
    query = """
    MATCH (p:Patch)-[:HAS_EVIDENCE]->(e:SemanticEvidence)
    WHERE p.patch_id IN $patch_ids
      AND e.concept IN $concepts
    RETURN p.patch_id AS patch_id,
           e.concept AS concept,
           e.status AS status,
           e.probe_score AS probe_score,
           e.confidence AS confidence,
           e.fused_confidence AS fused_confidence
    """
    try:
        with driver.session() as session:
            for patch_chunk in _chunks(patch_ids, 250):
                rows = session.run(query, patch_ids=patch_chunk, concepts=classes)
                for row in rows:
                    item = {
                        "patch_id": row["patch_id"],
                        "concept": row["concept"],
                        "status": row["status"],
                        "probe_score": row["probe_score"],
                        "confidence": row["confidence"],
                        "fused_confidence": row["fused_confidence"],
                    }
                    key = (str(item["patch_id"]), str(item["concept"]))
                    evidence[key] = _better_evidence(evidence.get(key), item)
    finally:
        driver.close()
    return evidence


def _build_metric_rows(
    label_rows: list[dict[str, str]],
    evidence: dict[tuple[str, str], dict[str, Any]],
    *,
    classes: list[str],
    mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label_row in label_rows:
        patch_id = str(label_row.get("patch_id") or label_row.get("image_id") or "")
        row: dict[str, Any] = {
            "patch_id": patch_id,
            "image_id": label_row.get("image_id", ""),
            "image_path": label_row.get("image_path", ""),
        }
        for concept in classes:
            row[f"{concept}_ratio"] = label_row.get(f"{concept}_ratio", "0")
            ev = evidence.get((patch_id, concept))
            status = str(ev.get("status") if ev else "missing")
            probe_score = ev.get("probe_score") if ev else None
            row[f"neo4j_{concept}_status"] = status
            row[f"neo4j_{concept}_probe_score"] = "" if probe_score is None else probe_score
            row[f"neo4j_{concept}_confidence"] = "" if ev is None else ev.get("confidence")
            row[f"neo4j_{concept}_fused_confidence"] = "" if ev is None else ev.get("fused_confidence")
            if mode == "status":
                row[f"pred_{concept}_score"] = _status_score(status)
            else:
                row[f"pred_{concept}_score"] = _float(probe_score)
        rows.append(row)
    return rows


def _macro_summary(
    rows: list[dict[str, Any]],
    per_class: list[dict[str, Any]],
    per_sample: list[dict[str, Any]],
    *,
    label_ratio_threshold: float,
    pred_score_threshold: float,
    mode: str,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "row_count": len(rows),
        "label_ratio_threshold": label_ratio_threshold,
        "pred_score_threshold": pred_score_threshold,
        "macro_f1": sum(float(r["F1"]) for r in per_class) / max(1, len(per_class)),
        "macro_precision": sum(float(r["Precision"]) for r in per_class) / max(1, len(per_class)),
        "macro_recall": sum(float(r["Recall"]) for r in per_class) / max(1, len(per_class)),
        "mean_jaccard": sum(float(r["Jaccard Similarity"]) for r in per_sample) / max(1, len(per_sample)),
        "exact_match_ratio": sum(float(r["Exact Match Ratio"]) for r in per_sample) / max(1, len(per_sample)),
    }


def evaluate_neo4j_semantic_consistency(
    evidence_csv: str | Path,
    output_dir: str | Path,
    *,
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "password",
    classes: list[str] | None = None,
    label_ratio_threshold: float = 0.0,
    pred_score_threshold: float = 0.5,
) -> dict[str, Any]:
    classes = classes or DEFAULT_CLASSES
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    label_rows = _read_csv(evidence_csv)
    patch_ids = [str(row.get("patch_id") or row.get("image_id") or "") for row in label_rows]
    evidence = fetch_neo4j_semantic_evidence(
        uri=neo4j_uri,
        username=neo4j_user,
        password=neo4j_password,
        patch_ids=patch_ids,
        classes=classes,
    )

    summaries: dict[str, Any] = {
        "neo4j_uri": neo4j_uri,
        "label_rows": len(label_rows),
        "patch_count": len(set(patch_ids)),
        "classes": classes,
        "fetched_evidence_count": len(evidence),
    }
    for mode in ("probe_score", "status"):
        metric_rows = _build_metric_rows(label_rows, evidence, classes=classes, mode=mode)
        mode_dir = output / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(mode_dir / "neo4j_semantic_evidence_predictions.csv", metric_rows)
        per_class = per_class_metrics(
            metric_rows,
            classes=classes,
            label_ratio_threshold=label_ratio_threshold,
            pred_score_threshold=pred_score_threshold,
        )
        per_sample = sample_metrics(
            metric_rows,
            classes=classes,
            label_ratio_threshold=label_ratio_threshold,
            pred_score_threshold=pred_score_threshold,
        )
        errors = summarize_error_types(per_sample)
        sweep = threshold_sweep(
            metric_rows,
            classes=classes,
            label_ratio_thresholds=[label_ratio_threshold],
            pred_score_thresholds=[pred_score_threshold],
        )
        _write_csv(mode_dir / "neo4j_semantic_per_class_metrics.csv", per_class)
        _write_csv(mode_dir / "neo4j_semantic_sample_metrics.csv", per_sample)
        _write_csv(mode_dir / "neo4j_semantic_error_type_summary.csv", errors)
        _write_csv(mode_dir / "neo4j_semantic_threshold_sweep.csv", sweep)
        summaries[mode] = _macro_summary(
            metric_rows,
            per_class,
            per_sample,
            label_ratio_threshold=label_ratio_threshold,
            pred_score_threshold=pred_score_threshold,
            mode=mode,
        )
    (output / "neo4j_semantic_consistency_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"output_dir": str(output), "summary": summaries}
