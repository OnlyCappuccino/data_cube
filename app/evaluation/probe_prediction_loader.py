from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


PREDICTION_NAMES = {
    "openearthmap_probe_predictions.csv",
    "probe_predictions.csv",
    "predictions.csv",
    "probe_results.csv",
    "semantic_scores.csv",
}
SEARCH_DIRS = ["reports", "outputs", "results", "experiments", "runs", "data", "datasets"]
SCORE_ALIASES = {
    "building": ["pred_building_score", "building_score", "has_building_score"],
    "road": ["pred_road_score", "road_score", "has_road_score"],
    "water_body": ["pred_water_body_score", "water_body_score", "pred_water_score", "water_score", "has_water_score"],
}


def find_prediction_files(root: str | Path = ".") -> list[Path]:
    root_path = Path(root)
    found: list[Path] = []
    for dirname in SEARCH_DIRS:
        base = root_path / dirname
        if not base.exists():
            continue
        for path in base.rglob("*.csv"):
            name = path.name.lower()
            if name in PREDICTION_NAMES or "probe" in name or "prediction" in name or "semantic_score" in name:
                found.append(path)
    return sorted(set(found))


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def infer_field_mapping(fieldnames: list[str], classes: list[str]) -> dict[str, str]:
    fields = set(fieldnames)
    mapping: dict[str, str] = {}
    for key in ("image_id", "image_path"):
        if key in fields:
            mapping[key] = key
    for concept in classes:
        target = f"pred_{concept}_score"
        for candidate in SCORE_ALIASES.get(concept, []) + [target]:
            if candidate in fields:
                mapping[target] = candidate
                break
    return mapping


def normalize_predictions(
    rows: list[dict[str, str]],
    *,
    field_mapping: dict[str, str] | None = None,
    classes: list[str] | None = None,
) -> list[dict[str, str]]:
    classes = classes or ["building", "road", "water_body"]
    if not rows:
        return []
    mapping = infer_field_mapping(list(rows[0].keys()), classes)
    mapping.update(field_mapping or {})
    required_scores = [f"pred_{c}_score" for c in classes]
    if not ("image_id" in mapping or "image_path" in mapping):
        raise ValueError("Prediction CSV must contain image_id or image_path")
    missing = [col for col in required_scores if col not in mapping]
    if missing:
        raise ValueError(f"Prediction CSV is missing required score columns: {missing}")
    out: list[dict[str, str]] = []
    for row in rows:
        item: dict[str, str] = {}
        if "image_id" in mapping:
            item["image_id"] = str(row.get(mapping["image_id"], "")).strip()
        if "image_path" in mapping:
            item["image_path"] = str(row.get(mapping["image_path"], "")).strip()
        for col in required_scores:
            item[col] = str(row.get(mapping[col], "")).strip()
        out.append(item)
    return out


def merge_evidence_predictions(
    evidence_csv: str | Path,
    predictions_csv: str | Path,
    output_csv: str | Path,
    *,
    field_mapping: dict[str, str] | None = None,
    classes: list[str] | None = None,
) -> dict[str, Any]:
    evidence = _read_csv(evidence_csv)
    predictions = normalize_predictions(_read_csv(predictions_csv), field_mapping=field_mapping, classes=classes)
    by_id = {row.get("image_id", ""): row for row in predictions if row.get("image_id")}
    by_path = {Path(row.get("image_path", "")).as_posix().lower(): row for row in predictions if row.get("image_path")}
    merged: list[dict[str, str]] = []
    for row in evidence:
        pred = by_id.get(row.get("image_id", ""))
        if pred is None:
            pred = by_path.get(Path(row.get("image_path", "")).as_posix().lower())
        if pred is None:
            continue
        merged.append({**row, **pred})
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(evidence[0].keys()) if evidence else []
    for key in (predictions[0].keys() if predictions else []):
        if key not in fieldnames:
            fieldnames.append(key)
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)
    return {
        "evidence_rows": len(evidence),
        "prediction_rows": len(predictions),
        "merged_rows": len(merged),
        "output_csv": str(output_csv),
    }
