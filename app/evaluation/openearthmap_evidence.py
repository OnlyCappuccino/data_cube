from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
DEFAULT_CLASS_ID_MAP = {
    "road": [4],
    "water_body": [6],
    "building": [8],
}
EVIDENCE_FIELDS = [
    "dataset",
    "region",
    "city",
    "image_id",
    "image_path",
    "label_path",
    "width",
    "height",
    "building_ratio",
    "road_ratio",
    "water_body_ratio",
    "has_building",
    "has_road",
    "has_water_body",
]


@dataclass(frozen=True)
class ImageLabelPair:
    dataset: str
    region: str
    image_id: str
    image_path: Path
    label_path: Path
    split: str | None = None


def find_openearthmap_root(start: str | Path = ".") -> Path | None:
    start_path = Path(start)
    candidates = [
        start_path / "OpenEarthMap",
        start_path / "OpenEarthMap_wo_xBD",
        start_path / "datasets" / "OpenEarthMap",
        start_path / "data" / "OpenEarthMap",
        start_path / "data" / "OpenEarthMap_wo_xBD",
    ]
    for candidate in candidates:
        if (candidate / "train.txt").exists() or _looks_like_openearthmap(candidate):
            return candidate
    for candidate in start_path.rglob("OpenEarthMap*"):
        if candidate.is_dir() and ((candidate / "train.txt").exists() or _looks_like_openearthmap(candidate)):
            return candidate
    return None


def _looks_like_openearthmap(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    for child in path.iterdir():
        if child.is_dir() and (child / "images").is_dir() and (child / "labels").is_dir():
            return True
    return False


def _read_split_files(root: Path) -> dict[str, str]:
    split_by_name: dict[str, str] = {}
    for split in ("train", "val", "test"):
        split_path = root / f"{split}.txt"
        if not split_path.exists():
            continue
        for line in split_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            name = line.strip().replace("\\", "/").split("/")[-1]
            if name:
                split_by_name[name] = split
                split_by_name[Path(name).stem] = split
    return split_by_name


def scan_openearthmap(root: str | Path) -> list[ImageLabelPair]:
    root_path = Path(root)
    split_by_name = _read_split_files(root_path)
    pairs: list[ImageLabelPair] = []
    for region_dir in sorted(p for p in root_path.iterdir() if p.is_dir()):
        images_dir = region_dir / "images"
        labels_dir = region_dir / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            continue
        labels_by_stem = {
            p.stem: p
            for p in labels_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }
        for image_path in sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            label_path = labels_by_stem.get(image_path.stem)
            if label_path is None:
                continue
            split = split_by_name.get(image_path.name) or split_by_name.get(image_path.stem)
            pairs.append(
                ImageLabelPair(
                    dataset=root_path.name,
                    region=region_dir.name,
                    image_id=image_path.stem,
                    image_path=image_path,
                    label_path=label_path,
                    split=split,
                )
            )
    return pairs


def inspect_label(label_path: str | Path, max_unique: int = 32) -> dict[str, Any]:
    with Image.open(label_path) as img:
        arr = np.asarray(img)
        mode = img.mode
    if arr.ndim == 2:
        unique = np.unique(arr.reshape(-1))
        label_format = "single_channel_id_mask" if mode in {"1", "L", "I", "P"} else "single_channel_mask"
        values = unique[:max_unique].tolist()
    elif arr.ndim == 3:
        flat = arr.reshape(-1, arr.shape[-1])
        unique = np.unique(flat, axis=0)
        label_format = "rgb_color_mask"
        values = [tuple(int(x) for x in row) for row in unique[:max_unique]]
    else:
        unique = np.array([])
        label_format = "unknown"
        values = []
    return {
        "path": str(label_path),
        "pil_mode": mode,
        "shape": tuple(int(x) for x in arr.shape),
        "dtype": str(arr.dtype),
        "label_format": label_format,
        "unique_count": int(len(unique)),
        "unique_preview": values,
    }


def parse_id_map(text: str | None) -> dict[str, list[int]]:
    if not text:
        return DEFAULT_CLASS_ID_MAP
    out: dict[str, list[int]] = {}
    for chunk in text.split(";"):
        if not chunk.strip():
            continue
        name, _, values = chunk.partition("=")
        if not name or not values:
            continue
        out[name.strip()] = [int(v.strip()) for v in values.split(",") if v.strip()]
    return out or DEFAULT_CLASS_ID_MAP


def label_to_ratios(label_path: str | Path, class_id_map: dict[str, list[int]] | None = None) -> tuple[dict[str, float], int, int]:
    class_id_map = class_id_map or DEFAULT_CLASS_ID_MAP
    with Image.open(label_path) as img:
        arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError(f"Only single-channel OpenEarthMap masks are supported for ratio extraction: {label_path}")
    total = int(arr.shape[0] * arr.shape[1])
    ratios: dict[str, float] = {}
    for concept, ids in class_id_map.items():
        ratios[concept] = float(np.isin(arr, np.asarray(ids, dtype=arr.dtype)).sum() / max(1, total))
    return ratios, int(arr.shape[1]), int(arr.shape[0])


def build_semantic_evidence_rows(
    pairs: Iterable[ImageLabelPair],
    *,
    threshold: float = 0.0,
    class_id_map: dict[str, list[int]] | None = None,
    sample_size: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs):
        if sample_size is not None and idx >= sample_size:
            break
        ratios, width, height = label_to_ratios(pair.label_path, class_id_map=class_id_map)
        row: dict[str, Any] = {
            "dataset": pair.dataset,
            "region": pair.region,
            "city": pair.region,
            "image_id": pair.image_id,
            "image_path": str(pair.image_path),
            "label_path": str(pair.label_path),
            "width": width,
            "height": height,
        }
        for concept in class_id_map:
            ratio = float(ratios.get(concept, 0.0))
            row[f"{concept}_ratio"] = f"{ratio:.8f}"
            row[f"has_{concept}"] = "1" if ratio > threshold else "0"
        rows.append(row)
    return rows


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_label_inspection_report(
    path: str | Path,
    *,
    root: Path,
    pair_count: int,
    inspections: list[dict[str, Any]],
    threshold: float,
    class_id_map: dict[str, list[int]],
) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# OpenEarthMap Label Inspection Report",
        "",
        f"- dataset_root: `{root}`",
        f"- matched_image_label_pairs: {pair_count}",
        f"- label_ratio_threshold: {threshold}",
        f"- mask_class_mapping: {class_id_map}",
        "",
        "## Mapping Note",
        "",
        "OpenEarthMap labels in this local copy are single-channel integer masks. This run uses road=4, water_body=6, and building=8; developed is intentionally excluded. If this local dataset uses a different palette, confirm the mapping before treating metrics as final.",
        "",
        "## Sample Label Files",
        "",
    ]
    for item in inspections:
        lines.extend(
            [
                f"### `{item['path']}`",
                f"- PIL mode: {item['pil_mode']}",
                f"- numpy shape: {item['shape']}",
                f"- dtype: {item['dtype']}",
                f"- inferred format: {item['label_format']}",
                f"- unique count: {item['unique_count']}",
                f"- unique preview: {item['unique_preview']}",
                "",
            ]
        )
    out.write_text("\n".join(lines), encoding="utf-8")


def build_openearthmap_evidence(
    root: str | Path | None,
    output_csv: str | Path,
    *,
    report_path: str | Path = "reports/label_inspection_report.md",
    threshold: float = 0.0,
    sample_size: int | None = None,
    class_id_map: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    resolved_root = Path(root) if root else find_openearthmap_root(".")
    if resolved_root is None:
        raise FileNotFoundError("OpenEarthMap root was not found under the current project")
    pairs = scan_openearthmap(resolved_root)
    if not pairs:
        raise FileNotFoundError(f"No image/label pairs found under {resolved_root}")
    class_id_map = class_id_map or DEFAULT_CLASS_ID_MAP
    rows = build_semantic_evidence_rows(pairs, threshold=threshold, class_id_map=class_id_map, sample_size=sample_size)
    write_csv(output_csv, rows, EVIDENCE_FIELDS)
    inspections = [inspect_label(pair.label_path) for pair in pairs[: min(5, len(pairs))]]
    write_label_inspection_report(
        report_path,
        root=resolved_root,
        pair_count=len(pairs),
        inspections=inspections,
        threshold=threshold,
        class_id_map=class_id_map,
    )
    return {
        "root": str(resolved_root),
        "pair_count": len(pairs),
        "row_count": len(rows),
        "output_csv": str(output_csv),
        "report_path": str(report_path),
    }
