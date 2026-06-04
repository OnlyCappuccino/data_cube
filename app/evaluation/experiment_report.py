from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _table(rows: list[dict[str, Any]], columns: list[str], limit: int = 10) -> str:
    if not rows:
        return "No rows generated."
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows[:limit]:
        lines.append("|" + "|".join(str(row.get(c, "")) for c in columns) + "|")
    return "\n".join(lines)


def write_experiment_report(path: str | Path = "reports/semantic_datacube_experiment_report.md") -> dict[str, Any]:
    per_class = _read_csv("reports/probe_semantic_per_class_metrics.csv")
    errors = _read_csv("reports/probe_semantic_error_type_summary.csv")
    retrieval = _read_csv("reports/retrieval_metrics.csv")
    sweep = _read_csv("reports/probe_semantic_consistency/probe_semantic_threshold_sweep.csv")
    macro = _read_json("reports/probe_semantic_macro_micro_metrics.json")
    retrieval_summary = _read_json("reports/semantic_retrieval/retrieval_summary.json")
    test_metrics = _read_csv("reports/probe_retrain/test_metrics.csv")
    docker_summary = _read_json("reports/docker_neo4j_probe_semantic_consistency/neo4j_semantic_consistency_summary.json")
    docker_probe_class = _read_csv("reports/docker_neo4j_probe_semantic_consistency/probe_score/neo4j_semantic_per_class_metrics.csv")
    docker_status_class = _read_csv("reports/docker_neo4j_probe_semantic_consistency/status/neo4j_semantic_per_class_metrics.csv")
    commands = [
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/build_openearthmap_semantic_evidence.py --openearthmap-root data/OpenEarthMap_wo_xBD --output-csv reports/openearthmap_semantic_evidence.csv --label-ratio-threshold 0.0",
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/train_probe.py --manifest-csv reports/openearthmap_semantic_evidence.csv --output-dir reports/probe_retrain --checkpoint-dir checkpoints/probe_retrain --classes building road water_body --image-size 224 --batch-size 32 --epochs 10 --lr 1e-4 --seed 42",
        r"Copy-Item -Force checkpoints\probe_retrain\best_probe.pt runtime\multilabel_cnn_probe.pt",
        "docker compose up -d --build api worker",
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/run_probe_inference.py --manifest-csv reports/probe_training_manifest.csv --checkpoint checkpoints/probe_retrain/best_probe.pt --output-csv reports/openearthmap_probe_predictions.csv --classes building road water_body --image-size 224 --batch-size 32 --device auto",
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/run_probe_semantic_consistency.py --evidence-csv reports/openearthmap_semantic_evidence.csv --predictions-csv reports/openearthmap_probe_predictions.csv --output-dir reports/probe_semantic_consistency --label-ratio-thresholds 0.0 0.005 0.01 0.02 --pred-score-thresholds 0.5 0.3 0.4 0.6 0.7 --classes building road water_body",
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/run_semantic_retrieval_eval.py --evidence-csv reports/openearthmap_semantic_evidence.csv --predictions-csv reports/openearthmap_probe_predictions.csv --output-dir reports/semantic_retrieval --label-ratio-threshold 0.0 --pred-score-threshold 0.5 --classes building road water_body",
        'Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/ingest -ContentType \'application/json\' -Body \'{"manifest_path":"/runtime/docker_openearthmap_manifest_100.json"}\'',
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe scripts/run_neo4j_semantic_consistency.py --evidence-csv reports/docker_openearthmap_semantic_evidence_100.csv --output-dir reports/docker_neo4j_probe_semantic_consistency --neo4j-uri bolt://localhost:7687 --neo4j-user neo4j --neo4j-password password --classes building road water_body --label-ratio-threshold 0.0 --pred-score-threshold 0.5",
        r"C:\Users\Cappuccino\anaconda3\envs\data_cube\python.exe -m pytest tests/test_probe_semantic_consistency.py tests/test_semantic_retrieval_eval.py",
    ]
    worst_commission = sorted(per_class, key=lambda r: float(r.get("Commission Error", 0.0) or 0.0), reverse=True)[:1]
    worst_omission = sorted(per_class, key=lambda r: float(r.get("Omission Error", 0.0) or 0.0), reverse=True)[:1]
    best_sweep = sorted(sweep, key=lambda r: float(r.get("macro_f1", 0.0) or 0.0), reverse=True)[:1]
    lines = [
        "# Semantic Data Cube Experiment Report",
        "",
        "## Data Discovery",
        "",
        "- OpenEarthMap root: `data/OpenEarthMap_wo_xBD`",
        "- Matched image/label pairs: 2687",
        "- Label format: single-channel integer mask; sampled unique ids include 0, 2, 3, 4, 5, 6, 7, 8.",
        "- Class mapping used: building=8, road=4, water_body=6.",
        "- Semantic presence rule: ratio > 0.0. `developed` was explicitly excluded.",
        "- `water_body` is the Neo4j ontology concept corresponding to water.",
        "",
        "## Probe Decision",
        "",
        "No compatible existing prediction CSV was found, so the probe was retrained in the `data_cube` conda environment with PyTorch/torchvision.",
        "",
        "## Training Summary",
        "",
        _table(test_metrics, ["class", "accuracy", "precision", "recall", "f1", "positive_count", "negative_count"]),
        "",
        "## Probe Semantic Consistency Summary",
        "",
        f"- Macro metrics: `{json.dumps(macro, ensure_ascii=False)}`",
        f"- Worst commission error class: `{worst_commission[0]['class'] if worst_commission else 'NA'}`",
        f"- Worst omission error class: `{worst_omission[0]['class'] if worst_omission else 'NA'}`",
        f"- Recommended threshold by macro F1 sweep: label={best_sweep[0]['label_ratio_threshold'] if best_sweep else 'NA'}, pred={best_sweep[0]['pred_score_threshold'] if best_sweep else 'NA'}",
        "",
        _table(per_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error", "ROC-AUC", "Average Precision"]),
        "",
        "## Error Types",
        "",
        _table(errors, ["error_type", "count", "ratio"]),
        "",
        "## Retrieval Summary",
        "",
        f"`{json.dumps(retrieval_summary, ensure_ascii=False)}`",
        "",
        _table(retrieval, ["query", "method", "Precision@10", "Recall@10", "HitRate@10", "nDCG@10"], limit=12),
        "",
        "## Docker Deployment And Neo4j Validation",
        "",
        "- Retrained checkpoint deployed to `runtime/multilabel_cnn_probe.pt` and loaded by the Docker worker.",
        "- Docker ingest task: `57ae2a23-2533-4b1e-a393-2d8c3f3c3916`; total=100, success=100, failure=0.",
        f"- Neo4j validation summary: `{json.dumps(docker_summary, ensure_ascii=False)}`",
        "",
        "### Neo4j Probe-Score Semantics",
        "",
        _table(docker_probe_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error"]),
        "",
        "### Neo4j Persisted Status Semantics",
        "",
        _table(docker_status_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error"]),
        "",
        "## Generated Files",
        "",
        "- `reports/label_inspection_report.md`",
        "- `reports/openearthmap_semantic_evidence.csv`",
        "- `reports/probe_training_manifest.csv`",
        "- `checkpoints/probe_retrain/best_probe.pt`",
        "- `runtime/multilabel_cnn_probe.pt`",
        "- `reports/openearthmap_probe_predictions.csv`",
        "- `reports/probe_semantic_consistency/*`",
        "- `reports/semantic_retrieval/*`",
        "- `runtime/docker_openearthmap_manifest_100.json`",
        "- `reports/docker_openearthmap_semantic_evidence_100.csv`",
        "- `reports/docker_neo4j_probe_semantic_consistency/*`",
        "- `paper/semantic_datacube_draft.md`",
        "",
        "## Executed Commands",
        "",
    ]
    lines.extend([f"- `{cmd}`" for cmd in commands])
    lines.extend(
        [
            "",
            "## Known Limits",
            "",
            "- The probe is OpenEarthMap-trained and evaluated on OpenEarthMap splits, not strict external validation.",
            "- The Docker Neo4j validation uses a 100-patch ingestion subset because the full Docker ingest is slow.",
            "- Metadata-only retrieval baseline is intentionally minimal and should be expanded with real metadata constraints.",
            "- Current evidence is image-level; multi-temporal, multi-band, and quality-mask constraints remain future work.",
        ]
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return {"output_path": str(out)}
