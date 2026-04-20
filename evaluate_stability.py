from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from app.config import get_settings
from app.services.model_gateway_client import HttpModelGatewayClient, LocalModelGatewayClient
from app.services.ontology import load_ontology
from app.services.semantic_evidence_builder import SemanticEvidenceBuilder


def _pairwise_jaccard(sets: list[set[str]]) -> float:
    if len(sets) <= 1:
        return 1.0
    scores: list[float] = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            a = sets[i]
            b = sets[j]
            union = a.union(b)
            if not union:
                scores.append(1.0)
            else:
                scores.append(len(a.intersection(b)) / len(union))
    return float(sum(scores) / len(scores)) if scores else 1.0


def _topk_stability(topk_runs: list[list[str]]) -> float | None:
    if not topk_runs:
        return None
    sets = [set(items) for items in topk_runs]
    return _pairwise_jaccard(sets)


def _run_query(api_url: str, query_text: str, top_k: int) -> list[str]:
    with httpx.Client(base_url=api_url.rstrip("/"), timeout=60.0) as client:
        create = client.post("/v1/query", json={"query_text": query_text, "top_k": top_k})
        create.raise_for_status()
        task_id = create.json()["task_id"]

        for _ in range(120):
            status = client.get(f"/v1/query/{task_id}")
            status.raise_for_status()
            payload = status.json()
            if payload["status"] == "completed":
                results = payload.get("result", {}).get("results") or []
                return [str(item["patch_id"]) for item in results if isinstance(item, dict) and item.get("patch_id")]
            if payload["status"] == "failed":
                raise RuntimeError(f"query failed: {payload.get('error')}")
            time.sleep(0.5)
    raise RuntimeError("query polling timed out")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate semantic evidence stability.")
    parser.add_argument("--image-uri", required=True)
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output-dir", default="./runtime/stability")
    parser.add_argument("--query-text", default="")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--api-url", default="http://localhost:8000")
    args = parser.parse_args()

    metadata = json.loads(args.metadata_json)
    if not isinstance(metadata, dict):
        raise ValueError("--metadata-json must decode to an object")

    settings = get_settings()
    if settings.model_gateway_mode.lower() == "local":
        model_gateway = LocalModelGatewayClient()
    else:
        model_gateway = HttpModelGatewayClient(settings.model_gateway_url)
    ontology = load_ontology(settings.ontology_path)
    builder = SemanticEvidenceBuilder(
        ontology=ontology,
        model_gateway=model_gateway,
        candidate_top_m=settings.evidence_candidate_top_m,
        present_threshold=settings.evidence_present_threshold,
        absent_threshold=settings.evidence_absent_threshold,
        relation_accept_threshold=settings.relation_accept_threshold,
    )

    concept_sets: list[set[str]] = []
    relation_signatures: list[set[str]] = []
    uncertain_ratios: list[float] = []
    topk_runs: list[list[str]] = []
    run_rows: list[dict[str, Any]] = []

    for idx in range(max(1, args.runs)):
        result = builder.build(args.image_uri, metadata)
        present = {ev.concept for ev in result.semantic_evidence if ev.status == "present"}
        concept_sets.append(present)
        rel_set = {
            f"{rel.source_concept}-{rel.relation}-{rel.target_concept}:{rel.status}"
            for rel in result.relation_evidence
        }
        relation_signatures.append(rel_set)
        total = len(result.semantic_evidence) or 1
        uncertain_count = len([ev for ev in result.semantic_evidence if ev.status == "uncertain"])
        uncertain_ratio = uncertain_count / total
        uncertain_ratios.append(uncertain_ratio)

        topk_patch_ids: list[str] = []
        if args.query_text.strip():
            topk_patch_ids = _run_query(args.api_url, args.query_text.strip(), args.top_k)
            topk_runs.append(topk_patch_ids)

        run_rows.append(
            {
                "run_id": idx + 1,
                "present_concepts": sorted(present),
                "relation_signatures": sorted(rel_set),
                "uncertain_ratio": uncertain_ratio,
                "topk_patch_ids": topk_patch_ids,
            }
        )

    relation_stability = _pairwise_jaccard(relation_signatures)
    report = {
        "runs": len(run_rows),
        "image_uri": args.image_uri,
        "concept_consistency": _pairwise_jaccard(concept_sets),
        "relation_output_stability": relation_stability,
        "uncertain_ratio_mean": float(statistics.mean(uncertain_ratios)) if uncertain_ratios else 0.0,
        "topk_stability": _topk_stability(topk_runs),
        "rows": run_rows,
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "stability_report.json"
    csv_path = output_dir / "stability_report.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["run_id", "present_concepts", "relation_signatures", "uncertain_ratio", "topk_patch_ids"],
        )
        writer.writeheader()
        for row in run_rows:
            writer.writerow(
                {
                    "run_id": row["run_id"],
                    "present_concepts": ";".join(row["present_concepts"]),
                    "relation_signatures": ";".join(row["relation_signatures"]),
                    "uncertain_ratio": f"{row['uncertain_ratio']:.6f}",
                    "topk_patch_ids": ";".join(row["topk_patch_ids"]),
                }
            )

    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
