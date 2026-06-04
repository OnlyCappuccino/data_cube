from __future__ import annotations

import argparse
import json

from app.evaluation.neo4j_semantic_consistency import evaluate_neo4j_semantic_consistency
from app.evaluation.probe_semantic_consistency import DEFAULT_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Docker-ingested Neo4j patch semantics against label-derived evidence.")
    parser.add_argument("--evidence-csv", required=True)
    parser.add_argument("--output-dir", default="reports/docker_neo4j_probe_semantic_consistency")
    parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="password")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--label-ratio-threshold", type=float, default=0.0)
    parser.add_argument("--pred-score-threshold", type=float, default=0.5)
    args = parser.parse_args()
    result = evaluate_neo4j_semantic_consistency(
        args.evidence_csv,
        args.output_dir,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        classes=args.classes,
        label_ratio_threshold=args.label_ratio_threshold,
        pred_score_threshold=args.pred_score_threshold,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
