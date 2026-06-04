from __future__ import annotations

import argparse

from app.evaluation.semantic_retrieval_eval import DEFAULT_CLASSES, evaluate_semantic_retrieval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-csv", required=True)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-dir", default="reports/semantic_retrieval")
    parser.add_argument("--label-ratio-threshold", type=float, default=0.0)
    parser.add_argument("--pred-score-threshold", type=float, default=0.5)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()
    print(
        evaluate_semantic_retrieval(
            args.evidence_csv,
            args.predictions_csv,
            args.output_dir,
            classes=args.classes,
            label_ratio_threshold=args.label_ratio_threshold,
            pred_score_threshold=args.pred_score_threshold,
            sample_size=args.sample_size,
        )
    )


if __name__ == "__main__":
    main()
