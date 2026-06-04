from __future__ import annotations

import argparse

from app.evaluation.probe_semantic_consistency import DEFAULT_CLASSES, evaluate_probe_semantic_consistency


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-csv", required=True)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-dir", default="reports/probe_semantic_consistency")
    parser.add_argument("--label-ratio-thresholds", nargs="+", type=float, default=[0.0])
    parser.add_argument("--pred-score-thresholds", nargs="+", type=float, default=[0.5])
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()
    print(
        evaluate_probe_semantic_consistency(
            args.evidence_csv,
            args.predictions_csv,
            args.output_dir,
            classes=args.classes,
            label_ratio_thresholds=args.label_ratio_thresholds,
            pred_score_thresholds=args.pred_score_thresholds,
            sample_size=args.sample_size,
        )
    )


if __name__ == "__main__":
    main()
