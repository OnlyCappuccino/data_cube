from __future__ import annotations

import argparse

from app.evaluation.openearthmap_evidence import build_openearthmap_evidence, parse_id_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openearthmap-root", default=None)
    parser.add_argument("--output-csv", default="reports/openearthmap_semantic_evidence.csv")
    parser.add_argument("--report-path", default="reports/label_inspection_report.md")
    parser.add_argument("--label-ratio-threshold", type=float, default=0.0)
    parser.add_argument("--class-id-map", default=None, help="Example: building=8;road=4;water_body=6")
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()
    info = build_openearthmap_evidence(
        args.openearthmap_root,
        args.output_csv,
        report_path=args.report_path,
        threshold=args.label_ratio_threshold,
        sample_size=args.sample_size,
        class_id_map=parse_id_map(args.class_id_map),
    )
    print(info)


if __name__ == "__main__":
    main()
