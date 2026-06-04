from __future__ import annotations

import argparse

from app.evaluation.probe_inference import run_probe_inference
from app.evaluation.probe_train import DEFAULT_CLASSES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-csv", default="reports/openearthmap_probe_predictions.csv")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sample-size", type=int, default=None)
    args = parser.parse_args()
    del args.device
    print(
        run_probe_inference(
            args.manifest_csv,
            args.checkpoint,
            args.output_csv,
            classes=args.classes,
            image_size=args.image_size,
            batch_size=args.batch_size,
            sample_size=args.sample_size,
        )
    )


if __name__ == "__main__":
    main()
