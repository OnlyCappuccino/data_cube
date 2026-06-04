from __future__ import annotations

import argparse

from app.evaluation.probe_train import DEFAULT_CLASSES, make_training_manifest, train_probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--output-dir", default="reports/probe_retrain")
    parser.add_argument("--checkpoint-dir", default="checkpoints/probe_retrain")
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--label-ratio-threshold", type=float, default=0.0)
    args = parser.parse_args()
    training_manifest = "reports/probe_training_manifest.csv"
    make_training_manifest(
        args.manifest_csv,
        training_manifest,
        classes=args.classes,
        threshold=args.label_ratio_threshold,
        seed=args.seed,
        sample_size=args.sample_size,
    )
    info = train_probe(
        training_manifest,
        args.output_dir,
        args.checkpoint_dir,
        classes=args.classes,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        sample_size=None,
    )
    print(info)


if __name__ == "__main__":
    main()
