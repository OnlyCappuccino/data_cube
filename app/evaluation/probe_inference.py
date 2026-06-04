from __future__ import annotations

import csv
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.evaluation.probe_train import DEFAULT_CLASSES, _build_resnet18, extract_image_features
from app.services.multilabel_cnn_probe import build_eval_transform, build_multilabel_model


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _predict_scores(model: Any, x: np.ndarray, classes: list[str]) -> np.ndarray:
    probs = model.predict_proba(x)
    if isinstance(probs, list):
        return np.asarray([p[:, 1] if p.shape[1] > 1 else np.zeros(len(x)) for p in probs]).T
    arr = np.asarray(probs)
    if arr.ndim == 3:
        return arr[:, :, 1].T
    if arr.shape[1] == len(classes):
        return arr
    return np.zeros((len(x), len(classes)), dtype=np.float32)


def run_probe_inference(
    manifest_csv: str | Path,
    checkpoint: str | Path,
    output_csv: str | Path,
    *,
    classes: list[str] | None = None,
    image_size: int | None = None,
    batch_size: int = 32,
    sample_size: int | None = None,
) -> dict[str, Any]:
    del batch_size
    payload: dict[str, Any]
    checkpoint_type = "sklearn"
    try:
        import torch
        from torchvision import transforms

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and payload.get("model_type") == "torch_resnet18_multilabel":
            checkpoint_type = "torch_resnet18"
            classes = classes or payload.get("classes") or DEFAULT_CLASSES
            image_size = image_size or int(payload.get("image_size", 224))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = _build_resnet18(len(classes))
            model.load_state_dict(payload["state_dict"])
            model.to(device)
            model.eval()
            transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        elif isinstance(payload, dict) and payload.get("state_dict") is not None and payload.get("concepts"):
            checkpoint_type = "torch_multilabel_current"
            checkpoint_concepts = [str(c) for c in payload.get("concepts") or []]
            classes = classes or [c for c in checkpoint_concepts if c in DEFAULT_CLASSES]
            image_size = image_size or int(payload.get("image_size", 300))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = build_multilabel_model(
                arch=str(payload.get("arch") or "efficientnet_b3"),
                num_labels=len(checkpoint_concepts),
                pretrained=False,
            )
            model.load_state_dict(payload["state_dict"])
            model.to(device)
            model.eval()
            transform = build_eval_transform(transforms, image_size)
            checkpoint_class_indices = {
                concept: checkpoint_concepts.index(concept)
                for concept in classes
                if concept in checkpoint_concepts
            }
            if not checkpoint_class_indices:
                raise ValueError(f"Requested classes are not in checkpoint concepts: {classes}")
        else:
            raise ValueError("not a torch probe checkpoint")
    except Exception:
        with Path(checkpoint).open("rb") as fp:
            payload = pickle.load(fp)
        classes = classes or payload.get("classes") or DEFAULT_CLASSES
        image_size = image_size or int(payload.get("image_size", 224))
        model = payload["model"]
        device = "cpu"
        transform = None
    rows = _read_csv(manifest_csv)
    if sample_size is not None:
        rows = rows[:sample_size]
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        image_path = row.get("image_path", "")
        if not Path(image_path).exists():
            continue
        if checkpoint_type in {"torch_resnet18", "torch_multilabel_current"}:
            import torch

            assert transform is not None
            with Image.open(image_path) as img:
                x = transform(img.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                raw_scores = torch.sigmoid(model(x)).detach().cpu().numpy()[0]
                if checkpoint_type == "torch_multilabel_current":
                    scores = np.asarray([raw_scores[checkpoint_class_indices[c]] for c in classes], dtype=np.float32)
                else:
                    scores = raw_scores
        else:
            x = extract_image_features(image_path, image_size).reshape(1, -1)
            scores = _predict_scores(model, x, classes)[0]
        item: dict[str, Any] = {"image_id": row.get("image_id", ""), "image_path": image_path}
        for concept, score in zip(classes, scores):
            item[f"pred_{concept}_score"] = f"{float(score):.8f}"
        out_rows.append(item)
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image_id", "image_path"] + [f"pred_{c}_score" for c in classes]
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    return {"rows": len(out_rows), "output_csv": str(out), "checkpoint_type": checkpoint_type}
