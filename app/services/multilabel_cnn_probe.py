from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from collections.abc import Callable

import numpy as np
from PIL import Image

from app.services.concept_probe import DEFAULT_CONCEPT_LABEL_COLUMNS, ProbePrediction, _parse_label_value
from app.services.semantic_graph import normalize_token


@dataclass
class MultiLabelExample:
    patch_id: str
    image_uri: str
    labels: dict[str, int]
    group: str | None = None


@dataclass
class MultiLabelCnnTrainConfig:
    arch: str = "efficientnet_b3"
    image_size: int = 300
    pretrained: bool = True
    epochs: int = 12
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    seed: int = 42
    num_workers: int = 2
    threshold_present: float = 0.65
    threshold_absent: float = 0.35
    freeze_backbone_epochs: int = 2
    max_train_samples: int | None = None


@dataclass
class MultiLabelCnnProbeBank:
    model_path: str
    arch: str
    concepts: list[str]
    enabled_concepts: set[str] | None = None
    image_size: int = 300
    threshold_present: float = 0.65
    threshold_absent: float = 0.35
    version: str = "multilabel-cnn-probe.v1"
    device: str = "cpu"
    _model: Any = field(default=None, repr=False)
    _transform: Any = field(default=None, repr=False)

    def available_concepts(self) -> set[str]:
        if self.enabled_concepts is not None:
            return set(self.enabled_concepts)
        return set(self.concepts)

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        torch, _nn, _optim, tv_models, tv_transforms = _require_torchvision()
        checkpoint = torch.load(self.model_path, map_location=self.device)
        self.arch = str(checkpoint.get("arch") or self.arch)
        self.concepts = [normalize_token(x) for x in checkpoint.get("concepts") or checkpoint.get("classes") or self.concepts]
        if self.enabled_concepts is not None:
            checkpoint_concepts = set(self.concepts)
            self.enabled_concepts = {
                concept for concept in self.enabled_concepts if concept in checkpoint_concepts
            }
        self.image_size = int(checkpoint.get("image_size", self.image_size))
        self.threshold_present = float(checkpoint.get("threshold_present", self.threshold_present))
        self.threshold_absent = float(checkpoint.get("threshold_absent", self.threshold_absent))
        self.version = str(checkpoint.get("version") or self.version)
        model = build_multilabel_model(
            arch=self.arch,
            num_labels=len(self.concepts),
            pretrained=False,
            torch_modules=(torch, tv_models),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        self._model = model
        self._transform = build_eval_transform(tv_transforms, self.image_size)

    def predict_many(self, image_uri: str, concepts: list[str] | None = None) -> dict[str, ProbePrediction]:
        self._ensure_loaded()
        torch, _nn, _optim, _tv_models, _tv_transforms = _require_torchvision()
        assert self._model is not None and self._transform is not None
        image = _load_rgb_image(image_uri)
        tensor = self._transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.sigmoid(logits).detach().cpu().numpy()[0]
        available = self.available_concepts()
        wanted = set(normalize_token(x) for x in concepts) if concepts is not None else available
        out: dict[str, ProbePrediction] = {}
        for concept, prob in zip(self.concepts, probs):
            if concept not in available:
                continue
            if wanted is not None and concept not in wanted:
                continue
            out[concept] = ProbePrediction(
                concept=concept,
                probability=float(max(0.0, min(1.0, float(prob)))),
                source="multilabel_cnn_probe",
                model_version=self.version,
            )
        return out

    def predict(self, concept: str, image_uri: str) -> ProbePrediction | None:
        preds = self.predict_many(image_uri, [concept])
        return preds.get(normalize_token(concept))


def _resolve_device(device: str | None = None) -> str:
    if not device or str(device).lower() == "auto":
        torch, _nn, _optim, _tv_models, _tv_transforms = _require_torchvision()
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def load_multilabel_cnn_probe(
    path: str | None,
    *,
    device: str = "cpu",
    enabled_concepts: Iterable[str] | None = None,
) -> MultiLabelCnnProbeBank | None:
    if not path:
        return None
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    # Read light metadata without initializing model when possible.
    torch, _nn, _optim, _tv_models, _tv_transforms = _require_torchvision()
    checkpoint = torch.load(path_obj, map_location="cpu")
    resolved_device = _resolve_device(device)
    checkpoint_concepts = [normalize_token(x) for x in checkpoint.get("concepts") or checkpoint.get("classes") or []]
    enabled = None
    if enabled_concepts is not None:
        checkpoint_concept_set = set(checkpoint_concepts)
        enabled = {
            normalize_token(concept)
            for concept in enabled_concepts
            if normalize_token(concept) in checkpoint_concept_set
        }
    return MultiLabelCnnProbeBank(
        model_path=str(path_obj),
        arch=str(checkpoint.get("arch") or "efficientnet_b3"),
        concepts=checkpoint_concepts,
        enabled_concepts=enabled,
        image_size=int(checkpoint.get("image_size", 300)),
        threshold_present=float(checkpoint.get("threshold_present", 0.65)),
        threshold_absent=float(checkpoint.get("threshold_absent", 0.35)),
        version=str(checkpoint.get("version") or "multilabel-cnn-probe.v1"),
        device=resolved_device,
    )


def _require_torchvision():
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torchvision import models as tv_models
        from torchvision import transforms as tv_transforms
    except Exception as exc:  # pragma: no cover - runtime dependency guard.
        raise RuntimeError(
            "PyTorch/torchvision are required for the multilabel CNN probe. "
            "Install torch and torchvision, or disable MULTILABEL_CNN_ENABLED."
        ) from exc
    return torch, nn, optim, tv_models, tv_transforms


def _load_rgb_image(path: str | Path) -> Image.Image:
    p = Path(str(path))
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    with Image.open(p) as img:
        return img.convert("RGB")


def build_train_transform(tv_transforms: Any, image_size: int):
    return tv_transforms.Compose(
        [
            tv_transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
            tv_transforms.RandomHorizontalFlip(),
            tv_transforms.RandomVerticalFlip(),
            tv_transforms.RandomApply([tv_transforms.ColorJitter(0.15, 0.15, 0.12, 0.03)], p=0.4),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_eval_transform(tv_transforms: Any, image_size: int):
    return tv_transforms.Compose(
        [
            tv_transforms.Resize(image_size + 32),
            tv_transforms.CenterCrop(image_size),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_multilabel_model(arch: str, num_labels: int, pretrained: bool = True, torch_modules: tuple[Any, Any] | None = None):
    if torch_modules is None:
        torch, _nn, _optim, tv_models, _tv_transforms = _require_torchvision()
    else:
        torch, tv_models = torch_modules
    arch_norm = arch.strip().lower().replace("-", "_")
    if arch_norm == "efficientnet_b3":
        weights = None
        if pretrained:
            try:
                weights = tv_models.EfficientNet_B3_Weights.IMAGENET1K_V1
            except Exception:
                weights = "DEFAULT"
        model = tv_models.efficientnet_b3(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, num_labels)
        return model
    if arch_norm == "efficientnet_b0":
        weights = None
        if pretrained:
            try:
                weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1
            except Exception:
                weights = "DEFAULT"
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, num_labels)
        return model
    if arch_norm == "convnext_tiny":
        weights = None
        if pretrained:
            try:
                weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            except Exception:
                weights = "DEFAULT"
        model = tv_models.convnext_tiny(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, num_labels)
        return model
    if arch_norm == "resnet50":
        weights = None
        if pretrained:
            try:
                weights = tv_models.ResNet50_Weights.IMAGENET1K_V2
            except Exception:
                weights = "DEFAULT"
        model = tv_models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_labels)
        return model
    if arch_norm == "resnet18":
        weights = None
        if pretrained:
            try:
                weights = tv_models.ResNet18_Weights.IMAGENET1K_V1
            except Exception:
                weights = "DEFAULT"
        model = tv_models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_labels)
        return model
    raise ValueError(f"Unsupported CNN arch: {arch}. Use efficientnet_b3, efficientnet_b0, convnext_tiny, resnet50, or resnet18.")


class PatchMultiLabelDataset:
    def __init__(self, examples: list[MultiLabelExample], concepts: list[str], transform: Any):
        self.examples = examples
        self.concepts = concepts
        self.transform = transform

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        torch, _nn, _optim, _tv_models, _tv_transforms = _require_torchvision()
        ex = self.examples[idx]
        image = _load_rgb_image(ex.image_uri)
        x = self.transform(image)
        y = []
        mask = []
        for concept in self.concepts:
            label = ex.labels.get(concept)
            if label is None:
                y.append(0.0)
                mask.append(0.0)
            else:
                y.append(float(label))
                mask.append(1.0)
        return x, torch.tensor(y, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32), ex.patch_id


def _hash_to_float(text: str) -> float:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def read_multilabel_examples(
    labels_csv: str | Path,
    *,
    concept_label_columns: dict[str, str] | None = None,
    image_lookup: dict[str, str] | None = None,
    image_column: str | None = None,
    group_column: str | None = None,
) -> list[MultiLabelExample]:
    concept_label_columns = {normalize_token(k): v for k, v in (concept_label_columns or DEFAULT_CONCEPT_LABEL_COLUMNS).items()}
    path = Path(labels_csv)
    examples: list[MultiLabelExample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None or "patch_id" not in reader.fieldnames:
            raise ValueError("labels CSV must contain patch_id")
        fields = set(reader.fieldnames)
        image_col = image_column if image_column and image_column in fields else None
        if image_col is None:
            for candidate in ("image_uri", "image_path", "path", "file", "filename"):
                if candidate in fields:
                    image_col = candidate
                    break
        group_col = group_column if group_column and group_column in fields else None
        if group_col is None:
            for candidate in ("source_image", "tile_id", "aoi", "region", "scene_id"):
                if candidate in fields:
                    group_col = candidate
                    break
        for row in reader:
            patch_id = str(row.get("patch_id") or "").strip()
            if not patch_id:
                continue
            labels: dict[str, int] = {}
            for concept, column in concept_label_columns.items():
                if column not in row:
                    continue
                parsed = _parse_label_value(row.get(column))
                if parsed is not None:
                    labels[concept] = int(parsed)
            if not labels:
                continue
            image_uri = str(row.get(image_col) or "").strip() if image_col else ""
            if not image_uri and image_lookup is not None:
                image_uri = str(image_lookup.get(patch_id) or "")
            if not image_uri:
                continue
            group = str(row.get(group_col) or "").strip() if group_col else None
            examples.append(MultiLabelExample(patch_id=patch_id, image_uri=image_uri, labels=labels, group=group or None))
    return examples


def split_examples(examples: list[MultiLabelExample], val_ratio: float = 0.2, seed: int = 42) -> tuple[list[MultiLabelExample], list[MultiLabelExample]]:
    if not examples:
        return [], []
    # Group-aware deterministic split. If groups are absent, each patch is its own group.
    val_ratio = max(0.05, min(0.5, float(val_ratio)))
    grouped: dict[str, list[MultiLabelExample]] = {}
    for ex in examples:
        group = ex.group or ex.patch_id
        grouped.setdefault(group, []).append(ex)
    train: list[MultiLabelExample] = []
    val: list[MultiLabelExample] = []
    salt = str(seed)
    for group, rows in grouped.items():
        if _hash_to_float(group + salt) < val_ratio:
            val.extend(rows)
        else:
            train.extend(rows)
    if not train or not val:
        # Fallback deterministic sample split.
        ordered = sorted(examples, key=lambda ex: hashlib.md5((ex.patch_id + salt).encode()).hexdigest())
        cut = max(1, min(len(ordered) - 1, int(len(ordered) * (1 - val_ratio))))
        train, val = ordered[:cut], ordered[cut:]
    return train, val


def _compute_pos_weight(examples: list[MultiLabelExample], concepts: list[str]) -> list[float]:
    weights: list[float] = []
    for concept in concepts:
        pos = sum(1 for ex in examples if ex.labels.get(concept) == 1)
        neg = sum(1 for ex in examples if ex.labels.get(concept) == 0)
        if pos <= 0:
            weights.append(1.0)
        else:
            weights.append(max(1.0, float(neg) / float(pos)))
    return weights


def _binary_auc(y_true: list[int], y_score: list[float]) -> float | None:
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return None
    total = 0.0
    for val in pos:
        total += sum(1.0 for n in neg if val > n) + 0.5 * sum(1.0 for n in neg if val == n)
    return total / (len(pos) * len(neg))


def _evaluate_predictions(concepts: list[str], labels: np.ndarray, masks: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    per_concept: dict[str, Any] = {}
    valid_total = 0
    correct_total = 0
    for idx, concept in enumerate(concepts):
        valid = masks[:, idx] > 0.5
        if not np.any(valid):
            continue
        y = labels[valid, idx].astype(int)
        p = probs[valid, idx]
        pred = (p >= 0.5).astype(int)
        acc = float(np.mean(pred == y))
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall / max(1e-12, precision + recall)) if (precision + recall) > 0 else 0.0
        auc = _binary_auc(y.tolist(), p.tolist())
        per_concept[concept] = {
            "count": int(len(y)),
            "positive_count": int(np.sum(y == 1)),
            "negative_count": int(np.sum(y == 0)),
            "accuracy": acc,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "auc": auc,
        }
        valid_total += int(len(y))
        correct_total += int(np.sum(pred == y))
    return {
        "micro_accuracy": float(correct_total / max(1, valid_total)),
        "per_concept": per_concept,
    }


def train_multilabel_cnn_probe(
    examples: list[MultiLabelExample],
    concepts: list[str],
    output_model: str | Path,
    *,
    config: MultiLabelCnnTrainConfig | None = None,
    device: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    config = config or MultiLabelCnnTrainConfig()
    concepts = [normalize_token(c) for c in concepts]
    examples = [ex for ex in examples if any(c in ex.labels for c in concepts)]
    if config.max_train_samples is not None and config.max_train_samples > 0:
        examples = examples[: int(config.max_train_samples)]
    if len(examples) < 4:
        raise ValueError("Not enough labeled examples for CNN probe training")
    torch, nn, optim, tv_models, tv_transforms = _require_torchvision()
    device = _resolve_device(device)
    train_rows, val_rows = split_examples(examples, val_ratio=config.val_ratio, seed=config.seed)
    if not train_rows or not val_rows:
        raise ValueError("Train/validation split failed")
    train_ds = PatchMultiLabelDataset(train_rows, concepts, build_train_transform(tv_transforms, config.image_size))
    val_ds = PatchMultiLabelDataset(val_rows, concepts, build_eval_transform(tv_transforms, config.image_size))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    model = build_multilabel_model(config.arch, len(concepts), pretrained=config.pretrained, torch_modules=(torch, tv_models))
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    pos_weight = torch.tensor(_compute_pos_weight(train_rows, concepts), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    history: list[dict[str, Any]] = []

    if progress_callback is not None:
        progress_callback(
            {
                "event": "start",
                "arch": config.arch,
                "device": device,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "train_count": len(train_rows),
                "val_count": len(val_rows),
                "num_workers": config.num_workers,
                "concepts": concepts,
            }
        )

    def _set_backbone_grad(enabled: bool) -> None:
        # Keeps classifier parameters trainable while optionally freezing the feature trunk early.
        for name, param in model.named_parameters():
            is_head = any(token in name for token in ("classifier", "fc", "head"))
            param.requires_grad = enabled or is_head

    for epoch in range(1, config.epochs + 1):
        _set_backbone_grad(epoch > config.freeze_backbone_epochs)
        model.train()
        train_loss = 0.0
        train_batches = 0
        for x, y, mask, _pid in train_loader:
            x = x.to(device)
            y = y.to(device)
            mask = mask.to(device)
            logits = model(x)
            raw_loss = criterion(logits, y)
            denom = torch.clamp(mask.sum(), min=1.0)
            loss = (raw_loss * mask).sum() / denom
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach().cpu())
            train_batches += 1
        eval_metrics = evaluate_multilabel_cnn_model(model, val_loader, concepts, device=device)
        epoch_row = {"epoch": epoch, "train_loss": train_loss / max(1, train_batches), "val": eval_metrics}
        history.append(epoch_row)
        if progress_callback is not None:
            progress_callback({"event": "epoch", **epoch_row})

    output_model = Path(output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "version": "multilabel-cnn-probe.v1",
        "arch": config.arch,
        "concepts": concepts,
        "image_size": config.image_size,
        "threshold_present": config.threshold_present,
        "threshold_absent": config.threshold_absent,
        "state_dict": model.state_dict(),
        "train_config": config.__dict__,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "history": history,
        "final_metrics": history[-1]["val"] if history else {},
    }
    torch.save(checkpoint, output_model)
    if progress_callback is not None:
        progress_callback({"event": "saved", "saved_to": str(output_model)})
    return {
        "saved_to": str(output_model),
        "arch": config.arch,
        "concepts": concepts,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "final_metrics": checkpoint["final_metrics"],
        "history": history,
    }


def evaluate_multilabel_cnn_model(model: Any, loader: Any, concepts: list[str], *, device: str) -> dict[str, Any]:
    torch, _nn, _optim, _tv_models, _tv_transforms = _require_torchvision()
    model.eval()
    all_labels: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for x, y, mask, _pid in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
            all_masks.append(mask.numpy())
    if not all_probs:
        return {"micro_accuracy": 0.0, "per_concept": {}}
    return _evaluate_predictions(
        concepts=concepts,
        labels=np.concatenate(all_labels, axis=0),
        masks=np.concatenate(all_masks, axis=0),
        probs=np.concatenate(all_probs, axis=0),
    )


def evaluate_multilabel_cnn_probe(
    model_path: str | Path,
    examples: list[MultiLabelExample],
    *,
    device: str | None = None,
) -> dict[str, Any]:
    torch, _nn, _optim, _tv_models, tv_transforms = _require_torchvision()
    device = _resolve_device(device)
    checkpoint = torch.load(model_path, map_location=device)
    concepts = [normalize_token(x) for x in checkpoint["concepts"]]
    model = build_multilabel_model(checkpoint["arch"], len(concepts), pretrained=False, torch_modules=(torch, _tv_models))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    ds = PatchMultiLabelDataset(examples, concepts, build_eval_transform(tv_transforms, int(checkpoint.get("image_size", 300))))
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    return evaluate_multilabel_cnn_model(model, loader, concepts, device=device)
