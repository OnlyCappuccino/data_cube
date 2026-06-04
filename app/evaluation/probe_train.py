from __future__ import annotations

import csv
import json
import pickle
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_CLASSES = ["building", "road", "water_body"]


@dataclass
class ProbeTrainConfig:
    classes: list[str]
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 10
    lr: float = 1e-4
    seed: int = 42
    label_ratio_threshold: float = 0.0
    model_type: str = "sklearn_logistic_image_feature_probe"
    split_strategy: str = "dataset_split_files_or_region_hash"


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_training_manifest(
    evidence_csv: str | Path,
    output_csv: str | Path,
    *,
    classes: list[str] | None = None,
    threshold: float = 0.0,
    seed: int = 42,
    sample_size: int | None = None,
) -> list[dict[str, Any]]:
    classes = classes or DEFAULT_CLASSES
    rows = _read_csv(evidence_csv)
    if sample_size is not None:
        rows = rows[:sample_size]
    rng = random.Random(seed)
    by_region: dict[str, float] = {}
    manifest: list[dict[str, Any]] = []
    for row in rows:
        region = row.get("region") or row.get("city") or row.get("image_id", "")
        if region not in by_region:
            by_region[region] = rng.random()
        split = row.get("split", "")
        if split not in {"train", "val", "test"}:
            value = by_region[region]
            split = "train" if value < 0.7 else "val" if value < 0.8 else "test"
        item: dict[str, Any] = {
            "image_id": row.get("image_id", ""),
            "image_path": row.get("image_path", ""),
            "label_path": row.get("label_path", ""),
            "region": region,
            "split": split,
        }
        for concept in classes:
            ratio = float(row.get(f"{concept}_ratio", 0.0) or 0.0)
            item[f"{concept}_ratio"] = f"{ratio:.8f}"
            item[f"has_{concept}"] = "1" if ratio > threshold else "0"
        manifest.append(item)
    fields = ["image_id", "image_path", "label_path", "region", "split"]
    for concept in classes:
        fields.extend([f"{concept}_ratio", f"has_{concept}"])
    _write_csv(output_csv, manifest, fields)
    return manifest


def extract_image_features(image_path: str | Path, image_size: int = 224) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((image_size, image_size))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if arr.size == 0:
        return np.zeros(80, dtype=np.float32)
    feats: list[float] = []
    flat = arr.reshape(-1, 3)
    feats.extend(flat.mean(axis=0).tolist())
    feats.extend(flat.std(axis=0).tolist())
    feats.extend(np.percentile(flat, [5, 25, 50, 75, 95], axis=0).reshape(-1).tolist())
    for ch in range(3):
        hist, _ = np.histogram(flat[:, ch], bins=16, range=(0.0, 1.0), density=True)
        feats.extend(hist.tolist())
    gray = arr.mean(axis=2)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    feats.extend([float(np.abs(gx).mean()), float(np.abs(gy).mean()), float(gray.mean()), float(gray.std())])
    return np.asarray(feats, dtype=np.float32)


def _labels_from_rows(rows: list[dict[str, str]], classes: list[str]) -> np.ndarray:
    y = []
    for row in rows:
        y.append([1 if str(row.get(f"has_{c}", "0")).strip() in {"1", "true", "True"} else 0 for c in classes])
    return np.asarray(y, dtype=np.int32)


def _binary_metrics_np(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    fp = float(((y_true == 0) & (y_pred == 1)).sum())
    tn = float(((y_true == 0) & (y_pred == 0)).sum())
    fn = float(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": (tp + tn) / max(1.0, tp + fp + tn + fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _metrics(y_true: np.ndarray, scores: np.ndarray, classes: list[str]) -> list[dict[str, Any]]:
    pred = (scores >= 0.5).astype(int)
    rows: list[dict[str, Any]] = []
    for idx, concept in enumerate(classes):
        yt = y_true[:, idx]
        yp = pred[:, idx]
        m = _binary_metrics_np(yt, yp)
        rows.append(
            {
                "class": concept,
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "positive_count": int(yt.sum()),
                "negative_count": int(len(yt) - yt.sum()),
            }
        )
    macro_values = [_binary_metrics_np(y_true[:, idx], pred[:, idx]) for idx in range(len(classes))]
    rows.append(
        {
            "class": "macro",
            "accuracy": float((pred == y_true).mean()),
            "precision": float(sum(m["precision"] for m in macro_values) / max(1, len(macro_values))),
            "recall": float(sum(m["recall"] for m in macro_values) / max(1, len(macro_values))),
            "f1": float(sum(m["f1"] for m in macro_values) / max(1, len(macro_values))),
            "positive_count": int(y_true.sum()),
            "negative_count": int(y_true.size - y_true.sum()),
        }
    )
    return rows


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


def _train_sklearn_probe(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    output: Path,
    ckpt: Path,
    cfg: ProbeTrainConfig,
) -> dict[str, Any]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    classes = cfg.classes
    x_train = np.vstack([extract_image_features(r["image_path"], cfg.image_size) for r in train_rows])
    y_train = _labels_from_rows(train_rows, classes)
    model = make_pipeline(
        StandardScaler(),
        OneVsRestClassifier(
            LogisticRegression(max_iter=max(100, int(cfg.epochs) * 100), class_weight="balanced", random_state=cfg.seed)
        ),
    )
    model.fit(x_train, y_train)

    def eval_split(name: str, data_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
        x = np.vstack([extract_image_features(r["image_path"], cfg.image_size) for r in data_rows])
        y = _labels_from_rows(data_rows, classes)
        scores = _predict_scores(model, x, classes)
        metrics = _metrics(y, scores, classes)
        _write_csv(output / f"{name}_metrics.csv", metrics)
        return metrics

    val_metrics = eval_split("val", val_rows)
    test_metrics = eval_split("test", test_rows)
    _write_csv(output / "train_log.csv", [{"epoch": 1, "train_samples": len(train_rows), "note": "sklearn logistic regression fit"}])
    checkpoint = {
        "model_type": cfg.model_type,
        "classes": classes,
        "image_size": cfg.image_size,
        "model": model,
        "config": asdict(cfg),
        "feature_version": "color_histogram_texture.v1",
    }
    for name in ("best_probe.pt", "last_probe.pt"):
        with (ckpt / name).open("wb") as fp:
            pickle.dump(checkpoint, fp)
    return {"val_metrics": val_metrics, "test_metrics": test_metrics, "checkpoint_type": "sklearn"}


def _require_torchvision() -> tuple[Any, Any, Any]:
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    return torch, nn, (models, transforms)


class _TorchManifestDataset:
    def __init__(self, rows: list[dict[str, str]], classes: list[str], transform: Any) -> None:
        self.rows = rows
        self.classes = classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        torch, _nn, _tv = _require_torchvision()
        row = self.rows[idx]
        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")
        y = [1.0 if str(row.get(f"has_{c}", "0")).strip() in {"1", "true", "True"} else 0.0 for c in self.classes]
        return self.transform(image), torch.tensor(y, dtype=torch.float32)


def _build_resnet18(num_labels: int) -> Any:
    torch, _nn, tv = _require_torchvision()
    models, _transforms = tv
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_labels)
    return model


def _torch_scores(model: Any, loader: Any, device: str) -> tuple[np.ndarray, np.ndarray, float]:
    torch, nn, _tv = _require_torchvision()
    criterion = nn.BCEWithLogitsLoss()
    model.eval()
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    losses: list[float] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(float(loss.detach().cpu()))
            labels.append(y.detach().cpu().numpy())
            scores.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.vstack(labels), np.vstack(scores), float(sum(losses) / max(1, len(losses)))


def _train_torch_probe(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    output: Path,
    ckpt: Path,
    cfg: ProbeTrainConfig,
    *,
    batch_size: int,
    lr: float,
) -> dict[str, Any]:
    torch, nn, tv = _require_torchvision()
    _models, transforms = tv
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
    train_tf = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_ds = _TorchManifestDataset(train_rows, cfg.classes, train_tf)
    val_ds = _TorchManifestDataset(val_rows, cfg.classes, eval_tf)
    test_ds = _TorchManifestDataset(test_rows, cfg.classes, eval_tf)
    loader_kwargs = {"batch_size": batch_size, "num_workers": 0}
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = torch.utils.data.DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = torch.utils.data.DataLoader(test_ds, shuffle=False, **loader_kwargs)
    model = _build_resnet18(len(cfg.classes)).to(device)
    y_train = _labels_from_rows(train_rows, cfg.classes)
    pos = y_train.sum(axis=0).astype(np.float32)
    neg = len(y_train) - pos
    pos_weight = torch.tensor(np.where(pos > 0, neg / np.maximum(pos, 1), 1.0), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_f1 = -1.0
    best_state: dict[str, Any] | None = None
    log_rows: list[dict[str, Any]] = []
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        losses: list[float] = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        y_val, s_val, val_loss = _torch_scores(model, val_loader, device)
        val_metrics = _metrics(y_val, s_val, cfg.classes)
        val_macro_f1 = float(val_metrics[-1]["f1"])
        row = {
            "epoch": epoch,
            "train_loss": sum(losses) / max(1, len(losses)),
            "val_loss": val_loss,
            "val_macro_f1": val_macro_f1,
            "device": device,
        }
        log_rows.append(row)
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    _write_csv(output / "train_log.csv", log_rows)
    if best_state is not None:
        model.load_state_dict(best_state)
    y_val, s_val, _val_loss = _torch_scores(model, val_loader, device)
    val_metrics = _metrics(y_val, s_val, cfg.classes)
    _write_csv(output / "val_metrics.csv", val_metrics)
    y_test, s_test, _test_loss = _torch_scores(model, test_loader, device)
    test_metrics = _metrics(y_test, s_test, cfg.classes)
    _write_csv(output / "test_metrics.csv", test_metrics)
    checkpoint = {
        "model_type": "torch_resnet18_multilabel",
        "arch": "resnet18",
        "classes": cfg.classes,
        "image_size": cfg.image_size,
        "state_dict": model.state_dict(),
        "config": asdict(cfg),
        "feature_version": "resnet18_rgb.v1",
    }
    torch.save(checkpoint, ckpt / "best_probe.pt")
    torch.save(checkpoint, ckpt / "last_probe.pt")
    return {"val_metrics": val_metrics, "test_metrics": test_metrics, "checkpoint_type": "torch_resnet18", "device": device}


def train_probe(
    manifest_csv: str | Path,
    output_dir: str | Path,
    checkpoint_dir: str | Path,
    *,
    classes: list[str] | None = None,
    image_size: int = 224,
    batch_size: int = 16,
    epochs: int = 10,
    lr: float = 1e-4,
    seed: int = 42,
    sample_size: int | None = None,
) -> dict[str, Any]:
    classes = classes or DEFAULT_CLASSES
    cfg = ProbeTrainConfig(classes=classes, image_size=image_size, batch_size=batch_size, epochs=epochs, lr=lr, seed=seed)
    rows = _read_csv(manifest_csv)
    if sample_size is not None:
        rows = rows[:sample_size]
    rows = [r for r in rows if Path(r.get("image_path", "")).exists()]
    if len(rows) < 4:
        raise ValueError("Not enough image rows to train probe")
    train_rows = [r for r in rows if r.get("split") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    if not train_rows or not val_rows or not test_rows:
        train_rows = rows[: max(1, int(len(rows) * 0.7))]
        val_rows = rows[len(train_rows) : len(train_rows) + max(1, int(len(rows) * 0.1))]
        test_rows = rows[len(train_rows) + len(val_rows) :] or val_rows
    output = Path(output_dir)
    ckpt = Path(checkpoint_dir)
    output.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)
    config_dict = asdict(cfg)
    config_dict["train_rows"] = len(train_rows)
    config_dict["val_rows"] = len(val_rows)
    config_dict["test_rows"] = len(test_rows)
    (output / "train_config.json").write_text(json.dumps(config_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    split_rows: list[dict[str, Any]] = []
    for split, split_rows_src in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        y = _labels_from_rows(split_rows_src, classes)
        item: dict[str, Any] = {"split": split, "count": len(split_rows_src)}
        for idx, concept in enumerate(classes):
            item[f"{concept}_positive"] = int(y[:, idx].sum()) if len(y) else 0
            item[f"{concept}_negative"] = int(len(y) - item[f"{concept}_positive"])
        split_rows.append(item)
    _write_csv(output / "split_summary.csv", split_rows)
    try:
        train_result = _train_torch_probe(train_rows, val_rows, test_rows, output, ckpt, cfg, batch_size=batch_size, lr=lr)
        model_note = "PyTorch torchvision ResNet18 multi-label probe trained from RGB images."
    except Exception as exc:
        train_result = _train_sklearn_probe(train_rows, val_rows, test_rows, output, ckpt, cfg)
        model_note = f"Fallback sklearn image-feature probe was used because PyTorch training failed: {exc}"
    val_metrics = train_result["val_metrics"]
    test_metrics = train_result["test_metrics"]
    summary = [
        "# Probe Retrain Summary",
        "",
        model_note,
        "",
        f"- training_source: `{manifest_csv}`",
        f"- checkpoint_best: `{ckpt / 'best_probe.pt'}`",
        f"- checkpoint_last: `{ckpt / 'last_probe.pt'}`",
        f"- classes: {classes}",
        f"- train/val/test rows: {len(train_rows)}/{len(val_rows)}/{len(test_rows)}",
        f"- checkpoint_type: {train_result.get('checkpoint_type')}",
        f"- device: {train_result.get('device', 'cpu')}",
        "",
        "Cross-dataset generalization remains a limitation if trained on OpenEarthMap itself.",
    ]
    (output / "probe_retrain_summary.md").write_text("\n".join(summary), encoding="utf-8")
    return {
        "checkpoint": str(ckpt / "best_probe.pt"),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "test_count": len(test_rows),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "output_dir": str(output),
    }
