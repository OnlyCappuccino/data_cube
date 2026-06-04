from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.services.semantic_graph import normalize_token


DEFAULT_CONCEPT_LABEL_COLUMNS: dict[str, str] = {
    "building": "has_building",
    "road": "has_road",
    "water_body": "has_water_body",
    "flood_water": "has_flood_water",
    "flooded_building_candidate": "is_flooded_building",
    "cloud": "has_cloud",
    "shadow": "has_shadow",
    "dark_roof": "has_dark_roof",
}


@dataclass
class ProbePrediction:
    concept: str
    probability: float
    source: str = "concept_probe"
    model_version: str | None = None


@dataclass
class ConceptProbeModel:
    concept: str
    weights: list[float]
    bias: float
    mean: list[float]
    std: list[float]
    threshold_present: float = 0.65
    threshold_absent: float = 0.35
    positive_count: int = 0
    negative_count: int = 0
    training_count: int = 0
    validation_auc: float | None = None
    validation_accuracy: float | None = None

    def predict_proba(self, embedding: list[float] | np.ndarray) -> float:
        x = np.asarray(embedding, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("embedding must be a 1D vector")
        w = np.asarray(self.weights, dtype=np.float64)
        mean = np.asarray(self.mean, dtype=np.float64)
        std = np.asarray(self.std, dtype=np.float64)
        if x.shape[0] != w.shape[0]:
            raise ValueError(f"embedding dimension mismatch for concept {self.concept}: got {x.shape[0]}, expected {w.shape[0]}")
        z = (x - mean) / np.maximum(std, 1e-6)
        logit = float(np.dot(z, w) + self.bias)
        if logit >= 0:
            return float(1.0 / (1.0 + math.exp(-logit)))
        exp_v = math.exp(logit)
        return float(exp_v / (1.0 + exp_v))


@dataclass
class ConceptProbeBank:
    version: str = "concept-probe-bank.v1"
    embedding_dim: int | None = None
    models: dict[str, ConceptProbeModel] = field(default_factory=dict)
    label_columns: dict[str, str] = field(default_factory=dict)
    training_summary: dict[str, Any] = field(default_factory=dict)

    def available_concepts(self) -> set[str]:
        return set(self.models.keys())

    def predict(self, concept: str, embedding: list[float] | np.ndarray) -> ProbePrediction | None:
        concept_norm = normalize_token(concept)
        model = self.models.get(concept_norm)
        if model is None:
            return None
        probability = model.predict_proba(embedding)
        return ProbePrediction(concept=concept_norm, probability=max(0.0, min(1.0, probability)), model_version=self.version)

    def predict_many(self, embedding: list[float] | np.ndarray, concepts: list[str] | None = None) -> dict[str, ProbePrediction]:
        concept_list = concepts if concepts is not None else sorted(self.models.keys())
        out: dict[str, ProbePrediction] = {}
        for concept in concept_list:
            pred = self.predict(concept, embedding)
            if pred is not None:
                out[pred.concept] = pred
        return out

    def save(self, path: str | Path) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "embedding_dim": self.embedding_dim,
            "label_columns": self.label_columns,
            "training_summary": self.training_summary,
            "models": {
                name: {
                    "concept": model.concept,
                    "weights": model.weights,
                    "bias": model.bias,
                    "mean": model.mean,
                    "std": model.std,
                    "threshold_present": model.threshold_present,
                    "threshold_absent": model.threshold_absent,
                    "positive_count": model.positive_count,
                    "negative_count": model.negative_count,
                    "training_count": model.training_count,
                    "validation_auc": model.validation_auc,
                    "validation_accuracy": model.validation_accuracy,
                }
                for name, model in self.models.items()
            },
        }
        path_obj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ConceptProbeBank":
        path_obj = Path(path)
        payload = json.loads(path_obj.read_text(encoding="utf-8"))
        models: dict[str, ConceptProbeModel] = {}
        for name, item in dict(payload.get("models") or {}).items():
            if not isinstance(item, dict):
                continue
            concept = normalize_token(item.get("concept") or name)
            models[concept] = ConceptProbeModel(
                concept=concept,
                weights=[float(x) for x in item.get("weights", [])],
                bias=float(item.get("bias", 0.0)),
                mean=[float(x) for x in item.get("mean", [])],
                std=[float(x) for x in item.get("std", [])],
                threshold_present=float(item.get("threshold_present", 0.65)),
                threshold_absent=float(item.get("threshold_absent", 0.35)),
                positive_count=int(item.get("positive_count", 0) or 0),
                negative_count=int(item.get("negative_count", 0) or 0),
                training_count=int(item.get("training_count", 0) or 0),
                validation_auc=float(item["validation_auc"]) if isinstance(item.get("validation_auc"), (int, float)) else None,
                validation_accuracy=float(item["validation_accuracy"]) if isinstance(item.get("validation_accuracy"), (int, float)) else None,
            )
        return cls(
            version=str(payload.get("version") or "concept-probe-bank.v1"),
            embedding_dim=int(payload["embedding_dim"]) if isinstance(payload.get("embedding_dim"), int) else None,
            models=models,
            label_columns={str(k): str(v) for k, v in dict(payload.get("label_columns") or {}).items()},
            training_summary=dict(payload.get("training_summary") or {}),
        )


def load_probe_bank(path: str | None) -> ConceptProbeBank | None:
    if not path:
        return None
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    return ConceptProbeBank.load(path_obj)


def _parse_label_value(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null", "-1", "uncertain", "unknown", "ambiguous"}:
        return None
    if text in {"1", "true", "yes", "y", "positive", "present"}:
        return 1
    if text in {"0", "false", "no", "n", "negative", "absent"}:
        return 0
    try:
        number = float(text)
    except ValueError:
        return None
    if number >= 0.5:
        return 1
    if number <= 0.0:
        return 0
    return None


def read_probe_labels(labels_path: str | Path, concept_label_columns: dict[str, str] | None = None) -> dict[str, dict[str, int]]:
    concept_label_columns = concept_label_columns or DEFAULT_CONCEPT_LABEL_COLUMNS
    path_obj = Path(labels_path)
    with path_obj.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None or "patch_id" not in reader.fieldnames:
            raise ValueError("labels CSV must contain a patch_id column")
        out: dict[str, dict[str, int]] = {}
        for row in reader:
            patch_id = str(row.get("patch_id") or "").strip()
            if not patch_id:
                continue
            labels: dict[str, int] = {}
            for concept, column in concept_label_columns.items():
                if column not in row:
                    continue
                parsed = _parse_label_value(row.get(column))
                if parsed is None:
                    continue
                labels[normalize_token(concept)] = parsed
            if labels:
                out[patch_id] = labels
    return out


def _train_logistic_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    learning_rate: float = 0.08,
    max_iter: int = 600,
    l2: float = 1e-3,
) -> tuple[np.ndarray, float]:
    n, d = x.shape
    w = np.zeros(d, dtype=np.float64)
    # Balanced class weighting.
    pos = max(1, int(np.sum(y == 1)))
    neg = max(1, int(np.sum(y == 0)))
    weight_pos = n / (2.0 * pos)
    weight_neg = n / (2.0 * neg)
    sample_weight = np.where(y == 1, weight_pos, weight_neg).astype(np.float64)
    # Bias initialized from class prior.
    prior = min(0.99, max(0.01, float(pos) / float(n)))
    b = math.log(prior / (1.0 - prior))
    for _ in range(max_iter):
        logits = x @ w + b
        logits = np.clip(logits, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        error = (p - y) * sample_weight
        grad_w = (x.T @ error) / n + l2 * w
        grad_b = float(np.sum(error) / n)
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b
    return w, float(b)


def _auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Pairwise AUC; fine for small patch benchmarks.
    total = 0.0
    for val in pos:
        total += float(np.sum(val > neg)) + 0.5 * float(np.sum(val == neg))
    return float(total / (len(pos) * len(neg)))


def train_probe_bank(
    embeddings_by_patch: dict[str, list[float]],
    labels_by_patch: dict[str, dict[str, int]],
    *,
    concept_label_columns: dict[str, str] | None = None,
    version: str = "concept-probe-bank.v1",
    min_positive: int = 5,
    min_negative: int = 5,
    threshold_present: float = 0.65,
    threshold_absent: float = 0.35,
) -> ConceptProbeBank:
    concept_label_columns = {normalize_token(k): v for k, v in (concept_label_columns or DEFAULT_CONCEPT_LABEL_COLUMNS).items()}
    shared_patch_ids = [pid for pid in labels_by_patch.keys() if pid in embeddings_by_patch]
    if not shared_patch_ids:
        raise ValueError("No overlapping patch_ids between labels and embeddings")
    first_embedding = np.asarray(embeddings_by_patch[shared_patch_ids[0]], dtype=np.float64)
    if first_embedding.ndim != 1:
        raise ValueError("Patch embeddings must be 1D vectors")
    embedding_dim = int(first_embedding.shape[0])
    models: dict[str, ConceptProbeModel] = {}
    summary: dict[str, Any] = {
        "training_patch_count": len(shared_patch_ids),
        "embedding_dim": embedding_dim,
        "skipped_concepts": {},
    }
    for concept in concept_label_columns.keys():
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for patch_id in shared_patch_ids:
            label = labels_by_patch.get(patch_id, {}).get(concept)
            if label is None:
                continue
            emb = np.asarray(embeddings_by_patch[patch_id], dtype=np.float64)
            if emb.ndim != 1 or emb.shape[0] != embedding_dim:
                continue
            xs.append(emb)
            ys.append(int(label))
        if not xs:
            summary["skipped_concepts"][concept] = "no labeled samples"
            continue
        y = np.asarray(ys, dtype=np.float64)
        pos = int(np.sum(y == 1))
        neg = int(np.sum(y == 0))
        if pos < min_positive or neg < min_negative:
            summary["skipped_concepts"][concept] = f"not enough positives/negatives pos={pos} neg={neg}"
            continue
        x_raw = np.stack(xs).astype(np.float64)
        mean = np.mean(x_raw, axis=0)
        std = np.std(x_raw, axis=0)
        x = (x_raw - mean) / np.maximum(std, 1e-6)
        w, b = _train_logistic_regression(x, y)
        logits = x @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        acc = float(np.mean((pred >= 0.5) == (y == 1)))
        auc = _auc_score(y, pred)
        models[concept] = ConceptProbeModel(
            concept=concept,
            weights=w.astype(float).tolist(),
            bias=float(b),
            mean=mean.astype(float).tolist(),
            std=np.maximum(std, 1e-6).astype(float).tolist(),
            threshold_present=threshold_present,
            threshold_absent=threshold_absent,
            positive_count=pos,
            negative_count=neg,
            training_count=len(ys),
            validation_auc=auc,
            validation_accuracy=acc,
        )
    if not models:
        raise ValueError("No concept probes were trained. Check label columns and sample counts.")
    summary["trained_concepts"] = {
        name: {
            "positive_count": model.positive_count,
            "negative_count": model.negative_count,
            "training_count": model.training_count,
            "training_accuracy": model.validation_accuracy,
            "training_auc": model.validation_auc,
        }
        for name, model in models.items()
    }
    return ConceptProbeBank(
        version=version,
        embedding_dim=embedding_dim,
        models=models,
        label_columns=concept_label_columns,
        training_summary=summary,
    )
