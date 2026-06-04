from __future__ import annotations

import math
from typing import Iterable


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def binary_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float | None:
    pairs = [(int(y), float(s)) for y, s in zip(y_true, y_score)]
    pos = [s for y, s in pairs if y == 1]
    neg = [s for y, s in pairs if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def average_precision_score(y_true: Iterable[int], y_score: Iterable[float]) -> float | None:
    pairs = sorted(((float(s), int(y)) for y, s in zip(y_true, y_score)), reverse=True)
    pos_total = sum(y for _s, y in pairs)
    if pos_total == 0:
        return None
    hits = 0
    total = 0.0
    for rank, (_score, y) in enumerate(pairs, start=1):
        if y:
            hits += 1
            total += hits / rank
    return total / pos_total


def pr_auc(y_true: Iterable[int], y_score: Iterable[float]) -> float | None:
    pairs = sorted(((float(s), int(y)) for y, s in zip(y_true, y_score)), reverse=True)
    pos_total = sum(y for _s, y in pairs)
    if pos_total == 0:
        return None
    points: list[tuple[float, float]] = [(0.0, 1.0)]
    tp = 0
    fp = 0
    for _score, y in pairs:
        if y:
            tp += 1
        else:
            fp += 1
        recall = tp / pos_total
        precision = tp / max(1, tp + fp)
        points.append((recall, precision))
    area = 0.0
    for (r0, p0), (r1, p1) in zip(points, points[1:]):
        area += (r1 - r0) * ((p0 + p1) / 2.0)
    return float(area)


def dcg(relevances: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def ndcg_at_k(relevances: list[int], k: int) -> float:
    top = relevances[:k]
    ideal = sorted(relevances, reverse=True)[:k]
    denom = dcg(ideal)
    return safe_div(dcg(top), denom)

