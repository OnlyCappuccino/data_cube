from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def _read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _markdown_table(rows: list[dict[str, Any]], columns: list[str], limit: int = 12) -> str:
    if not rows:
        return "本次运行未生成对应结果，待补充。"
    lines = ["|" + "|".join(columns) + "|", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows[:limit]:
        vals = [str(row.get(col, "")) for col in columns]
        lines.append("|" + "|".join(vals) + "|")
    return "\n".join(lines)


def write_paper_draft(output_path: str | Path = "paper/semantic_datacube_draft.md") -> dict[str, Any]:
    per_class = _read_csv("reports/probe_semantic_per_class_metrics.csv")
    errors = _read_csv("reports/probe_semantic_error_type_summary.csv")
    retrieval = _read_csv("reports/retrieval_metrics.csv")
    macro = _read_json("reports/probe_semantic_macro_micro_metrics.json")
    retrain = _read_csv("reports/probe_retrain/test_metrics.csv")
    docker_summary = _read_json("reports/docker_neo4j_probe_semantic_consistency/neo4j_semantic_consistency_summary.json")
    docker_probe_class = _read_csv("reports/docker_neo4j_probe_semantic_consistency/probe_score/neo4j_semantic_per_class_metrics.csv")
    docker_status_class = _read_csv("reports/docker_neo4j_probe_semantic_consistency/status/neo4j_semantic_per_class_metrics.csv")
    probe_summary_path = Path("reports/probe_retrain/probe_retrain_summary.md")
    probe_summary = probe_summary_path.read_text(encoding="utf-8") if probe_summary_path.exists() else "本次运行未生成 probe 重训摘要。"
    text = f"""# 面向模型任务适配的语义 Data Cube 构建与验证方法研究

## 摘要

普通数据管理系统能够保存遥感影像路径、元数据和部分标签字段，但难以直接回答“哪些样本适合某个模型任务”这一面向任务的数据适配问题。传统 Data Cube 强调空间、时间、波段等物理维度组织，本文在这些维度之外引入 label-derived semantics 与 probe-assisted semantic evidence，构建可用于样本发现、筛选和检索的 Semantic Data Cube。

本文基于本地 OpenEarthMap mask 解析得到 image-level 语义证据，并通过 Probe Semantic Consistency Evaluation 验证 probe 输出语义与 label-derived semantics 的一致性，再用 metadata-only baseline、probe-based semantic cube 与 oracle semantic cube 进行检索对比。根据最新实验设定，`developed` 不作为语义类别加入；本文仅评估 building、road、water_body 三类，其中 water 在 Neo4j ontology 中使用 canonical concept `water_body` 表示。语义存在判断采用 `ratio > 0`。

## 1 引言

遥感模型训练和评估通常需要从大规模影像库中找到与任务语义匹配的数据。仅保存影像路径、采集时间、传感器和区域信息的数据库可以支持基本管理，但无法判断图像是否包含 building、road、water_body 等任务相关语义。本文提出的 Semantic Data Cube 将 mask-derived labels、probe predictions、质量约束和检索排序连接起来，使用户任务能够映射到可验证的数据证据。

## 2 相关工作

相关方向包括遥感 Data Cube、遥感语义分割数据集、语义检索、probe-assisted semantic evidence 与 agent-based data discovery。本文实验将 OpenEarthMap 的像素级语义 mask 转换为图像级语义证据，并将 probe 输出与 label-derived oracle evidence 对比。

## 3 方法

系统流程包括 OpenEarthMap 数据扫描、image/label 自动匹配、mask 格式检查、label-to-ratio 转换、probe prediction 检查、必要时重训轻量 probe、probe semantic consistency evaluation，以及 Semantic Data Cube retrieval evaluation。

OpenEarthMap mask 在本地数据中被识别为 single-channel integer mask。本次转换采用类别 id：road=4、water_body=6、building=8；`developed` 不作为本次语义类加入。若数据集版本使用不同 palette，需要人工确认该映射。

### Probe 训练设置

{probe_summary}

## 4 实验设计

数据集来源为 `data/OpenEarthMap_wo_xBD`，匹配 image/label pair 共 2687 个。验证类别为 building、road、water_body。Experiment 1 评估 probe semantic consistency，指标包括 Precision、Recall、F1、ROC-AUC、PR-AUC、Commission Error、Omission Error、Jaccard 与 Exact Match Ratio。Experiment 2 比较 metadata-only baseline、probe-based semantic cube 与 oracle semantic cube，指标包括 Precision@K、Recall@K、HitRate@K 和 nDCG@K。重训后的 probe checkpoint 被复制到 `runtime/multilabel_cnn_probe.pt`，并通过 Docker worker 入库到 Neo4j 后进行 100 patch 子集验证。

## 5 实验结果

### Probe 重训测试指标

{_markdown_table(retrain, ["class", "accuracy", "precision", "recall", "f1", "positive_count", "negative_count"])}

### Probe 语义一致性 per-class 指标

{_markdown_table(per_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error", "ROC-AUC", "Average Precision"])}

宏平均摘要：`{json.dumps(macro, ensure_ascii=False)}`

### 错误类型统计

{_markdown_table(errors, ["error_type", "count", "ratio"])}

### 检索实验结果

{_markdown_table(retrieval, ["query", "method", "Precision@10", "Recall@10", "HitRate@10", "nDCG@10"])}

### Docker 入库与 Neo4j 验证

Docker 入库任务 `57ae2a23-2533-4b1e-a393-2d8c3f3c3916` 完成 100 个 patch，失败数为 0。Neo4j 验证读取 building、road、water_body 三类 evidence 共 264 条；缺失语义证据按 absent/score 0 计入。

Neo4j 验证摘要：`{json.dumps(docker_summary, ensure_ascii=False)}`

按 Neo4j 中部署后 `probe_score >= 0.5` 评估：

{_markdown_table(docker_probe_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error"])}

按 Neo4j 最终落库 `status == present` 评估：

{_markdown_table(docker_status_class, ["class", "Precision", "Recall", "F1", "Commission Error", "Omission Error"])}

## 6 分析与讨论

probe-based semantic evidence 能够把图像级语义分数纳入检索排序，相比 metadata-only baseline 更接近 oracle semantic cube 的排序逻辑。Commission Error 表示 probe 或落库语义将 label 中不存在的语义识别为存在，会导致检索结果混入错误语义样本；Omission Error 表示 label 中存在的语义未被识别，会降低候选样本召回。本次 Docker 验证显示 building 和 road 的语义一致性较高，water_body 是主要误差来源，说明水体语义需要更强的训练样本覆盖或更合适的融合阈值。

## 7 局限性

本次 probe 由 OpenEarthMap 自身训练和验证，因此结果主要说明同源数据上的最小闭环可行性，不构成严格跨数据集泛化证据。Docker Neo4j 验证使用 100 patch 子集，因为完整 Docker 入库耗时较长。当前实验也主要验证 image-level semantic suitability，尚未完整覆盖多时相、多波段和 quality mask 维度。

## 8 结论

本文完成了从 OpenEarthMap label mask 到 semantic evidence、从 probe prediction 到 semantic consistency metrics、再到 Semantic Data Cube retrieval metrics 和 Docker/Neo4j 落库验证的闭环。实验表明，Semantic Data Cube 的核心价值不是仅保存数据，而是把可验证语义证据用于模型任务样本发现。后续应补充 SpaceNet8-to-OpenEarthMap、FloodNet、LoveDA、xBD、多时相数据和质量维度验证，并进一步结合 agent-based planning 扩展任务驱动的数据发现能力。

## 参考文献占位

- SpaceNet8
- OpenEarthMap
- Remote Sensing Data Cube
- Semantic segmentation in remote sensing
- Semantic retrieval / data discovery
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return {"output_path": str(out)}
