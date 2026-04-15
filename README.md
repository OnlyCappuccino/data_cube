# 语义 Data Cube 原型

本仓库实现了一个面向生产形态的语义 Data Cube 原型，核心能力包括：

- 异步入库链路：由 manifest 驱动，将样本索引到图谱控制面。
- 异步查询链路：任务解构 -> 图谱硬过滤 -> CLIP 重排 -> 返回 UUID。
- 控制面与数据面解耦：物理张量数据保留在 `npy/zarr`，语义与检索逻辑落在 Neo4j。

## 架构说明

- `api` 服务：
  - `POST /v1/ingest`：创建异步入库任务。
  - `GET /v1/ingest/{job_id}`：查询入库任务状态与结果。
  - `POST /v1/query`：创建异步查询任务。
  - `GET /v1/query/{request_id}`：查询检索任务状态与结果。
- `worker` 服务：
  - 从 SQLite 任务队列轮询待处理任务。
  - 执行入库/查询主流程。
- `model-gateway` 服务：
  - `MM-Text`：任务解构模拟（对应 LLM 职责）。
  - `MM-Vision`：原子语义提取模拟（对应 VLM 职责）。
  - `CLIP`：图像/文本向量生成模拟。
- `neo4j`：
  - 存储语义图谱节点关系和 patch embedding。
  - 使用原生向量索引（`patch_embedding_index`）。

## 快速开始（Docker Compose）

```bash
docker compose up --build -d
```

健康检查：

```bash
curl http://localhost:8000/healthz
curl http://localhost:8010/healthz
```

创建入库任务：

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d "{\"manifest_path\":\"/data/samples/manifest.json\"}"
```

创建查询任务：

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d "{\"query_text\":\"城市内涝水淹建筑，去除云层阴影\",\"top_k\":5}"
```

## 本地开发

安装依赖：

```bash
python -m pip install -e ".[dev]"
```

启动模型网关：

```bash
uvicorn app.model_gateway:app --reload --port 8010
```

启动 API：

```bash
uvicorn app.main:app --reload --port 8000
```

启动 Worker：

```bash
python -m app.worker
```

CLI 示例：

```bash
python -m app.cli ingest --manifest ./data/samples/manifest.json
python -m app.cli query --text "城市内涝水淹建筑，去除云层阴影" --top-k 5
```

## Manifest 示例

示例文件：`data/samples/manifest.json`

```json
{
  "samples": [
    {
      "patch_id": "patch-001",
      "image_uri": "/data/images/flood_building_scene_001.png",
      "tensor_uri": "/data/tensors/patch-001.zarr",
      "metadata": {
        "timestamp": "2024-06-01T03:00:00Z",
        "atoms": ["water", "building", "road"]
      }
    }
  ]
}
```

## 测试

```bash
pytest -q
```
