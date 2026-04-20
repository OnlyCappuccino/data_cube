# 语义 Data Cube 原型

本仓库实现了一个面向生产形态的语义 Data Cube 原型，核心能力包括：

- 异步入库链路：由 manifest 驱动，将样本索引到图谱控制面。
- 异步查询链路：任务解构 -> CLIP 文本向量对齐本体概念 -> Patch 级语义证据过滤 -> CLIP 重排 -> 返回 UUID。
- 控制面与数据面解耦：物理张量数据保留在 `npy/zarr`，语义与检索逻辑落在 Neo4j。
- 真实 Data Cube：入库时将样本写入本地 Zarr 立方体，支持按 `patch_id` 读取数组与预览。
- 入库三阶段处理：`ARD/去云 -> 时空 gridding -> Zarr + STAC 索引`。
- 证据图口径：当前实现为 `Patch -> SemanticEvidence -> Concept`，关系为“弱语义关系证据”，不声明对象级几何事实。

## 架构说明

- `api` 服务：
  - `POST /v1/ingest`：创建异步入库任务。
  - `GET /v1/ingest/{job_id}`：查询入库任务状态与结果。
  - `POST /v1/query`：创建异步查询任务。
  - `GET /v1/query/{request_id}`：查询检索任务状态与结果。
  - `GET /v1/cube/{patch_id}/meta`：读取 patch 在 Data Cube 中的元信息。
  - `GET /v1/cube/{patch_id}/array`：下载 patch 的 `.npy` 数组（可 `fmt=json`）。
  - `GET /v1/cube/{patch_id}/preview`：返回 patch 快速预览图（PNG）。
  - `GET /v1/cube/window`：按时空窗口返回 `T,X,Y,C` 切片（`fmt=npy|json`）。
  - `GET /v1/cube/window-geo`：按真实地理 `bbox + crs` 返回 `T,X,Y,C` 切片（`fmt=npy|json`）。
  - `GET /v1/cube/window-geo-preview`：按真实地理窗口直接返回预览 PNG（可选 `t_index`）。
- `worker` 服务：
  - 从 SQLite 任务队列轮询待处理任务。
  - 执行入库/查询主流程。
  - 入库内部按三阶段执行：
    - `ARD`：反射率归一化（`INGEST_REFLECTANCE_SCALE`）并记录处理报告。
    - `去云`：优先使用显式云掩膜（`cloud_mask_uri`）或 SCL 分类图（`scl_uri`）。
    - `Gridding`：基于 rasterio 重投影到 `CUBE_CRS`，支持固定输出网格或按分辨率重采样，并按 `day/month` 时间切片。
    - `格式与索引`：写入 Zarr patch，并写入本地 STAC-like 目录索引。
- `model-gateway` 服务：
  - `MM-Text`：任务解构（可接真实本地多模态模型）。
  - `MM-Vision`：Patch 级语义证据提取（可接真实本地多模态模型）。
  - `CLIP`：图像/文本向量生成（可接真实本地 CLIP 服务）。
- `neo4j`：
  - 存储语义证据图关系、`Patch.embedding` 与 `Concept.embedding`。
  - 使用原生向量索引（`patch_embedding_index`、`concept_embedding_index`）。

## 快速开始（Docker Compose）

```bash
docker compose up --build -d
```

健康检查：

```bash
curl http://localhost:8000/healthz
curl http://localhost:8010/healthz
```

打开实时任务面板（提交任务 + 自动轮询进度 + 结果图预览）：

```bash
http://localhost:8000/ui
```

网页里还提供了 `Geo Window Preview (bbox + CRS)` 区域，可直接输入 `bbox/crs/time`，点击后实时看到地理窗口预览图与返回元数据。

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

如果要在本机直接跑真实 RemoteCLIP，请安装机器学习依赖：

```bash
python -m pip install -e ".[dev,ml]"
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
python -m app.cli cube-window --x-min 0 --y-min 0 --x-max 512 --y-max 512 --time-start 2024-06-01T00:00:00Z --time-end 2024-06-30T23:59:59Z
python -m app.cli cube-window-geo --bbox "116.30,39.85,116.55,40.00" --crs EPSG:4326 --out-width 512 --out-height 512 --time-start 2024-06-01T00:00:00Z --time-end 2024-06-30T23:59:59Z
```

## 真实本地模型配置

1. 复制配置模板：

```bash
cp .env.example .env
```

2. 打开 `.env`，至少配置这些字段：
- `MODEL_GATEWAY_BACKEND=real_local`
- `MM_TEXT_BASE_URL`、`MM_TEXT_MODEL`（任务解构模型，OpenAI 兼容 `/v1/chat/completions`）
- `MM_VISION_BASE_URL`、`MM_VISION_MODEL`（视觉语义提取模型，OpenAI 兼容 `/v1/chat/completions`，支持 `image_url`）
- `CLIP_BACKEND=remoteclip_local`
- `CLIP_PROCESSOR_ID=openai/clip-vit-base-patch32`
- `CLIP_MODEL_ID=/runtime/models/remoteclip`（推荐本地目录，目录内需包含 `config.json` 和 `model.safetensors`）
- `CLIP_DEVICE=auto`（可改成 `cpu` 或 `cuda`）
- `CLIP_EMBEDDING_DIM=512`
- `CLIP_CACHE_DIR=/runtime/hf-cache`（建议保留，用于缓存 HuggingFace/RemoteCLIP 权重）
- `CLIP_PREWARM_ON_STARTUP=true`（建议保留，容器启动时预热 CLIP）
- `HF_HUB_DISABLE_XET=1`（建议保留，避免部分网络环境下 Xet/CAS 分片下载卡在 416）

3. 启动服务：

```bash
docker compose up --build -d
```

4. 检查模型网关是否已切到真实后端：

```bash
curl http://localhost:8010/healthz
```

返回中 `backend` 应为 `real_local`。

如果开启了启动预热，返回中 `clip_status` 应为 `ready`。
若预热失败，`model-gateway` 仍会启动，`/healthz` 中会返回 `clip_status=failed` 与 `clip_error` 便于排查。

`remoteclip_local` 当前按 OpenCLIP 兼容格式加载 RemoteCLIP 权重。推荐先将模型下载到本地目录，再通过 `./runtime:/runtime` 挂载给容器使用，这样后续重启不会重复下载。
预热期间会在 `model-gateway` 日志里打印 `CLIP prewarm cache: X MB (+Y MB)`，可用来观察下载进度。

如果你通过网页查看结果图，请确保 `DATA_ROOT=/data`（默认即是），并在 `manifest` 中使用容器内路径（例如 `/data/ES_TEST_RAW_01__visual.tif`）。

Data Cube 真实存储使用 `CUBE_STORE_PATH`（默认 `/runtime/cube.zarr`）。
STAC 索引输出使用 `STAC_CATALOG_PATH`（默认 `/runtime/stac_catalog.json`）。

入库流水线相关配置：
- `INGEST_PIPELINE_PROFILE=production|compatible`
- `INGEST_STRICT_GEOSPATIAL_INPUTS=true|false`
- `INGEST_REQUIRE_CLOUD_MASK=true|false`
- `INGEST_ENABLE_ARD=true|false`
- `INGEST_REFLECTANCE_SCALE=10000`
- `INGEST_ENABLE_CLOUD_MASK=true|false`
- `INGEST_CLOUD_BRIGHTNESS_THRESHOLD=0.8`
- `INGEST_CLOUD_WHITENESS_THRESHOLD=0.08`
- `INGEST_GRID_TARGET_WIDTH=0`（`0` 表示不强制重采样）
- `INGEST_GRID_TARGET_HEIGHT=0`
- `INGEST_TARGET_RESOLUTION=0`（`0` 表示由数据自动推导）
- `INGEST_RESAMPLING=bilinear|nearest|cubic|average`
- `INGEST_TIME_BUCKET=none|day|month`

当 `CLIP_BACKEND=http` 时，CLIP 服务返回格式要求：
- `{"embedding":[...]}`
- 或 OpenAI 风格 `{"data":[{"embedding":[...]}]}`

入库任务结果会包含：
- `pipeline_reports`：每个 patch 的三阶段处理报告。
- `stac_items`：写入的 STAC item 信息。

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

建议在 `metadata` 中补充时空索引字段，以启用窗口检索：
- `timestamp`：ISO8601（例如 `2024-06-01T03:00:00Z`）
- `x` / `y`：patch 左上角在统一网格中的像素坐标（整数）
- `bbox`：真实地理范围 `[minx,miny,maxx,maxy]`
- `crs`：patch 所在坐标系（例如 `EPSG:4326`）
- `cloud_mask_uri`：显式云掩膜路径（推荐，0=有效，非0=云/无效）
- `scl_uri`：Sentinel-2 SCL 分类图路径（可替代 `cloud_mask_uri`）

窗口检索示例：

```bash
curl "http://localhost:8000/v1/cube/window?x_min=0&y_min=0&x_max=512&y_max=512&time_start=2024-06-01T00:00:00Z&time_end=2024-06-30T23:59:59Z&fmt=json"
```

地理窗口检索示例：

```bash
curl "http://localhost:8000/v1/cube/window-geo?bbox=116.30,39.85,116.55,40.00&crs=EPSG:4326&out_width=512&out_height=512&time_start=2024-06-01T00:00:00Z&time_end=2024-06-30T23:59:59Z&fmt=json"
```

地理窗口预览图示例：

```bash
curl "http://localhost:8000/v1/cube/window-geo-preview?bbox=116.30,39.85,116.55,40.00&crs=EPSG:4326&out_width=512&out_height=512&t_index=0&time_start=2024-06-01T00:00:00Z&time_end=2024-06-30T23:59:59Z" -o geo_window.png
```

## 测试

```bash
pytest -q
```
