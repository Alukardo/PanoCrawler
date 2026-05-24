# PanoCrawler

Google Street View 全景图采集、拼接与训练数据准备工具。项目重点是抓取空间连续、同 session 的 panorama sequence，并输出可审计的 `info.csv`、PNG 图像、训练配对数据和本地 WebGL 可视化。

## 功能概览

- **全景搜索** — 根据经纬度搜索附近可用的 Google Street View panorama。
- **瓦片下载与拼接** — 通过 Maps Tile API 下载 tile，拼接为完整 360° equirectangular panorama。
- **图像后处理** — 裁剪底部黑边、resize 到统一尺寸，并按 `panorama_orientation_mode` 选择姿态调整策略。
- **Sequence-Aware 抓取** — 按 `date` 聚合同一拍摄 session，沿 anchor heading 前后步进扩展连续帧序列。
- **空间连续性控制** — 使用 `sequence_max_step_distance` 限制相邻 step 的真实地表距离，避免跨街区/路口的错误相邻帧。
- **配额追踪** — 本地记录 Search / Session / Tile / Metadata 调用次数，达到 soft limit 时优雅停止。
- **训练数据生成** — 支持按距离、同 sequence、同 sequence 且距离过滤生成训练 pair。
- **WebGL 可视化** — 在 3D 地球上查看已下载搜索点及其关联 panoramas。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

或使用项目虚拟环境：

```bash
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 配置 Google API Key

在项目根目录创建 `.apikey`：

```dotenv
GOOGLE_API_KEY=你的Google_API_Key
```

> 不要把 `GOOGLE_API_KEY` 写入 `config.yaml`，它应当只保存在 `.apikey` 或环境变量中。

### 3. 运行爬虫

```bash
.venv/bin/python main.py
```

`main.py` 按 `config.yaml` 的 `crawl_mode` 运行。当前默认配置为 `random_search_sequence`，即同 session 分组 + heading 步进扩链的 sequence-aware 抓取。

## 配置说明

主要配置位于 `config.yaml`。

### 抓取模式

- **`crawl_mode`** — 可选 `random_search_sequence` / `random_incremental` / `fixed`。
- **`random_search_sequence`** — 当前默认模式；搜索随机地点，选择同 date 最大 session，并可沿道路扩展 sequence。
- **`random_incremental`** — 在多个全球区域随机采样，跳过已下载 pano，按需增量补充数据。
- **`fixed`** — 使用 `main.py` 中的 `locList` 抓取固定坐标。

### Sequence 参数

- **`sequence_crawl_target_new` / `sequence_crawl_max_searches`** — Sequence 模式新增目标与最大搜索次数。
- **`sequence_walk_enabled`** — 是否沿 anchor heading 继续步进扩链。
- **`sequence_walk_bidirectional`** — 是否同时沿 forward / backward 两个方向扩链。
- **`sequence_max_length`** — 单个 sequence 的最大长度。
- **`sequence_step_meters`** — 每次步进的搜索距离，单位为米。
- **`sequence_max_step_distance`** — 相邻 step 的真实地表距离上限；当前用于过滤远距离候选 pano。
- **`sequence_download_retries`** — 单个 walk step 的下载尝试次数；配额错误不会重试，会直接停止。

### 数据质量与输出

- **`skip_low_pano_search` / `min_panos_per_search`** — 搜索结果过少时跳过该搜索点。
- **`images_root` / `images_dir` / `metadata_path`** — 输出根目录、PNG 子目录和 `info.csv` 路径。
- **`output_size`** — 最终 panorama 输出尺寸。
- **`black_threshold`** — 黑边检测阈值。
- **`panorama_orientation_mode`** — Panorama 姿态调整模式：`none` 不调整，`heading` 只做 heading 水平环绕对齐，`full` 一次性组合 heading / pitch / roll 做球面重投影（实验）。

### 配额与缓存

- **`google_api_daily_quota` / `google_api_daily_soft_limit`** — 本地每日配额上限与软停止阈值。
- **`google_api_usage_path`** — 本地 API 使用计数文件。
- **`metadata_cache_path` / `metadata_cache_ttl_seconds`** — Metadata API 缓存文件与 TTL。

### 训练 pair 选择

- **`pair_selector_mode: all_within_distance`** — 仅按距离阈值跨 sequence 配对。
- **`pair_selector_mode: same_sequence`** — 只在同一 `search_point_id` 内配对。
- **`pair_selector_mode: same_sequence_and_distance`** — 同一 `search_point_id` 且通过距离阈值；当前默认，最严格。

## 下载 Pipeline

`panorama.download.get_panorama_stages()` 返回三个阶段图像：`raw`、`base`、`final`。

处理顺序如下：

1. **选择分辨率** — 根据 `zoom` / `output_size` 选择可用 tile 分辨率。
2. **下载 tile** — 通过 Maps Tile API 下载所需 tile。
3. **拼接 raw** — 将 tile 拼接成 raw equirectangular panorama。
4. **裁剪黑边** — 检测并裁剪底部黑边。
5. **统一尺寸** — resize 到 `output_size`。
6. **姿态调整** — 根据 `panorama_orientation_mode` 选择不调整、仅 heading 水平环绕对齐，或 heading / pitch / roll 一次性球面重投影。
7. **输出 final** — 主下载流程保存 `final` 图像。

`heading` 是历史低风险基线，可复现原 heading 对齐输出；当前实际行为以 `config.yaml` 的 `panorama_orientation_mode` 为准。`full` 模式会调用 `apply_metadata_orientation_adjustment()`，属于实验性选项，启用前建议先做真实样本对比。

## CSV Schema

`info.csv` 当前字段：

```text
pano_id, lat, lon, heading, pitch, roll, date, search_point, search_point_id, step_index
```

字段说明：

- **`pano_id`** — Google Street View panorama ID。
- **`lat` / `lon`** — pano 实际位置。
- **`heading` / `pitch` / `roll`** — Google 返回的姿态元数据。
- **`date`** — 拍摄年月；当前图像可能为空，历史图像通常有值。
- **`search_point`** — 发现该 pano 的搜索坐标，格式为 `[lat, lon]`。
- **`search_point_id`** — sequence 分组 ID；Sequence 模式下通常为 anchor pano ID。
- **`step_index`** — sequence 内物理步序。

`step_index` 约定：

- **`0`** — anchor cluster 成员，包含 anchor 及同搜索点同 date 的邻近 pano。
- **`+N`** — 沿 anchor heading 前进的第 N 步。
- **`-N`** — 沿 anchor heading + 180° 后退的第 N 步。
- **空值** — 旧数据或 `random_incremental` 数据。

旧 CSV 缺少 `search_point_id` 时，加载时会补 `"unknown"`，下次写入会升级到当前 schema。

## Sequence 诊断

使用 `integration.sequence_audit` 离线审计 `info.csv` 的 sequence 连续性：

```bash
.venv/bin/python -m integration.sequence_audit
.venv/bin/python -m integration.sequence_audit --gap-threshold-meters 12
.venv/bin/python -m integration.sequence_audit --json
```

默认读取 `config.yaml` 中配置的 `metadata_path`。如果要检查当前 `sequence_max_step_distance: 12.0` 的严格连续性，建议显式使用 `--gap-threshold-meters 12`。

## 可视化

从项目根目录启动静态服务器：

```bash
.venv/bin/python -m http.server 8765
```

浏览器打开：

```text
http://127.0.0.1:8765/Visualization/
```

可视化通过 `fetch()` 读取 `../runtime/info.csv` 与 `../config.yaml`。直接用 `file://` 打开会被浏览器跨源策略拦截。

当前地球上渲染搜索点聚合结果；点击搜索点后，右侧面板显示该搜索点关联的下载 panorama 列表。

## 训练数据生成

```bash
.venv/bin/python build_training_pairs.py
```

训练 pair 的筛选策略由 `pair_selector_mode` 控制。当前默认 `same_sequence_and_distance`，即只使用同 sequence 且距离足够近的 pair。

## 项目结构

```text
PanoCrawler/
├── main.py                       # 爬虫入口：搜索、下载和元数据写入
├── build_training_pairs.py       # 训练 pair 生成入口
├── config.yaml                   # 路径、抓取、下载、配额和训练配置
├── panorama/
│   ├── api.py                    # Google Street View Metadata / Static API
│   ├── config.py                 # YAML / .apikey 加载与路径解析
│   ├── download.py               # Maps Tile API 下载、tile 拼接和输出 pipeline
│   ├── geometry.py               # 欧拉角到旋转矩阵等几何工具
│   ├── meta_cache.py             # Metadata 调用结果落盘缓存
│   ├── panorama_transform.py     # 可配置 Panorama 图像变换，例如 heading 水平环绕对齐
│   ├── process_images.py         # 黑边检测与裁剪
│   ├── quality.py                # 图像质量指标计算
│   ├── quota.py                  # 本地 API 调用计数与 soft limit 拦截
│   └── search.py                 # Street View panorama 搜索与解析
├── integration/
│   ├── build_quality_dataset.py  # 质量评估数据集生成
│   ├── panoid_download.py        # 手动 pano_id 下载脚本
│   └── sequence_audit.py         # Sequence 完整性诊断 CLI
├── Visualization/                # 本地 WebGL 可视化
├── tests/test_panorama.py        # 单元测试
├── runtime/                      # 配额状态、缓存与本地软链
├── images/                       # 备用本地图片/元数据目录
└── .apikey                       # API Key，本地私密文件，不提交
```

## 测试

```bash
.venv/bin/python -m pytest -q
```

## Agent 使用说明

面向 AI coding agents 和外部自动化工具的安全操作说明见 [`AGENTS.md`](AGENTS.md)。其中包含 `panorama.panorama_transform` 的公共 API、外部导入方式、姿态模式、数据安全规则和常用命令。

## 依赖

- **`numpy`** — 图像数组处理和质量指标计算。
- **`Pillow`** — 图像读取、裁剪、拼接和保存。
- **`requests`** — HTTP 请求。
- **`pydantic`** — API 元数据模型。
- **`python-dotenv`** — 加载 `.apikey`。
- **`pyyaml`** — 读取 `config.yaml`。
- **`urllib3`** — requests adapter / retry 配置。
