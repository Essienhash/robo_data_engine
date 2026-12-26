# 版本说明 (CHANGELOG)

本文件记录 `robo_data_engine` 各版本的修改区域、变更摘要及验证基线，采用语义化版本号（`MAJOR.MINOR.PATCH`）进行管理，便于版本追踪与快捷回滚。

---

## [v0.9.1] - 2026-12-27

### 真实 LeRobot 数据集（`lerobot/pusht` 206 Episodes / 25,650 帧）实战适配与验证
- **MP4 容器审计兼容 FFmpeg 恒等编辑表（Identity `edts/elst`）** — `python/qa_pipeline/mp4_inspector.py`、`python/tests/test_lerobot_pipeline.py`
  - 真实 `lerobot/pusht` 全部 206 个 AV1 MP4 均携带 FFmpeg 默认生成的单条恒等编辑表（`entry_count=1, media_time=0, rate=1.0, seg_dur == video_dur`）。
  - 新增 `mvhd` timescale 与 `elst`（v0/v1）解析：严格验证为无延迟、无裁剪、1.0 倍速的单条恒等 `elst` 时放行并记录 `has_identity_elst=True`；多段、非零 `media_time`、非 1.0 倍速或裁剪时长的 `elst` 继续严格返回 `UNSUPPORTED`。补充恒等 vs 非恒等 `elst` 单元测试。
- **新增 PushT 2D 物理限位预设与大规模报告精简渲染** — `python/qa_pipeline/lerobot_audit.py`、`python/qa_pipeline/__init__.py`、`scripts/run_lerobot_audit.sh`、`.gitignore`
  - 新增 `default_pusht_2d_constraints()`（2D `[0, 512]` px 画布范围，`max_abs_rate=600 px/s`，`severe_abs_rate=1800 px/s`，`static_speed_eps=5.0 px/s`）与 `--preset none|6dof|pusht` 参数；`run_lerobot_audit.sh` 支持自动优先使用局部 `.venv/bin/python`（或 `PYTHON_BIN`）读取真实 `.parquet`；`.gitignore` 新增 `/.venv/`。
  - 当数据集超过 30 条 Episode 时，`report.md` 自动聚焦展示全部隔离/告警 Episode 及前 10 条清洁样本（全量明细完整保留在 `audit_manifest.json`）。

### 验证基线
- `ctest --test-dir build-tests --no-tests=error --output-on-failure`：**26/26 套件全部通过**。
- `python3`（零依赖）与 `.venv/bin/python`（含 `pyarrow 27.0.0`）全量单测：**73/73 项均全部通过**。
- 真实 `lerobot/pusht`（206 Episodes / 25,650 帧 / 206 个真实 Parquet + 206 个真实 AV1 MP4，全程耗时 ~3s）：
  - `mp4_OK = 206/206`（`container_only`，`has_identity_elst=True`）、`episodes_stats.jsonl` 交叉核验 `MATCHED = 206/206`、C++ `zoh_causality_verified = 206/206`（0 回退、0 丢帧、检出 `float32` 时间戳 `~1.5 µs` 量化尾数）。
  - `balanced` 策略：`passed_gate=True`，可用 Episode `205/206 (99.51%)`，可用帧 `25472/25650 (99.31%)`，25 条快速鼠标操作告警（`ACTION_RATE_SPIKE`），精准隔离含 3 次尖峰的 `Episode 116`（`SEVERE_ACTION_RATE_SPIKE`）→ `test-reports/lerobot-pusht-20261227-024907/report.md`。
  - `strict` 策略：`passed_gate=False`，可用 Episode `180/206 (87.38%)`，隔离全部 26 条含动作尖峰轨迹 → `test-reports/lerobot-pusht-20261227-024910/report.md`。
- `git diff --check`：通过。

## [v0.9.0] - 2026-12-27

### Phase 7 Step 2：LeRobot v2.0/v2.1 具身数据集适配、容器级 MP4 审计与两级训练准入流水线
- **C++ 核心时间质量与 D02 因果重采样桥接** — `include/adapters/lerobot_metrics.hpp`、`tools/lerobot_eval.cpp`、`tests/test_lerobot_metrics.cpp`
  - 实现严格单 Episode 隔离的 `evaluate_lerobot_episode`（流式 NDJSON 契约 `schema_version: 1`，零 `NaN`/`Inf` 输出）：复用 A01–A05 时间质量与滑窗丢帧率，在均匀 `fps` 目标网格上并行执行 **D01 线性插值**（`observation.state`）与 **D02 零阶保持 ZOH**（`action`）+ D05 最大间隔保护。
  - 实现 `verify_zoh_causality` 严格因果断言，验证 $j=\max\{i:t_i\le t_{\text{target}}\}$、首帧前 `INVALID_GAP`、超 `max_gap_ns` 拒绝陈旧保持、重复时间戳确定性取末值、非有限输入拦截及跨 Episode 零泄漏。
- **Python 零依赖 ISO-BMFF MP4 容器审计器** — `python/qa_pipeline/mp4_inspector.py`
  - 纯标准库实现非碎片化 MP4 容器级审计（报告显式标注 `container_only`，不宣称像素解码验证）：识别 `hdlr=vide` 视频轨（兼容多轨音视频），支持 32/64 位 box、`mdhd`（v0/v1）、`stts`/`stsz` 采样数交叉校验、`stsc`/`stco`/`co64` 与 `mdat` 偏移边界校验及 `ctts` 识别；对 `moof`/`mvex` 碎片化 MP4、`elst` 与 `stz2` 显式返回 `UNSUPPORTED`，同时输出 $|T_{\text{video}} - L/\text{fps}|$、`L/fps`、`(L-1)/fps` 与表格时间跨度。
- **LeRobot v2.0/v2.1 加载器与分级准入审计引擎** — `python/qa_pipeline/lerobot_loader.py`、`python/qa_pipeline/lerobot_audit.py`、`python/qa_pipeline/__init__.py`
  - 正式支持 LeRobot v2.1/v2.0 元数据校验（拒绝 v3.0 并给出明确说明、模板路径防目录逃逸校验、区分 `recorded_timestamp` 与 `logical_frame_index`、区分 `episodes_stats.jsonl` 与 v2.0 全局 `stats.json`）；支持纯标准库 `.jsonl`/`.csv` 中间格式及可选 `pyarrow` 真实 `.parquet` 读取。
  - 实现逐维 `ChannelConstraint`（E07 物理限位、E08 非有限拦截、E09 变化率支持角度环绕 `angle_wrap` 与离散夹爪 `is_discrete` 并区分普通尖峰与严重/持续尖峰）、原始 Episode 统计与 `episodes_stats.jsonl` 交叉核验、基于状态速度的静止占比拆解（首/尾/内部/总占比）以及 F01–F05 有效片段提取。
  - 实现 `balanced`（默认）/ `strict` / `custom` 三种准入策略与两级准入（Episode 级白名单/隔离清单 + Dataset 级可用 Episode 比例与可用帧比例双口径门禁），输出 `audit_manifest.json` 与 `report.md`。
- **离线回归夹具、测试、脚本与 CI** — `tests/fixtures/lerobot_mini/`、`python/tests/test_lerobot_pipeline.py`、`scripts/run_lerobot_audit.sh`、`CMakeLists.txt`、`.github/workflows/ci.yml`、`README.md`
  - 新增 4-Episode LeRobot v2.1 离线夹具（`ep0` 正常、`ep1` 动作尖峰+100ms 断流+尾部发呆、`ep2` NaN+超限+MP4 帧数错位、`ep3` 时间回退+统计漂移），注册 CTest `lerobot.metrics` 与 `lerobot.pipeline`（总计 26 个 CTest 套件）及 6 组 Python 单元测试（总计 73 项 Python 测试）。

### 验证基线
- `ctest --test-dir build-tests --no-tests=error --output-on-failure`：**26/26 套件全部通过**（`0.61s`）。
- `ROBO_REQUIRE_HARNESS=1 python3 -m unittest discover -s python/tests -v`：**73/73 测试全部通过**（`0.176s`）。
- `./scripts/run_lerobot_audit.sh --mini`（`balanced`）：**通过**（`passed_gate=True`，`accepted=[0, 1]`，`quarantined=[2, 3]`，可用帧 `59.4%`，报告：`test-reports/lerobot-lerobot_mini-20261227-014802/report.md`）。
- `./scripts/run_lerobot_audit.sh --mini --policy strict`：**通过**（`passed_gate=False`，`accepted=[0]`，`quarantined=[1, 2, 3]`，报告：`test-reports/lerobot-lerobot_mini-20261227-014803/report.md`）。
- `git diff --check`：通过。

## [v0.8.1] - 2026-12-27

### EuRoC 真实数据集复盘优化：B07 并列最小时间戳修复、全序列均匀视觉抽检与带噪时钟扰动实验
- **B07 `GreedyMinSpan` 多路并列最小时间戳修复与双目标对拍** — `include/sync/multi_stream_matcher.hpp`、`tools/euroc_eval.cpp`、`tests/test_multi_stream.cpp`
  - 修复 `MultiStreamSpanMatcher::match` 在 `M >= 3` 路流中多路并列处于 `min_ts` 时，单次仅推进一路导致 `next_span == best_span` 提前退出、滞留在高跨度平台的问题；改为同步推进全部并列最早流（并在右端点不变的重复时间戳场景继续向内收缩），新增 3 路并列 `min_ts` 回归测试。
  - `euroc_eval` 在保留 `b07_strict`（`StrictAllAdvance+MaxCardinality`）覆盖上界的同时，新增 `b07_greedy_min_span`（`StrictAllAdvance+GreedyMinSpan`）指标导出与 Markdown 双行展示；在真实 `MH_01_easy` 上保持同等覆盖率 `3638/3682 (98.80%)`，跨度由 `mean=7.5000 ms / P99=9.9999 ms` 还原至真实亚微秒级 `mean=0.000051 ms / P99=0.000256 ms`。
- **全序列等距均匀视觉抽检** — `python/qa_pipeline/euroc_eval_runner.py`、`python/tests/test_euroc_pipeline.py`
  - 修复 `audit_euroc_camera_frames` 在 `len(range(0, total, image_stride)) > max_images` 时提前 `break` 仅检查前段轨迹的盲区；改为覆盖全序列 `[candidates[0]..candidates[-1]]` 的等距均匀抽样，并在 Markdown 报告中显式标注抽检帧区间。
  - 在真实 `MH_01_easy`（`100/3682` 帧，区间 `[0..3680]`）中实测检出中段欠曝帧 `[1710]`，联动 F05/F01/F03 自动将主飞行 Episode 切分为 `[919, 1710)` 与 `[1711, 2337)`（`state_end|segment_cut`）。
- **C01–C03 实验 B 新增带测量噪声对照** — `include/adapters/euroc_metrics.hpp`、`tools/euroc_eval.cpp`、`tests/test_euroc_loader.cpp`
  - `run_clock_perturbation_experiment` 新增可选高斯测量噪声参数 `noise_std_ms`（校验有限且非负）与固定种子 `noise_seed`，新增 `joint_noisy_0p2ms`（`σ=0.2 ms`）对照实验及 Markdown 表格 `噪声 σ (ms)` 列；在 `MH_01_easy` 上独立 30% 外推验证集 RMSE 收敛至 `0.201900 ms`（偏移误差 `0.001072 ms`，漂移误差 `0.003293 ppm`）。

### 验证基线
- `ctest --test-dir build-tests --no-tests=error --output-on-failure`：**24/24 套件全部通过**（`0.59s`）。
- `ROBO_REQUIRE_HARNESS=1 python3 -m unittest discover -s python/tests -v`：**67/67 测试全部通过**（`0.098s`）。
- `./scripts/run_euroc_eval.sh --mini`：**通过**（报告：`test-reports/euroc-euroc_mini-20261227-001745/report.md`）。
- `./scripts/run_euroc_eval.sh --mav0 data/euroc/V1_01_easy/mav0 --sequence MH_01_easy --image-stride 10 --max-images 100`：**通过**（B03 加速比 `1037.75×`，`GreedyMinSpan` P99 `0.000256 ms`，检出中段欠曝帧 `[1710]`，输出 8 段运动 Episode；报告：`test-reports/euroc-MH_01_easy-20261227-001730/report.md`）。
- `git diff --check`：通过。

## [v0.8.0] - 2026-12-26

### Phase 7 Step 1：EuRoC MAV 公开数据集实战适配与全链路评测流水线
- **C++ ETH ASL 解析器与指标库** — `include/adapters/euroc_loader.hpp`、`include/adapters/euroc_metrics.hpp`、`tools/euroc_eval.cpp`
  - 实现按表头识别字段的零依赖 ASL CSV 解析器（`cam0` / 可选 `cam1` / `imu0` / 自动识别 `state_groundtruth_estimate0`、`vicon0`、`leica0`），时间戳直接解析为 `int64_t`（禁止经 `double` 中转），严格校验列数、CRLF、科学计数法、有限值与单位四元数。
  - 实现 A01–A06 时间质量（明确 RMS 相对标称周期偏差口径、保留 A06 恢复前后统计与 A05 峰值滑窗丢帧率）；B01/B02/B03 公平吞吐对拍（输出一致校验 + 多次中位耗时与加速比）；B05 半开区间 `[t_i, t_i+1)` 帧间 IMU 窗；B06 双目匹配；B07 严格覆盖率（`StrictAllAdvance + MaxCardinality`）与相机锚定/GT 插值覆盖率分开统计。
  - 实现 C01–C03 **实验 A**（原始时间戳配对趋势，显式标注非硬件漂移）与 **实验 B**（可控正/负/零偏移与漂移注入，局部时间锚点 `t0`，70% 校准集拟合 + 30% 独立外推验证集残差）。
  - 实现 D01/D04 **双折留一位姿插值一致性实验**（Fold A 偶→奇、Fold B 奇→偶，仅统计左右均有有效邻居的样本，输出欧氏位置误差 mm 与测地线姿态误差 deg 的 mean/P50/P95/P99/max/RMSE 及 D05 拒绝数）。
  - 导出严格遵循 `schema_version: 1` 的 `pipeline.json`（IMU 六轴按轴拆分、附带 `camera_filenames` 与 `gt_velocities`）及独立专项 `metrics.json`。
- **Python 零依赖 PNG 解码、F03 速度迟滞适配与报告生成器** — `python/qa_pipeline/euroc_png.py`、`python/qa_pipeline/euroc_eval_runner.py`、`python/qa_pipeline/pipeline_runner.py`、`python/qa_pipeline/__init__.py`
  - 实现纯标准库 8-bit 非隔行灰度 PNG 解码器（支持签名、IHDR、多 IDAT 拼接、CRC32、有界 zlib 解压防炸弹、Filter 0–4、IEND，遇到非灰度/高位深/隔行/损坏 CRC/超尺寸严格抛 `ValueError`）。
  - `PipelineConfig` 新增向后兼容的按模态量程 `modality_ranges` 与流式预计算视觉缺陷入口；`euroc_eval_runner.py` 实现 GT 3D 线速度迟滞状态机（`velocities_to_motion_states` 复用 F03 状态机，产出“运动 Episode”）、抽帧视觉质检覆盖率统计（显式区分未评估帧）、IMU 六轴独立诊断表及 Markdown 评测报告渲染。
- **离线微缩夹具、测试、脚本与忽略规则** — `tests/fixtures/euroc_mini/mav0/`、`tests/test_euroc_loader.cpp`、`python/tests/test_euroc_pipeline.py`、`scripts/run_euroc_eval.sh`、`CMakeLists.txt`、`.github/workflows/ci.yml`、`.gitignore`、`README.md`
  - 新增严格遵循 ETH ASL 格式的 `euroc_mini` 离线回归夹具（51 帧双目 + 500 帧 IMU 含 1 帧已知丢包 + 461 帧 GT 含首尾缺口与平滑运动曲线 + 51 张覆盖 Filter 0–4 的 16×16 灰度 PNG），`.gitignore` 采用根锚定 `/data/` 与 `/datasets/` 防止误忽略夹具图像。
  - 新增 CTest `euroc.loader` 与 `euroc.pipeline`（总计 24 个 CTest 套件）及 5 组 Python EuRoC 单元测试（总计 66 项 Python 测试），新增一键评测脚本 `scripts/run_euroc_eval.sh`。

### 验证基线
- `./scripts/run_euroc_eval.sh --mini`：**通过**（`passed_gate=True`，`checked_imgs=6/51`，`episodes=1`，报告：`test-reports/euroc-euroc_mini-20261226-230443/report.md`）。
- `ctest --test-dir build-tests --no-tests=error --output-on-failure`：**24/24 套件全部通过**（`0.44s`）。
- `python3 -m unittest discover -s python/tests -v`（`ROBO_REQUIRE_HARNESS=1`）：**66/66 测试全部通过**（`0.095s`）。
- `git diff --check`：通过。

## [v0.7.1] - 2026-12-26

### 全链路评审修复：Episode 硬切断对齐、同步元数据准入、CMake 严格门禁与 L3 模块补全
- **F03 Episode 与有效片段 / 准入门槛严格对齐** — `python/qa_pipeline/pipeline_runner.py`
  - 新增 `_intersect_episodes_with_valid_segments`，将原始 F03 状态机边界与 F01 `valid_segments` 求交并裁剪无效端点，确保 Episode 绝不跨越硬切断或输出完全落于缺口内的无效段；桥接模式下 `min_episode_frames` 严格统计**有效帧数**而非索引跨度。
  - `passed_gate == False` 时强制输出 `episodes = []`，同时在 `PipelineReport` 末尾保留 `raw_episodes` 与 `sync_gate_passed` 供诊断。
- **JSON 元数据契约校验、同步门禁与配置解耦** — `python/qa_pipeline/pipeline_runner.py`
  - 彻底移除 `run_episode_pipeline` 对 `payload["expected"]` 的依赖；`PipelineConfig` 新增 `required_modalities`、`min_episode_frames`、`min_sync_match_rate`（`None` 关闭）、`min_multi_stream_groups`（`None` 关闭），显式入参 `required_modalities` 优先于配置，两者均为 `None` 时不施加额外必需模态限制。
  - `schema_version: 1` 强制校验 `qa`、`calibration`、`sync` 的字段完整性、类型与值域（拒绝 `bool` 冒充整数、`NaN`/`Inf`、负计数、`slope <= 0` 及越界比例），并将 `sync_gate_passed` 纳入最终 `passed_gate`。
- **C++ Harness 补齐 A05 & B01/B02/B05/B06 真实调用与统一 B07 覆盖率口径** — `tests/integration/pipeline_harness.cpp`
  - 统一 `sync.match_rate = multi_stream_groups / target_timestamps_ns.size()`（全部 12 个场景基于真实 B07 输出，补齐 T05 与 COMBO 的真实多路匹配数）。
  - 真实接入并断言 **A05 `SlidingWindowStats`**（基于真实相邻间隔生成丢帧标记，T05 在 300 ms 断流仍在 50 帧窗口内时断言 `local_drop_rate > 0` 且恢复后归 `0`）、**B01/B02/B03 三者精确一致性**（T01/T02）、**B05 `TimeWindowMatcher`**（T01 邻域与 T05 断流空窗）及 **B06 `OneToOneBatchMatcher`**（T01 与 T07 校准前后）。
- **CMake 3.17 与防静默空测试保护** — `CMakeLists.txt`、`scripts/run_pipeline_validation.sh`、`.github/workflows/ci.yml`
  - 将最低 CMake 版本提升至 `3.17`（匹配 `--no-tests=error`）；新增 `ROBO_REQUIRE_PYTHON_TESTS`（默认 `ON`）在缺失 Python3 时于配置期直接失败；脚本与 CI 全部 `ctest` 命令追加 `--no-tests=error`。
- **L4 与契约回归测试扩展** — `python/tests/test_pipeline_e2e.py`、`tests/integration/VALIDATION_MATRIX.md`、`README.md`
  - 新增通用不变量 `_assert_episode_segment_consistency` 覆盖全部 12 个 L4 场景，并补齐缺口内 Episode 丢弃、桥接片段按有效帧过滤、`required_modalities` 优先级、`expected` 删除/篡改无关性、同步门槛等号边界与非法元数据校验等回归测试。

### 验证基线
- `./scripts/run_pipeline_validation.sh`：**全部通过**（报告：`test-reports/pipeline-validation-20261226-224052.md`）。
- `ctest --test-dir build-tests --no-tests=error --output-on-failure`：**22/22 套件全部通过**（`0.29s`，L3 共 62 项量化断言全部通过）。
- `python3 -m unittest discover -s python/tests -v`（`ROBO_REQUIRE_HARNESS=1`）：**61/61 测试全部通过**（`0.081s`）。
- 负路径验证：`ROBO_REQUIRE_PYTHON_TESTS=ON` 禁 Python 配置失败通过；空 L4 下 `ctest -L L4 --no-tests=error` 非零退出通过。
- `git diff --check`：通过。

## [v0.7.0] - 2026-12-26

### 全链路流水线串联、T01–T11 + COMBO 故障注入与 L1–L4 四级验证
- **C++ 跨平台故障注入器与全链路 Harness** — `tests/integration/fault_injection.hpp`、`tests/integration/pipeline_harness.cpp`
  - 自实现跨平台确定性 `SplitMix64` 随机数发生器（消除 libstdc++ / libc++ 分布差异），覆盖 **T01–T11** 全部单故障场景及 **COMBO** 多故障组合场景（同时注入 T02+T04+T05+T08+T09）。
  - 串联 `A01–A06 → C01–C03 → D01–D05 → B01–B07`，在 `--check` 模式下执行 50 项 L3 量化断言，并在 `--out DIR` 模式下导出 `schema_version: 1` 的 JSON 数据契约。
- **Python 端到端流水线执行器与 L4 验收套件** — `python/qa_pipeline/pipeline_runner.py`、`python/qa_pipeline/__init__.py`、`python/tests/test_pipeline_e2e.py`
  - 新增纯函数 `run_episode_pipeline(payload, config) -> PipelineReport`，严格校验 `schema_version: 1` 契约并依次执行 `E08/E07/E06 → F06/F07 → F05(require_unique_source) → F04(required_modalities) → F02/F01 → F03`。
  - 新增 `TestPipelineJsonContract`（无 C++ 依赖的 JSON 契约校验）与 `TestPipelineL4EndToEnd`（覆盖 T01–T11 + COMBO 12 组端到端测试；默认找不到二进制时跳过，CI/CTest 下通过 `ROBO_REQUIRE_HARNESS=1` 强制失败防静默跳过）。
- **CMake L1–L4 / T01–T11 标签、一键脚本与 CI** — `CMakeLists.txt`、`scripts/run_pipeline_validation.sh`、`.github/workflows/ci.yml`
  - 为原有 9 个单元测试补充 `L1;L2` 标签，新增 12 个 `pipeline.L3.*` 与 1 个 `pipeline.L4.e2e` CTest 目标（共 22 个 CTest 套件），支持按级别（`-L L1`..`-L L4`）与故障编号（`-L T05`）灵活筛选。
  - 新增 `scripts/run_pipeline_validation.sh` 一键构建、执行四级验证并生成 `test-reports/pipeline-validation-*.md` 矩阵报告；同步更新 GitHub Actions CI 工作流。
- **验证矩阵与首页导航** — `tests/integration/VALIDATION_MATRIX.md`、`README.md`
  - 新增全链路验证矩阵与 JSON 契约文档，并更新 `README.md` 快速验证命令与文档导航。

### 验证基线
- `./scripts/run_pipeline_validation.sh`：**全部通过**（报告：`test-reports/pipeline-validation-20261226-222407.md`）。
- `ctest --test-dir build-tests --output-on-failure`：**22/22 套件全部通过**（`0.32s`，含 L1/L2 9 套件 + L3 12 套件 + L4 1 套件）。
- `python3 -m unittest discover -s python/tests -v`（`ROBO_REQUIRE_HARNESS=1`）：**57/57 测试全部通过**（`0.075s`）。
- `git diff --check`：通过。

## [v0.6.0] - 2026-12-25

### Phase 5 Step 2：Episode 边界与图像质量分析（F03 / F06 / F07）
- **F03 Episode 切分** — `python/qa_pipeline/episode_builder.py`
  - 实现状态机与关节速度回退模式，支持连续静止帧阈值、可选尾部静止修剪、最小帧数过滤和连续 Episode 编号。
  - 校验时间戳、状态、关节维度及有限 IEEE 754 `float64` 数值；状态模式优先，速度模式使用关节速度的无穷范数。
- **F06 图像模糊检测** — 同上
  - 使用内部像素的 4 邻域 Laplacian 总体方差；常规尺度直接计算中心化方差避免“先开方再平方”引入舍入误差，阈值邻域、溢出或极小方差下溢时自动回退精确有理数 `Fraction` 比较与转换；方差本身超出浮点范围时抛出 `OverflowError`。
- **F07 曝光检测** — 同上
  - 输出灰度均值、暗/亮像素比例及欠曝、过曝标记，支持两种标记同时成立；常量图像直接精确短路返回像素值，常规图像保持 `math.fsum` 快速路径，均值溢出或落入阈值邻域时回退精确 `Fraction` 交叉比较与单次舍入均值。
- **测试与文档** — `python/tests/test_episode_boundaries_and_images.py`、`python/tests/test_episode_builder.py`、`README.md`
  - 替换占位测试，覆盖状态转换、静止裁剪、输入校验、Laplacian 精确参考对拍、阈值等号临界、次正规下溢、常量图（`0.1`/`0.7`）及近边界非恒定均值精确判定。

### 验证基线
- `python3 -m unittest discover -s python/tests -v`：**43/43 通过**（`0.026s`）。
- `ctest --test-dir build-tests --output-on-failure`：**9/9 通过**（`0.27s`）。
- `git diff --check`：通过。

## [v0.5.5] - 2026-12-25

### 异常路径消除超大整数字符串转换限制
- **安全错误信息格式化** — `python/qa_pipeline/episode_builder.py`
  - 修复 `_apply_index_flag`（越界索引）、`_validate_timestamps_ns`（时间戳回退）与 `generate_frame_quality_flags`（非 `str` 或非法来源标签）在错误消息中直接格式化任意大整数（如 `10**10000`）导致触发 Python `int_max_str_digits` 报错并丢失字段名/下标的问题；现统一仅输出字段名、元素下标与类型/长度信息。
- **回归测试** — `python/tests/test_episode_builder.py`
  - 新增 `test_v055_error_messages_avoid_huge_int_formatting`，验证 `10**10000` 在索引越界、时间戳回退与非法 `source_qualities` 三条异常路径下均准确保留字段名与下标，且不触发 `Exceeds the limit`。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**32/32 测试全部通过**（`0.019s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.27s`）。
- 执行 `git diff --check`：通过。

## [v0.5.4] - 2026-12-25

### F05 来源唯一性、原始整数解析与 F04 必需模态准入校验
- **F05 来源唯一性过滤（`require_unique_source`）** — `python/qa_pipeline/episode_builder.py`
  - `flags_to_valid_mask` 末尾新增可选参数 `require_unique_source: bool = False`，采用过滤返回 `False` 语义：来源位恰好为 1 才继续检查拒绝掩码，0 或 ≥2 个来源位均判 `False`（使用跨 Python 3.x 可移植的 `source_bits != 0 and (source_bits & (source_bits - 1)) == 0`，不依赖 `bit_count()`）；始终优先校验未知质量位，避免隐藏非法位掩码。
- **F05 外部原始整数安全解析** — `python/qa_pipeline/episode_builder.py`、`python/qa_pipeline/__init__.py`
  - 新增并导出 `parse_frame_quality_flag` 与 `parse_frame_quality_flags`，在构造 `FrameQualityFlag` 前校验输入为内置 `int`（`type(raw) is int`）、非负且仅包含已定义位（拦截 `-255`、`-1`、`256`、`10**10000` 及 `int` 子类）；异常消息仅报告 `bit_length` 而不直接格式化超大整数，批量解析异常包含元素下标。
- **F04 必需模态校验（`required_modalities`）** — `python/qa_pipeline/episode_builder.py`
  - `MultimodalCompletenessReport` 末尾新增默认字段 `missing_required_modalities: List[str] = field(default_factory=list)`，兼容旧式位置参数构造；
  - `compute_multimodal_completeness` 新增可选参数 `required_modalities: Optional[Sequence[str]] = None`，按原字符串精确匹配并保序去重，`failed_modalities` 先保留完整率不达标的已有模态、再追加缺失的必需模态，缺失时 `passed_gate = False`。
- **单元测试** — `python/tests/test_episode_builder.py`
  - 新增 3 个独立测试方法：`test_v054_f05_require_unique_source`、`test_v054_f05_parse_raw_quality_flags`、`test_v054_f04_required_modalities`，完整覆盖真值表、未知位优先报错、超大整数 `10**10000`、批量下标提示、缺失与不达标组合及旧式报告构造兼容性。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**31/31 测试全部通过**（`0.020s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.37s`）。
- 执行 `git diff --check`：通过。

## [v0.5.3] - 2026-12-25

### F01 / F02 / F04 / F05 对抗式边界测试与输入契约加固
- **严格有序序列校验（`_require_sequence`）** — `python/qa_pipeline/episode_builder.py`
  - 对 `valid_mask`、`timestamps_ns`、`flags`、`source_qualities` 及各索引列表统一校验为有序 `Sequence` 并拒绝 `str` / `bytes` / `bytearray` / `memoryview` / `set` / `dict`，消除空字符串、无序集合或字典键被静默接受的风险。
- **拒绝 `Enum` / `IntFlag` 伪装整数或浮点门槛** — `python/qa_pipeline/episode_builder.py`
  - `_require_int` 与 `_validate_rate_threshold` 显式排除 `Enum` 子类（如 `FrameQualityFlag.RAW`），防止位掩码值被误当作帧数、时间戳或完整率门槛；同时将 `-0.0` 门槛规范化为 `0.0`。
- **F04 映射类型与空白模态名校验** — `python/qa_pipeline/episode_builder.py`
  - `compute_multimodal_completeness` 校验 `modality_masks` 必须为非空 `Mapping`（不再抛出 `AttributeError`），并拒绝仅含空白字符的模态名（如 `"   "`）。
- **对抗式边界单测** — `python/tests/test_episode_builder.py`
  - 新增 `test_v053_adversarial_boundary_checks`，覆盖 22 组非法容器/枚举/越界浮点拦截、`tuple`/`range` 只读序列兼容、`INT64_MIN..INT64_MAX` 全跨度无溢出、重复时间戳 `0ns` 跨度、`max_gap_ns`/`max_gap_frames` 双阈值 OR 硬切断以及 F04 返回结果隔离性。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**28/28 测试全部通过**（`0.019s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.28s`）。
- 执行 `git diff --check`：通过。

## [v0.5.2] - 2026-12-25

### F04 联合有效帧准入、极大整数阈值校验与 F05 来源显式校验
- **F04 零联合有效帧拒入** — `python/qa_pipeline/episode_builder.py`
  - 明确训练准入门槛语义：`compute_multimodal_completeness` 要求 `total_frames > 0` 且 `joint_valid_frames > 0`，杜绝各单模态分别达标但无共同对齐帧（`joint_valid_frames == 0`）时 `passed_gate` 返回 `True`。
- **F04 极大整数阈值异常类型统一** — `python/qa_pipeline/episode_builder.py`
  - `_validate_rate_threshold` 在转换 `float` 前先对 `int` 做 `[0, 1]` 范围校验，传入 `10**400` / `-(10**400)` 时统一抛出 `ValueError`（不再抛出 `OverflowError`）。
- **F05 显式来源校验策略** — `python/qa_pipeline/episode_builder.py`、`python/qa_pipeline/__init__.py`
  - 导出 `SOURCE_QUALITY_MASK`（`RAW | INTERPOLATED | ZOH`），并为 `flags_to_valid_mask` 增加向后兼容的可选参数 `require_source: bool = False`；启用 `require_source=True` 时拒绝未标注来源的 `FrameQualityFlag.NONE` 帧。
- **回归测试** — `python/tests/test_episode_builder.py`
  - 新增 `test_v052_review_regressions`，覆盖互斥模态零联合帧拒入、`10**400` / `-(10**400)` 抛 `ValueError` 及 `require_source=True/False` 行为。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**27/27 测试全部通过**（`0.019s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.29s`）。
- 执行 `git diff --check`：通过。

## [v0.5.1] - 2026-12-25

### F01 / F04 / F05 代码评审修复
- **F04 空数据准入保护** — `python/qa_pipeline/episode_builder.py`
  - 修复 `compute_multimodal_completeness` 在 `total_frames == 0` 且未配置门槛或门槛为 `0.0` 时 `passed_gate` 返回 `True` 的问题；空序列现在无条件判定 `passed_gate = False`。
- **F01 短缺口桥接上限保护** — `python/qa_pipeline/episode_builder.py`
  - 在 `extract_valid_segments` 中要求启用 `bridge_short_gaps=True` 时必须至少提供 `max_gap_ns` 或 `max_gap_frames`，否则抛出 `ValueError`，防止意外桥接任意长度的缺失区间。
- **F05 未知质量位严格校验** — `python/qa_pipeline/episode_builder.py`、`python/qa_pipeline/__init__.py`
  - 导出 `ALL_KNOWN_QUALITY_MASK`，在 `flags_to_valid_mask` 中对 `flags` 元素与 `reject_mask` 校验未知质量位（如 `FrameQualityFlag(256)`），发现未定义位时抛出 `ValueError`。
- **回归测试** — `python/tests/test_episode_builder.py`
  - 新增 `test_v051_review_regressions`，覆盖 F04 默认/零门槛空序列拒入、F01 无上限桥接抛异常与带 `max_gap_frames` 正常切段、F05 未知位拦截与合法补集掩码验证。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**26/26 测试全部通过**（`0.018s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.27s`）。
- 执行 `git diff --check`：通过。

## [v0.5.0] - 2026-12-25

### 第五阶段 Step 1：有效数据片段提取与多模态质量评估（F01–F05 P0 实现 + F03/F06/F07 P1 预留）
- **新增模块** — `python/qa_pipeline/episode_builder.py`、`python/qa_pipeline/__init__.py`
  - **F05 逐帧数据质量标签**：定义可组合位掩码 `FrameQualityFlag(IntFlag)`（`RAW` / `INTERPOLATED` / `ZOH` / `MISSING` / `OUTLIER` / `NON_FINITE` / `BLURRY` / `BAD_EXPOSURE`）与预置掩码 `FATAL_QUALITY_MASK` / `STRICT_REJECT_MASK`；实现 `generate_frame_quality_flags`（严格校验 C++ `ResampleQuality` 映射，未知值抛 `ValueError`，`INVALID_GAP` 自动叠加 `MISSING`）与 `flags_to_valid_mask`。
  - **F02 连续缺失区间检测**：实现 `detect_missing_segments` 与 `MissingSegment`，按物理采集语义区分中间缺失段（邻帧跨度 `ts[end_idx] - ts[start_idx - 1]`）与首尾边界缺失段（段内跨度 `ts[end_idx - 1] - ts[start_idx]`），支持 `max_gap_ns` / `max_gap_frames` 严格大于阈值触发 `is_hard_cut`。
  - **F01 连续有效区间提取**：实现 `extract_valid_segments` 与 `ValidSegment`（段内时长统一定义为 `ts[end_idx - 1] - ts[start_idx]`），支持严格切分与 `bridge_short_gaps=True` 仅在 F02 硬切断处切分（自动裁剪段首尾无效帧），并提供 `min_frames` / `min_duration_ns` 碎片过滤。
  - **F04 多模态完整率计算**：实现 `compute_multimodal_completeness`、`ModalityCompleteness` 与 `MultimodalCompletenessReport`，输出各模态及联合对齐完整率、准入门槛 `passed_gate` 与 `failed_modalities`。
  - **P1 预留接口（F03 / F06 / F07）**：预留 `EpisodeState`、`EpisodeSlice`、`ImageBlurReport`、`ImageExposureReport` 数据结构及 `detect_episode_boundaries`、`compute_laplacian_variance`、`analyze_exposure` 函数签名占位。
- **单元测试** — `python/tests/test_episode_builder.py`
  - 新增 12 组单元测试，覆盖 F05 映射与位掩码校验、F02 中间邻帧跨度与首尾退化/阈值边界、F01 严格/桥接切分与碎片过滤、F04 五模态准入门槛、Phase 4（E06/E07/E08）+ Phase 5（F05/F04/F02/F01）端到端闭环以及 P1 占位接口验证。
- **文档同步** — `README.md`
  - 补充第 4 节 `episode_builder.py`（F01–F05 及 P1 预留接口）说明。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**25/25 测试全部通过**（`0.018s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.27s`）。
- 执行 `git diff --check`：通过。

## [v0.4.6] - 2026-12-25

### E04 Z-score 分数开方前下溢修复
- **预计算 `math.isqrt` 缩放分母** — `python/qa_pipeline/stats_and_anomaly.py`
  - 将 `score = math.sqrt(_int_ratio_to_float(d_sq, v_sum))` 替换为循环外预计算 `isqrt_v = math.isqrt(v_sum << 108)` 与循环内 `_int_ratio_to_float(abs_d << 54, isqrt_v)`，彻底消除平方比值在开方前下溢为 `0.0`（或溢出为 `inf`）的问题。
- **回归测试** — `python/tests/test_stats_and_anomaly.py`
  - 新增 `[1.0, -1.0, 1e-200, 0.0]`（`threshold=1e-201`）用例，以相对误差 `rel_tol=1e-12` 校验索引 `2` 与 `3` 的非零分数。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**13/13 测试全部通过**（`0.017s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.28s`）。
- 执行 `git diff --check`：通过。

## [v0.4.5] - 2026-12-25

### E04 Z-score 精确整数分类与废弃辅助函数清理
- **E04 `detect_anomalies_zscore` 精确整数单元分类** — `python/qa_pipeline/stats_and_anomaly.py`
  - 复用 `_float_to_units` 与 `_int_ratio_to_float`，以整数形式计算 $S = \sum u_i$、$V = n \sum u_i^2 - S^2$ 与 $d_i = n u_i - S$，并用交叉乘法 $d_i^2 q^2 > p^2 V$ 完成严格无舍入误差分类（`scores` 继续输出浮点近似值，非有限样本保持原索引并返回 `NaN` 分数）。
- **清理废弃辅助函数** — `python/qa_pipeline/stats_and_anomaly.py`
  - 确认全仓库无调用后删除 `_abs_diff_frexp` 与 `_safe_ldexp`，保留仍由 E01 使用的 `_anchored_scaled_deviations`。
- **回归测试与性能验证** — `python/tests/test_stats_and_anomaly.py`
  - 新增 `test_v045_e04_exact_integer_zscore_and_permutation_invariance`，覆盖整数阈值边界、恒定序列、相邻浮点数、次正规数、极端跨度、非有限值、40 组 `Fraction` 随机对拍及排列不变性。
  - 实测性能（macOS Python 3.15）：$N=10^3$ `3.90 ms`（`3.90 us/sample`）、$N=10^4$ `36.14 ms`（`3.61 us/sample`）、$N=10^5$ `379.14 ms`（`3.79 us/sample`）。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**13/13 测试全部通过**（`0.018s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.32s`）。
- 执行 `git diff --check`：通过，无格式问题。

## [v0.4.4] - 2026-12-25

### E05/E06 精确整数单元判定与 E11 精确舍入/阶跃比较
- **提取公共精确二进制表示** — `python/qa_pipeline/stats_and_anomaly.py`
  - 抽取 `_float_to_units`（$x = u \cdot 2^{-1074}$）与 `_int_ratio_to_float` 供 E05、E06、E10、E11 共用。
- **E05 IQR & E06 MAD 全 `float64` 精确分类** — `python/qa_pipeline/stats_and_anomaly.py`
  - E05 直接在整数单元下计算 $4 Q_1$、$4 Q_3$ 与 $4 \cdot \text{IQR}$，并与 `Fraction.from_float(k)` 交叉相乘判定，消除 `[a, b, b, b]`（$a=1.0, b=\text{nextafter}(a, 2.0)$）分位数舍入导致的 $\text{IQR} = 0$ 误报。
  - E06 直接计算 $2 \cdot \text{median}$，并通过 $O(N)$ 双向外扩归并求 $4 \cdot \text{MAD}$（免去二次排序），与精确常数及阈值交叉相乘判定，消除 `[a, a, b, b]` 中位数提前舍入导致的误报。
- **E11 EMA 精确模式与阶跃延迟精确比较** — `python/qa_pipeline/stats_and_anomaly.py`
  - `ema_filter(..., exact=False)` 新增 `exact=True` 模式，单步使用 `Fraction.from_float` 精确加权并单次舍入回 `float`（修复 `[s, 2*s]` 次正规数舍入偏差）。
  - `estimate_step_response_lag` 在阶跃区间内部改用整数单元交叉乘法精确判定进度 `>= fraction`。
- **T01–T12 回归测试与 $10^3$–$10^5$ 性能基线** — `python/tests/test_stats_and_anomaly.py`
  - 补充 T01–T12（含 `Fraction` 精确参考实现 40 组随机对拍）。
  - 实测性能（macOS Python 3.15）：$N=10^5$ 常规信号下 IQR `600.92 ms`（`6.01 us/sample`）、MAD `1560.81 ms`（`15.61 us/sample`），峰值内存 `21.70 MB`，严格线性扩展。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**12/12 测试全部通过**（`0.009s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.28s`）。

## [v0.4.3] - 2026-12-25

### E05/E06 极端阈值比值与 E11 阶跃相对进度精度修复
- **`frexp`/`ldexp` 无损差值比值辅助与分位数加固** — `python/qa_pipeline/stats_and_anomaly.py`
  - 新增 `_abs_diff_frexp` 与 `_safe_ldexp`，将任意有限浮点数的绝对差分解为 `(mantissa, exp)`（相反符号极大值通过 `ldexp(..., -1)` 精确折半避免溢出），并在尾数域 `[0.5, 1.0)` 内完成比值运算后再统一按指数缩放。
  - `percentile` 在 `v_lo == v_hi` 时直接返回原值以保留次正规数常量，在 `v_hi - v_lo` 有限时采用 `v_lo + frac * diff`。
- **E05 IQR 阈值溢出修复（P2）** — `python/qa_pipeline/stats_and_anomaly.py`
  - 直接比较无溢出比值 `(q1 - fv) / iqr > k` 与 `(fv - q3) / iqr > k`，消除 `k * iqr` 先溢出为 `inf` 导致 `[-1.7e308, 1e308, 1e308, 1.7e308, 1.7e308]`（`k=3`）下界退化为 `-inf` 而漏报第 0 项的问题。
- **E06 MAD 分数溢出修复（P2）** — `python/qa_pipeline/stats_and_anomaly.py`
  - 在尾数域计算 `k_consistency * (m_dev / m_mad)` 后再调用 `_safe_ldexp`，消除 `dev / mad` 先溢出为 `inf` 导致的误报（如 `[-0.5, -0.5, 0, 0.5, 0.5, 1e308]` 在 `threshold=1.5e308` 下精确算出 `1.349e308` 且不误报），同时对次正规数不发生 `k * dev` 下溢。
- **E11 阶跃延迟相对进度修复（P2）** — `python/qa_pipeline/stats_and_anomaly.py`
  - `estimate_step_response_lag` 改为比较相对阶跃进度 `(v - low) / (high - low) >= fraction`（越过端点直接短路判定），消除 1-ULP 阶跃 `[1.0, nextafter(1.0, 2.0)]` 目标值舍入回 `1.0` 而错误返回 `0` 的问题。
- **测试断言收紧与回归覆盖（P3）** — `python/tests/test_stats_and_anomaly.py`
  - 将 `[0.0, 1e-200]` 极小标准差测试改为显式 `> 0.0` + `math.isclose(..., rel_tol=1e-12, abs_tol=0.0)` 相对误差断言，并新增 `test_v043_iqr_mad_threshold_overflow_and_step_lag_rounding`。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**11/11 测试全部通过**（`0.002s`）。
- 执行 `ctest --test-dir build-tests --output-on-failure`：C++ CTest **9/9 套件全部通过**（`0.27s`）。

## [v0.4.2] - 2026-12-25

### E01/E04/E05/E06/E11 近似常量、极小下溢与跨数量级精度修复
- **E04 Z-score 与 E01 标准差锚点中心化缩放** — `python/qa_pipeline/stats_and_anomaly.py`
  - 新增 `_anchored_scaled_deviations`：优先相对首样本锚点做差再缩放至 `[-1, 1]`，仅在差值溢出时回退全局缩放。
  - 修复 E04 在近似常量序列 `[1.0, 1.0, math.nextafter(1.0, 2.0)]` 上因全局缩放导致分数退化为 `[1, 1, 1]` 的精度问题（精确恢复为 `[0.707, 0.707, 1.414]`）。
  - 修复 E01 在 `[0.0, 1e-200]` 上先算方差再开方导致 `std` 下溢归零的问题（精确算出 `std = 5e-201`，方差超下界自然归零）。
- **E05 IQR / E06 MAD 跨数量级保真** — `python/qa_pipeline/stats_and_anomaly.py`
  - 优先在原始量级计算 `q1`/`q3`/`iqr` 与 `med`/`mad`，仅在差值本身溢出 `float` 时回退全局缩放，避免 `[0.0, 1e-200, 2e-200, 1e-200, 1e308]` 跨数量级场景下小簇差异被下溢抹零。
- **E11 EMA 极小常量保恒定** — `python/qa_pipeline/stats_and_anomaly.py`
  - 当 `fv == state` 时直接保持状态，避免 `5e-324` 次正规数经双边乘法下溢为 `0.0`。
- **回归测试** — `python/tests/test_stats_and_anomaly.py`
  - 新增 `test_v042_near_constant_underflow_and_cross_scale_precision` 覆盖上述 4 项数值边界。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**10/10 测试全部通过**（`0.002s`）。

## [v0.4.1] - 2026-12-25

### Python 离线质检流水线数值稳健性与边界加固（E01–E11）
- **数值防溢出与缩放计算** — `python/qa_pipeline/stats_and_anomaly.py`
  - E01 `compute_basic_stats` 使用 `statistics.mean` / `statistics.pvariance` 防 `[1e308, 1e308]` 中间溢出；E10 `moving_average_filter` 改用 `deque` + `2^-1074` 精确整数累加器实现严格 $O(N)$、零浮点漂移与零溢出。
  - E04/E05/E06（Z-score / IQR / MAD）统一按 `scale = max(|x|)` 缩放到 `[-1, 1]` 后再计算均值、标准差、分位数、IQR 与 MAD，彻底消除 `±1e308` 减法与平方溢出。
  - E09 `detect_rate_of_change` 校验 `timestamps_s` 严格递增并清理不可达死代码；当 `diff = v_curr - v_prev` 溢出为 `±inf` 时改用缩放公式计算真实变化率，避免 `[-1e308, 1e308]` 跨 `1e308` 秒误报。
- **严格整数校验与 T09 有限样本评估口径** — `python/qa_pipeline/stats_and_anomaly.py`
  - 新增 `_require_int` 统一拒绝 `bool` 与非整数，覆盖 `ddof`、`total_count`、`window_size`、`step_index` 及转集合前的评估索引校验；E04–E09 所有阈值均校验 `math.isfinite`。
  - `evaluate_anomaly_detector` 零分母指标统一返回 `0.0`；`compare_anomaly_detectors` 严格仅在有限样本上评估，避免 `NaN`/`Inf` 计入 `TN` 稀释误报率（FPR）。
- **回归测试与仓库清理** — `python/tests/test_stats_and_anomaly.py`, `.gitignore`
  - 补充 `±1e308` 异常检测、E09 缩放变化率、`bool` 拒绝及含 `NaN` 样本 FPR 不稀释测试；`.gitignore` 新增 `__pycache__/` 与 `*.pyc`。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：**9/9 测试全部通过**（`0.003s`）。

## [v0.4.0] - 2026-12-25

### Python 离线质检与异常检测流水线（E01–E11）
- **基础统计、有效性检查与异常滤波** — `python/qa_pipeline/stats_and_anomaly.py`, `python/qa_pipeline/__init__.py`
  - 纯 Python 标准库实现（零第三方依赖），覆盖：
    - **E01–E03**：`compute_basic_stats` / `percentile`（均值、总体/样本方差、标准差、中位数与 P50/P95/P99）。
    - **E07–E09**：`check_physical_range`（物理量程/关节限位）、`check_numeric_validity`（NaN/Inf 定位）、`detect_rate_of_change`（一阶差分与变化率突变检测）。
    - **E04–E06 & T09**：`detect_anomalies_zscore`、`detect_anomalies_iqr`、`detect_anomalies_mad` 及量化对比工具 `compare_anomaly_detectors`（输出 TP/FP/FN/TN、检出率、误报率、漏报率与 F1）。
    - **E10–E11**：`moving_average_filter`、`ema_filter` 与阶跃相位延迟估算 `estimate_step_response_lag`。
- **单元测试与 CI 接入** — `python/tests/test_stats_and_anomaly.py`, `.github/workflows/ci.yml`, `README.md`
  - 新增兼容 `pytest` 与 `unittest` 的 7 组单元测试，覆盖 T09 极端尖峰遮蔽（masking effect）与“单点毛刺 + 真实碰撞阶跃”三法量化对比，以及 E10/E11 平滑降噪与相位延迟验证。

### 验证基线
- 执行 `python3 -m unittest discover -s python/tests -v`：7/7 测试通过（`0.001s`）。
- C++ CTest 9/9 套件保持全部通过。

## [v0.3.3] - 2026-12-25

### D01–D05 端点优先级、防溢出插值与非有限值拦截修复
- **P1 端点命中优先于 `max_gap_ns`** — `include/calib/resampler.hpp`
  - 调整 `interpolate_linear` 与 `interpolate_slerp` 判断顺序：时间范围合法时优先返回精确命中的左右端点（`RAW`, `gap_ns = 0`），与 `TimeSeriesResampler::resample` 行为完全一致。
- **P2 防溢出线性插值与非有限值拦截** — `include/calib/resampler.hpp`
  - 标量、定长数组与动态数组线性插值改用防溢出双边加权公式 `(v0 == v1) ? v0 : ((1.0 - alpha) * v0 + alpha * v1)`，消除 `-DBL_MAX` 到 `+DBL_MAX` 中间减法溢出。
  - 新增 `detail::is_finite_value` 并在所有插值/ZOH/重采样路径中将含 `NaN` / `±inf` 的输入统一拦截为 `is_valid = false, INVALID_GAP`；`Quaternion::normalized()` 同步增加有限性校验。
- **回归测试与文档同步** — `tests/test_resampler.cpp`, `docs/api_reference.md`
  - 补充 `gap == max_gap_ns` / `gap == max_gap_ns + 1`、大间隙端点命中、`-DBL_MAX..+DBL_MAX` 极值中点及标量/数组/向量/四元数 `NaN`/`±inf` 拒收测试。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **9/9 套件全部通过**（`calib.resampler`：`Checks: 47, Failures: 0`，总耗时 `2.20 sec`）。

## [v0.3.2] - 2026-12-25

### D01–D05 线性插值、ZOH、四元数 SLERP 与统一重采样
- **新增重采样模块** — `include/calib/resampler.hpp`
  - **D01 + D05 `interpolate_linear`**：支持 `double`、`std::array<double, N>` 与 `std::vector<double>` 线性插值，采用无符号差值校验 `t1 - t0 <= max_gap_ns` 防止跨大段丢帧捏造数据。
  - **D02 `zero_order_hold`**：严格因果的零阶保持（`t >= t0` 且 `t - t0 <= max_gap_ns`），适用于离散控制指令与状态对齐。
  - **D04 `Quaternion` / `slerp_quaternion` / `interpolate_slerp`**：自动单位化、负点积取反保证最短球面路径、`dot > 1 - 1e-6` 自动退化为 NLERP 防除零。
  - **D03 `TimeSeriesResampler`**：统一按目标时间轴批量输出带质量标记（`RAW` / `INTERPOLATED` / `ZOH` / `INVALID_GAP`）的 `ResampledSample<T>`，为 F05 质量标签生成铺垫接口。
- **第 9 个 CTest 套件 `calib.resampler`** — `tests/test_resampler.cpp`, `CMakeLists.txt`
  - 覆盖标量/定长/动态向量插值、D05 大丢帧拒收与极值防溢出、ZOH 因果性、SLERP 最短路径与 NLERP 退化，以及含丢帧间隙的均匀时间轴批量重采样。
- **文档更新** — `docs/api_reference.md`, `README.md`
  - 补充 D01–D05 API 文档与项目概览。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **9/9 套件全部通过**（`calib.resampler`：`Checks: 32, Failures: 0`，总耗时 `3.46 sec`）。

## [v0.3.1] - 2026-12-25

### C02/C03 极值跨度饱和、截距精度与正斜率约束修复
- **C03 最终结果饱和修复（P1）** — `include/calib/clock_calibration.hpp`
  - 新增 `detail::saturating_add_rounded_ld`，在 `anchor_y + delta` 的最终映射结果处执行无符号距离边界饱和，消除提前截断中间差值导致 `{INT64_MIN, INT64_MAX}` 恒等映射返回 `-1` 的问题。
- **C02 纪元截距分解与正斜率校验（P2）** — `include/calib/clock_calibration.hpp`
  - 将截距分解为 `(anchor_y - anchor_x) + (mean_v - a * mean_u) + (1 - a) * anchor_x`，在 64 位 `long double` 平台上保留 `1.7e18 ns` 处 `1 ns` 级截距精度。
  - 拟合结果增加 `slope > 0` 校验，拒绝零斜率与负斜率输入并抛 `std::invalid_argument`（失败时不污染已拟合状态）。
- **回归测试与文档同步** — `tests/test_clock_calibration.cpp`, `docs/api_reference.md`
  - 补充 `{INT64_MIN, INT64_MAX}` 恒等极值映射、`1.7e18 + 1ns` 截距精度及零/负斜率拒收测试。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **8/8 套件全部通过**（`calib.clock_calibration`：`Checks: 24, Failures: 0`，总耗时 `4.06 sec`）。

## [v0.3.0] - 2026-12-23

### C01–C03 时钟偏移与漂移校准（Phase 3）
- **新增时钟校准模块** — `include/calib/clock_calibration.hpp`
  - **C01 `apply_fixed_offset`**：复用饱和加减法并安全处理 `INT64_MIN` 偏移，提供单时间戳与随机访问区间/容器原地零拷贝偏移补偿（支持 `int64_t` 与 `StampedSample<T>`）。
  - **C02/C03 `LinearClockCalibrator`**：实现锚点平移 + 均值中心化最小二乘拟合 `fit(slave_ts, master_ts)`，输出 `slope`、`drift_ppm`、`offset_ns`、`rmse_ms`、`max_abs_error_ms`；提供饱和防溢出映射 `transform(slave_ts)`，在 `~1.7e18 ns` 纪元时间戳下保持亚纳秒精度。
- **第 8 个 CTest 套件 `calib.clock_calibration`** — `tests/test_clock_calibration.cpp`, `CMakeLists.txt`
  - 覆盖 L1 边界校验（样本数 `< 2`、长度不等、$\sum dx^2 = 0$、未拟合调用、极值饱和防溢出）、L2 T07（+50ms 固定偏移归零）及 L3 T08（60s +15ms/min 漂移含噪声拟合收敛与 Unix 纪元精度）。
- **文档更新** — `docs/api_reference.md`, `README.md`
  - 补充 C01–C03 API 文档与项目概览。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **8/8 套件全部通过**（`calib.clock_calibration`：`Checks: 19, Failures: 0`，总耗时 `2.94 sec`）。

## [v0.2.3] - 2026-12-23

### A06 `DropNewest` 水位线防卡死修复与 README 同步
- **修复 `DropNewest` 满载卡死风险** — `include/qa/reorder_buffer.hpp`, `tests/test_qa_online_reorder.cpp`, `docs/api_reference.md`
  - 调整 `BoundedReorderBuffer::push_and_pop` 顺序：先用新到达帧推进 `max_seen_ts_` 并按最新水位线排空所有 `ts <= watermark` 的已就绪旧帧，再判定 `DropNewest` 容量满载，确保收到更大时间戳时可立即解阻并恢复出队。
  - 在 `tests/test_qa_online_reorder.cpp` 中补充“满载状态下收到较大时间戳恢复出队”测试用例，并在 API 文档中明确该语义。
- **同步项目首页文档** — `README.md`
  - 更新项目概览与核心能力列表，完整覆盖 A01–A06 时间质量分析/重排模块与 B01–B03/B05–B07 时间同步模块及 7 个 CTest 套件说明。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **7/7 套件全部通过**（`qa.online_reorder`：`Checks: 45, Failures: 0`，总耗时 `1.90 sec`）。

## [v0.2.2] - 2026-12-23

### A06 有界容量保护、序号防回绕与底层堆重构
- **A06 `BoundedReorderBuffer` 加固** — `include/qa/reorder_buffer.hpp`
  - 新增可选容量上限 `max_capacity`（默认 `0` 无界，文档已明确）与满载策略枚举 `ReorderOverflowPolicy`（`ForceEmitOldest` / `DropNewest`）及 `dropped_overflow_frames()` 统计，防止时间戳停滞导致的 OOM。
  - 底层由 `std::priority_queue` 改为 `std::vector<HeapNode>` + `std::push_heap` / `std::pop_heap`，彻底移除 `const_cast` 强转移动并支持构造期 `reserve` 与 `reset()` 复用容量。
  - 增加空堆自动归零 `next_seq_ = 0` 及极端 `UINT64_MAX` 原地压缩重编号 `compact_sequences()`，消除序号回绕破坏稳定性的理论风险。
- **A05 快照微优化** — `src/sliding_window_stats.cpp`
  - `SlidingWindowStats::snapshot()` 内单次计算 `mean_ns`，避免重复除法。
- **测试与文档同步** — `tests/test_qa_online_reorder.cpp`, `docs/api_reference.md`
  - 补充时间戳停滞满载（`ForceEmitOldest` & `DropNewest`）、`max_delay_ns == 0` 直通单调过滤、`reset()` 复用及“晚于水位线但保持单调”的边界测试。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **7/7 套件全部通过**（`qa.online_reorder`：`Checks: 44, Failures: 0`，总耗时 `7.63 sec`）。

## [v0.2.1] - 2026-12-23

### A05 在线滑动窗口统计与 A06 离线/在线时间重排（Phase 2 Step 2）
- **A05 `SlidingWindowStats`** — `include/qa/sliding_window_stats.hpp`, `src/sliding_window_stats.cpp`
  - 新增定长环形缓冲区与 128 位无符号累加器，支持 $O(1)$ 增量更新 `push_interval(interval_ns, is_dropped)`，实时输出 `local_freq_hz`、`local_mean_interval_ms`、`local_drop_rate` 及 `snapshot()`。
- **A06 `sort_by_timestamp_stable` / `BoundedReorderBuffer`** — `include/qa/reorder_buffer.hpp`
  - 离线稳定重排：封装 `std::stable_sort`，支持随机访问迭代器区间与容器重载及 `DefaultTimestampProj` 零拷贝投影。
  - 在线有界延迟重排：基于小顶堆 + 入队序号稳定排序 + 饱和水位线弹出，超时迟到帧丢弃并计入 `dropped_late_frames()`，支持 `flush()` 排空。
- **闭环测试与文档同步** — `tests/test_qa_online_reorder.cpp`, `CMakeLists.txt`, `docs/api_reference.md`
  - 注册第 7 个 CTest 套件 `qa.online_reorder`，覆盖 A05 滑窗/溢出边界、A06 离线与在线重排稳定性，以及“A01–A04 检测 → A06 重排 → B02/B07 同步”端到端闭环验证。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **7/7 套件全部通过**（`qa.online_reorder`：`Checks: 24, Failures: 0`，总耗时 `1.05 sec`）。

## [v0.2.0] - 2026-12-18

### A01–A04 时间序列质量分析（Phase 2 Step 1）
- **新增时间质量报告与分析器** — `include/qa/temporal_quality.hpp`, `src/temporal_quality.cpp`
  - 新增 `TemporalQualityReport`、`DropGap` 与 `TemporalQualityAnalyzer`，通过单次 $O(N)$ 零拷贝扫描统计单调性、回退/重复索引、有效间隔频率、均值/RMS 抖动及丢帧间隙。
  - 提供 `(RandomIt first, RandomIt last, Proj)` 迭代器重载与容器重载，支持 `int64_t`、`StampedSample<T>` 及自定义投影；回退与重复边界相邻间隔不进入正向间隔与丢帧统计。
- **测试与构建接入** — `tests/test_temporal_quality.cpp`, `CMakeLists.txt`
  - 注册 CTest 套件 `qa.temporal_quality`（`temporal_quality_tests`），覆盖 T01（100Hz）、T03（回退隔离）、T04/T05（单/连续丢帧及 25ms 四舍五入边界）、T06（重复帧）、构造参数校验、迭代器/`std::deque`/自定义投影及 `INT64_MIN`/`INT64_MAX` 极值跨度。
- **API 文档更新** — `docs/api_reference.md`
  - 补充 `include/qa/temporal_quality.hpp`（A01–A04）结构说明、接口签名及异常/统计语义。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **6/6 套件全部通过**（`nearest_neighbor.core`、`nearest_neighbor.window`、`nearest_neighbor.one_to_one`、`sync.window_unique_multi`、`sync.multi_stream`、`qa.temporal_quality`，Failures: 0，总耗时 `0.85 sec`）。

---

## [v0.1.9] - 2026-12-11

### API 参考文档与项目导览
- **API 参考文档** — `docs/api_reference.md`
  - 提供 `robo_sync` 静态库接入方式、通用数据结构（`StampedSample`、`MatchResult`、`SyncStats`）、投影与随机访问迭代器约束说明。
  - 完整记录 B01–B03、B05、B06、B07 的类接口签名、时间复杂度、异常条件、平局与消费/优化策略语义及可编译使用示例。
- **项目首页说明** — `README.md`
  - 补充项目概览、CMake 与 `./scripts/run_tests.sh` 快速构建测试指引及文档导航链接。

### 验证
- 本次仅新增文档文件，未修改 C++ 源码或构建配置。

## [v0.1.8] - 2026-12-11

### B07 分组优化目标明确化与竞争反例测试
- **新增 `MultiStreamObjective` 枚举与语义文档** — `include/sync/multi_stream_matcher.hpp`, `src/multi_stream_matcher.cpp`
  - 新增 `MultiStreamObjective::GreedyMinSpan`（默认，局部最小跨度贪心，注释中明确说明在竞争场景下可能漏组）与 `MultiStreamObjective::MaxCardinality`（取最早有效组，在 `StrictAllAdvance` 下保证全局最大同步组数）。
- **补充竞争分组反例测试** — `tests/test_window_unique_multi.cpp`, `tests/test_multi_stream.cpp`
  - 加入 `A={0,5}, B={4,6}, tol=10` 反例，验证 `GreedyMinSpan` 输出 1 组 `(A1,B0)` 而 `MaxCardinality` 输出最大 2 组 `(A0,B0)` 与 `(A1,B1)`。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **5/5 套件全部通过**（`sync.window_unique_multi` 73 checks、`sync.multi_stream` 73 checks，Failures: 0，总耗时 `4.96 sec`）。

## [v0.1.7] - 2026-12-10

### B07 消费策略扩展与第 5 套 CTest (`sync.multi_stream`)
- **消费策略枚举 `ConsumePolicy`** — `include/sync/multi_stream_matcher.hpp`, `src/multi_stream_matcher.cpp`
  - 新增 `ConsumePolicy::StrictAllAdvance`（默认，消费全部 $M$ 路帧）与 `ConsumePolicy::AdvanceMinOnly`（仅推进最早时间戳所在流），保留零拷贝 `DefaultTimestampProj` 支持。
- **第 5 个 CTest 套件 `sync.multi_stream`** — `tests/test_multi_stream.cpp`, `CMakeLists.txt`
  - 注册 `multi_stream_tests` 并覆盖 L1 边界（空流、单帧流、$M < 2$、负容差、极值防溢出）、L2 正常多路对齐（30Hz+30Hz+100Hz、`StrictAllAdvance`/`AdvanceMinOnly`、零拷贝投影）及 L3 T11 故障注入（+80ms 偏移/20ms 容差 100% 拒收）。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest **5/5 套件全部通过**（`sync.multi_stream`：`Checks: 71, Failures: 0`）。
- Release Benchmark（`./build/main`，`N=20000, Q=10000`）：`B01 Linear 121114 us` / `B02 Binary 323 us` / `B03 Two-Pointer 67 us`。

## [v0.1.6] - 2026-12-10

### B07 多路最小时间跨度同步与 B05–B07 联合测试
- **B07 `MultiStreamSpanMatcher`** — `include/sync/multi_stream_matcher.hpp`, `src/multi_stream_matcher.cpp`
  - 新增 $M \ge 2$ 路传感器时间流同步器，基于滑动窗口探测与局部跨度最小化实现严格不复用对齐。
  - 集成 `detail::require_random_access_iterator`、有序性校验、负容差校验与无符号跨度计算 `safe_abs_diff`。
- **B05–B07 联合单元测试** — `tests/test_window_unique_multi.cpp`, `CMakeLists.txt`
  - 注册 CTest 套件 `sync.window_unique_multi`（`window_unique_multi_tests`）。
  - 覆盖 B05 左右闭区间边界/重复时间戳/负偏移异常、B06 交叉冲突重分配，以及 B07 30Hz RGB + 30Hz Depth + 100Hz Joint State 三路对齐、T11 100ms 整路延迟故障注入拒收与极值/投影边界用例。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest 4/4 套件全部通过（`nearest_neighbor.core` 152515 checks、`nearest_neighbor.window` 14 checks、`nearest_neighbor.one_to_one` 266 checks、`sync.window_unique_multi` 71 checks，Failures: 0，总耗时 `0.26 sec`）。

## [v0.1.5] - 2026-12-09

### 文档与版本记录清理
- **B06 候选条件注释修正** — `include/sync/window_and_unique_matcher.hpp`
  - 将 `OneToOneBatchMatcher` 类注释中的 `abs_diff_ns <= tolerance_ns` 修正为 `safe_abs_diff(query_ts, ref_ts) <= tolerance_ns`（未饱和的 `exact_abs_diff_ns`），避免与可能饱和的有符号字段 `abs_diff_ns` 混淆。
- **CHANGELOG 重复版本号合并** — `CHANGELOG.md`
  - 合并此前重复的两个 `v0.1.4` 条目，确保每个版本号唯一对应完整发布记录。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest 3/3 套件全部通过。

## [v0.1.4] - 2026-12-09

### 单元测试扩展、重载修复与约束文档
- **B01–B06 单元测试覆盖增强** — `tests/test_nearest_neighbor.cpp`
  - **B01–B03（`core` 套件）**：补充无序参考序列与无序等距平局、精确匹配提前退出、`tolerance_ns == 0` 边界、空查询批量、`std::deque`/`std::array`/原始指针区间、自定义结构体投影，以及 `compute_sync_stats` 全无效/单有效样本边界用例。
  - **B05（`window` 套件）**：补充零宽度单点窗口（重复命中与未命中）及 `StampedSample` 投影下的 `find_window_copy` 用例。
  - **B06（`one_to_one` 套件）**：补充平局契约验证、异构容器投影匹配以及总误差超过 `UINT64_MAX` 的 128 位 `Cost` 进位累加验证。
- **4 参数重载歧义修复** — `include/sync/nearest_neighbor.hpp`
  - 新增 `detail::is_iterator` 特征并约束 `BinarySearchNearestNeighborMatcher::match_sorted_batch` 的迭代器重载，避免传入 `match_sorted_batch(refs, queries, ref_proj, query_proj)` 时误匹配 4 参数迭代器重载。
- **B06 适用约束文档** — `include/sync/window_and_unique_matcher.hpp`
  - 明确 `OneToOneBatchMatcher` 的输入排序、随机访问迭代器、非负容差与一对一规则，优化目标及 Monge 全局最优前提，并列出不支持的非对称窗口/自定义代价场景与稠密分量内存特征。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest 3/3 套件全部通过（`nearest_neighbor.core` 152515 checks、`nearest_neighbor.window` 14 checks、`nearest_neighbor.one_to_one` 266 checks，Failures: 0，总耗时 `2.94 sec`）。

## [v0.1.3] - 2026-12-09

### 工程化、CI 集成与快照对齐
- **可复用库目标** — `CMakeLists.txt`
  - 抽取 `robo_sync` 静态库目标（聚合 `src/nearest_neighbor.cpp` 与 `src/window_and_unique_matcher.cpp`），并导出 `PUBLIC` 头文件目录与 `cxx_std_17` 编译特性。
  - `main` 与 `nearest_neighbor_tests` 统一改为链接 `robo_sync`，不再重复编译实现源文件。
  - 将此前遗留未提交的三套件 CTest 拆分配置及 `scripts/run_tests.sh` 纳入版本提交，确保任意干净检出均可直接复现 3 个 CTest 套件。
- **GitHub Actions CI 工作流** — `.github/workflows/ci.yml`
  - 新增自动化 CI：在 `push`（`master` / `main` / `v*`）与 `pull_request` 时于 `ubuntu-latest` 和 `macos-latest` 双平台自动执行 CMake 配置、构建、CTest 全部套件及 `./build-ci/main` 演示验证。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest 3/3 套件全部通过（`nearest_neighbor.core` 152505 checks、`nearest_neighbor.window` 11 checks、`nearest_neighbor.one_to_one` 263 checks，Failures: 0，总耗时 `0.60 sec`）。
- 执行 `./build-tests/main`：全部断言通过并正常输出压测对比。

## [v0.1.2] - 2026-12-09

### 约束统一与示例比较语义对齐
- **共享随机访问迭代器编译期检查** — `include/sync/nearest_neighbor.hpp`, `include/sync/window_and_unique_matcher.hpp`
  - 在 `robo_sync::detail` 中新增 `is_random_access_iterator` / `is_random_access_iterator_v` 与 `require_random_access_iterator<It>()`。
  - 统一接入 B01（`LinearNearestNeighborMatcher::find_closest`）、B02（`BinarySearchNearestNeighborMatcher::find_closest`）、B03（`match_sorted_batch`）、B05（`TimeWindowMatcher::find_window`）与 B06（`OneToOneBatchMatcher::match`），拒绝 `std::list`、`std::set` 等非随机访问迭代器，保障各算法文档承诺的时间复杂度且零运行时开销。
- **示例比较与单测断言同步** — `src/main.cpp`, `tests/test_nearest_neighbor.cpp`
  - `src/main.cpp` 中 `results_equal` 补齐 `exact_abs_diff_ns` 比较，并在极值边界用例新增 `r_overflow.exact_abs_diff_ns == UINT64_MAX` 断言。
  - `tests/test_nearest_neighbor.cpp` 新增 `detail::is_random_access_iterator_v` 编译期 `static_assert` 特征验证（覆盖 `vector`、`deque`、`array`、原始指针、`list`、`set` 与非迭代器类型）。

### 验证基线
- 执行 `./scripts/run_tests.sh`：CTest 3 个套件全部通过（`nearest_neighbor.core` 152505 checks、`nearest_neighbor.window` 11 checks、`nearest_neighbor.one_to_one` 263 checks，Failures: 0）。
- 执行 `./build-tests/main`：全部断言通过并正常输出基准测试结果。

## [v0.1.1] - 2026-12-09

### 自动化测试完善
- **CTest 套件拆分** — `CMakeLists.txt`, `tests/test_nearest_neighbor.cpp`
  - 将回归测试拆为 `nearest_neighbor.core`、`nearest_neighbor.window`、`nearest_neighbor.one_to_one`，可单独定位失败套件；无参数运行测试程序仍可执行全量用例。
  - 扩展 B05 投影窗口、非对称闭区间、空结果、checked 入口及 `int64_t` 极值测试；扩展 B06 极值窗口测试。
  - 零拷贝窗口接口拒绝临时容器，防止返回悬空迭代器；拷贝重载仍可直接处理临时容器。
- **一键测试脚本** — `scripts/run_tests.sh`
  - 支持 `BUILD_JOBS` 配置并行构建数；每次运行前清空旧日志，避免构建失败时报告误带上一轮结果。
  - 报告中汇总各测试套件断言数、失败数与 CTest 总结，并支持自定义报告路径的父目录。

### 验证基线
- 执行命令：`./scripts/run_tests.sh`
- 结果：3/3 CTest 套件通过，`Checks: 152779, Failures: 0`。
- 报告：`test-reports/test-report-20261209-215124.md`

---

## [v0.1.0] - 2026-12-09（历史初始版本）

### 核心能力与修改区域
- **构建配置** — `CMakeLists.txt`
  - 启用 C++17 标准，配置头文件搜索路径与可执行目标 `main`。
  - 集成 `CTest` 与单元测试目标 `nearest_neighbor_tests`。

- **B01–B03 最近邻与批量同步核心** — `include/sync/nearest_neighbor.hpp`, `src/nearest_neighbor.cpp`
  - `LinearNearestNeighborMatcher`（B01）：$O(N)$ 线性最近邻基线，支持精确匹配（`abs_diff == 0`）提前退出与严格 `<` 等距平局策略（保留最小下标）。
  - `BinarySearchNearestNeighborMatcher`（B02/B03）：
    - `find_closest` / `find_closest_checked`：$O(\log N)$ 有序二分查找，处理重复时间戳平台回查。
    - `match_sorted_batch` / `match_sorted_batch_checked`：$O(N + Q)$ 单调双指针批量匹配，通过 `plateau_start` 保持与 B01/B02 一致的平局语义。
  - 数值安全与零拷贝：提供 `DefaultTimestampProj` 投影、`safe_abs_diff` 无符号差值计算、`exact_abs_diff_ns`（`uint64_t`）及 `int64_t` 饱和截断、构造期负容差校验。
  - 批量统计：`compute_sync_stats` 计算匹配率、平均绝对误差与 P99 误差。

- **B05 时间窗口与 B06 严格一对一匹配** — `include/sync/window_and_unique_matcher.hpp`, `src/window_and_unique_matcher.cpp`
  - `TimeWindowMatcher`（B05）：基于 `saturating_sub_nonnegative` / `saturating_add_nonnegative` 与二分上下界定位，提供零拷贝窗口视图 `[win_begin, win_end)`、`find_window_checked` 与 `find_window_copy`。
  - `OneToOneBatchMatcher`（B06）：
    - 基于单调滑动窗口 + Fenwick 树 DP 实现 1D 对称容差下的全局最优一对一分配（最大匹配数优先，总绝对误差最小次之，128 位 `Cost` 防溢出），总体复杂度 $O(N + Q + K \log N)$。
    - 使用 `std::deque<State>` 避免稠密窗口下 `vector` 扩容搬迁；支持不相交连通分量增量求解与代际标记 `FenwickNode` 的 $O(1)$ 重置。
    - 通过 `static_assert` 约束随机访问迭代器，并明确相等基数与总误差时的确定性平局契约。

- **示例与测试** — `src/main.cpp`, `tests/test_nearest_neighbor.cpp`
  - `src/main.cpp`：演示 B01/B02/B03 零拷贝用法与性能对比。
  - `tests/test_nearest_neighbor.cpp`：覆盖负容差、空输入、极值溢出、重复时间戳穷举对拍、checked 入口异常、B05 窗口边界及 B06 暴力最优对拍、多连通分量切分与稠密窗口压力测试。

### 验证基线
- 构建与测试命令：`cmake -B build && cmake --build build && ctest --test-dir build --output-on-failure -V`
- 预期结果：`nearest_neighbor_tests` 通过（`Checks: 152774, Failures: 0`）。

---

## 版本管理与回滚约定
1. **新增版本**：每次功能更新或缺陷修复时，在文件顶部按时间倒序新增 `## [vX.Y.Z] - YYYY-MM-DD` 节，明确列出修改的文件路径、影响符号及回归测试命令。
2. **快捷回滚建议**：建议配合 Git tag（如 `git tag -a v0.1.0 -m "baseline"`）与每次版本提交绑定；需要回滚特定区域时，可直接依据本文件中列出的修改文件路径执行 `git checkout <tag> -- <path>` 或整库 `git revert` / `git reset`。
