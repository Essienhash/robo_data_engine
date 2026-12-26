# robo_data_engine

面向机器人多传感器数据引擎的 C++17 核心库（`robo_sync`），提供**时间序列质量分析与重排（A01–A06）**以及**多传感器时间同步对齐（B01–B03、B05–B07）**完整能力，支持“先检测/重排，再同步”的全链路闭环。

## 核心能力模块

### 1. 时间质量分析与重排（`include/qa/`）
- **A01–A04 `TemporalQualityAnalyzer`**（`temporal_quality.hpp`）：单次 $O(N)$ 零拷贝扫描，输出单调性、回退/重复帧索引、实际频率、均值/RMS/最大抖动与丢帧间隙报告。
- **A05 `SlidingWindowStats`**（`sliding_window_stats.hpp`）：定长环形缓冲 + 128 位无符号累加器，$O(1)$ 增量维护在线局部频率、平均间隔与丢帧率。
- **A06 `sort_by_timestamp_stable` / `BoundedReorderBuffer`**（`reorder_buffer.hpp`）：离线稳定重排与在线有界延迟/可选容量上限的小顶堆重排缓冲，将乱序流恢复为可直接喂给下游同步器的有序流。

### 2. 多传感器时间同步（`include/sync/`）
- **B01–B03 最近邻同步**（`nearest_neighbor.hpp`）：无序线性基线（$O(N)$）、有序二分查找（$O(\log N)$）、有序双指针批量匹配（$O(N + Q)$）与同步统计 `compute_sync_stats`。
- **B05 `TimeWindowMatcher`**（`window_and_unique_matcher.hpp`）：防溢出闭区间零拷贝窗口视图 `[t - L, t + R]`（$O(\log N + K)$）。
- **B06 `OneToOneBatchMatcher`**（`window_and_unique_matcher.hpp`）：滑动窗口 + 树状数组 DP 实现严格一对一全局最优匹配（最大基数优先、总绝对误差最小次之）。
- **B07 `MultiStreamSpanMatcher`**（`multi_stream_matcher.hpp`）：$M \ge 2$ 路传感器流最小时间跨度同步，支持 `ConsumePolicy` 与 `MultiStreamObjective`。

### 3. 时钟校准与重采样（`include/calib/`）
- **C01 `apply_fixed_offset`**（`clock_calibration.hpp`）：基于饱和加减法的固定时钟偏移补偿（支持单点与容器原地零拷贝修改）。
- **C02/C03 `LinearClockCalibrator`**（`clock_calibration.hpp`）：基于锚点平移 + 均值中心化的最小二乘线性时钟漂移拟合（输出 `slope`、`drift_ppm`、`rmse_ms`、`max_abs_error_ms`）与高精度时间戳映射 `transform()`。
- **D01–D05 `TimeSeriesResampler`**（`resampler.hpp`）：线性插值（标量/定长/动态关节数组）、因果零阶保持（ZOH）、四元数最短路径 SLERP（含 NLERP 退化）、最大插值间隔约束（D05）及统一批量重采样（输出 `RAW` / `INTERPOLATED` / `ZOH` / `INVALID_GAP` 质量标签）。

### 4. Python 离线数据质检与片段构建（`python/qa_pipeline/`）
- **E01–E03 / E07–E09**（`stats_and_anomaly.py`）：纯 Python 标准库零依赖实现，涵盖均值/方差/标准差、P50/P95/P99 百分位数、中位数、物理范围阈值检测、NaN/Inf 有效性检查、一阶差分与变化率跳跃检测。
- **E04–E06 / E10–E11 & T09 对比评估**（`stats_and_anomaly.py`）：Z-score、IQR、MAD 三种异常检测与量化对比（召回率、误报率、漏报率、F1），以及滑动均值滤波、EMA 滤波与阶跃相位延迟估算。
- **F01–F07 有效片段提取与多模态质检**（`episode_builder.py`、`pipeline_runner.py`）：提供逐帧质量位掩码与来源校验（F05）、缺失区间检测（F02）、有效片段提取与短缺口桥接（F01）、多模态完整率与必需模态准入（F04）、F03 状态机/速度 Episode 切分、F06 Laplacian 模糊检测与 F07 曝光异常检测。

### 5. 真实数据集实战验证：EuRoC MAV & LeRobot v2.0/v2.1（`include/adapters/`、`tools/`、`python/qa_pipeline/`）
- **EuRoC MAV（C++ ETH ASL + Python 零依赖 PNG 审计）**（`euroc_loader.hpp`、`euroc_metrics.hpp`、`euroc_eval`、`euroc_png.py`、`euroc_eval_runner.py`）：按表头直读 `int64_t` 纳秒时间戳，输出 A01–A06 时间质量、B01/B02/B03 吞吐加速比、B05 半开区间 IMU 窗、B07 `MaxCardinality` / `GreedyMinSpan` 双目标跨度、C01–C03 实验 A/B（含 0.2ms 带噪恢复）、D01/D04 双折留一位姿插值误差、全序列均匀抽检 PNG 审计与 F03 运动 Episode 切分。
- **LeRobot v2.0/v2.1 具身数据集准入审计**（`lerobot_metrics.hpp`、`lerobot_eval`、`mp4_inspector.py`、`lerobot_loader.py`、`lerobot_audit.py`）：支持 v2.0/v2.1 元数据与防路径逃逸校验、零依赖容器级 ISO-BMFF MP4 帧数/时长审计（`container_only`）、可选 `pyarrow` 真实 `.parquet` 读取、C++ 单 Episode 隔离 A01–A05 + D01 线性状态 / D02 严格因果 ZOH 动作重采样、逐维 E07–E09（含角度环绕与离散夹爪）、`episodes_stats.jsonl` 原始统计交叉校验、首/尾/内部静止占比与 `balanced`/`strict`/`custom` 两级准入（导出 `audit_manifest.json` 与 `report.md`）。

F03 输出半开区间 `[start_idx, end_idx)`。同时提供状态和速度时以状态机为准，可通过 `trim_trailing_idle=True` 修剪尾部静止帧。速度回退模式使用各关节绝对速度的最大值判定静止。F06 使用内部像素，要求图像至少为 3×3，方差超出浮点范围时抛出 `OverflowError`。F07 支持非空矩形有限数值图像，暗/亮像素阈值包含等号。

## 快速构建与测试

### 一键运行 LeRobot v2.0/v2.1 具身数据准入审计（默认 `lerobot_mini` 离线夹具，或传入真实数据集目录）
```bash
./scripts/run_lerobot_audit.sh --mini
./scripts/run_lerobot_audit.sh --mini --policy strict
# 真实 Parquet 数据集（需在当前 Python 环境安装 pyarrow）：
./scripts/run_lerobot_audit.sh --dataset data/lerobot/pusht --policy balanced
```

### 一键运行 EuRoC MAV 评测（默认 `euroc_mini` 离线夹具，或传入真实 `mav0/` 路径）
```bash
./scripts/run_euroc_eval.sh --mini
# 真实数据集示例（将下载数据置于 /data/ 下，已被 .gitignore 忽略）：
./scripts/run_euroc_eval.sh --mav0 data/euroc/MH_01_easy/mav0 --sequence MH_01_easy --image-stride 10 --max-images 100
```

### 一键运行全量 L1–L4 全链路验证（26 个 CTest 套件 + 73 项 Python 测试）
```bash
./scripts/run_pipeline_validation.sh
# 或按级别/故障编号单独运行 CTest（--no-tests=error 防止空集合静默通过）：
ctest --test-dir build-tests -L L1 --no-tests=error --output-on-failure
ctest --test-dir build-tests -L L3 --no-tests=error --output-on-failure
ctest --test-dir build-tests -L L4 --no-tests=error --output-on-failure --verbose
```

### 一键运行基础 C++ CTest 与 Python 单元测试
```bash
./scripts/run_tests.sh
python3 -m unittest discover -s python/tests -v   # 若已安装 pytest 也可直接运行 pytest python/tests
```

### 手动 CMake 构建与运行
```bash
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --verbose
./build/main
```

## 文档导航
- **全链路验证矩阵（L1–L4 & T01–T11 + COMBO）**：[tests/integration/VALIDATION_MATRIX.md](tests/integration/VALIDATION_MATRIX.md)
- **API 参考文档（A01–A06 & B01–B07）**：[docs/api_reference.md](docs/api_reference.md)
- **数据流与业务逻辑图解**：[src/nearest_neighbor.md](src/nearest_neighbor.md)
- **版本更新记录**：[CHANGELOG.md](CHANGELOG.md)
