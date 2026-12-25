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

## 快速构建与测试

### 一键运行全量 CTest（9 个测试套件）并生成测试报告
```bash
./scripts/run_tests.sh
```

### 手动 CMake 构建与运行
```bash
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --verbose
./build/main
```

## 文档导航
- **API 参考文档（A01–A06 & B01–B07）**：[docs/api_reference.md](docs/api_reference.md)
- **数据流与业务逻辑图解**：[src/nearest_neighbor.md](src/nearest_neighbor.md)
- **版本更新记录**：[CHANGELOG.md](CHANGELOG.md)
