# `robo_sync` 时间同步算法 API 参考文档

`robo_sync` 是面向机器人多传感器时间序列对齐的 C++17 核心库，提供从无序基线、有序二分/双指针最近邻、闭区间窗口筛选，到全局最优一对一分配与多路最小时间跨度同步的完整算法原语。

---

## 1. 接入与编译

### CMake 集成
项目在根目录 [CMakeLists.txt](../CMakeLists.txt) 中提供了静态库目标 `robo_sync`（自动导出头文件搜索路径与 `cxx_std_17` 特性）：

```cmake
target_link_libraries(your_target PRIVATE robo_sync)
```

### 头文件划分
| 头文件 | 包含组件 |
| :--- | :--- |
| `include/sync/nearest_neighbor.hpp` | 数据结构（`StampedSample`、`MatchResult`、`SyncStats`）、B01 `LinearNearestNeighborMatcher`、B02/B03 `BinarySearchNearestNeighborMatcher`、`compute_sync_stats` |
| `include/sync/window_and_unique_matcher.hpp` | B05 `TimeWindowMatcher`、B06 `OneToOneBatchMatcher` |
| `include/sync/multi_stream_matcher.hpp` | B07 `MultiStreamSpanMatcher`、`MultiStreamMatch`、`ConsumePolicy`、`MultiStreamObjective` |
| `include/qa/temporal_quality.hpp` | A01–A04 `TemporalQualityAnalyzer`、`TemporalQualityReport`、`DropGap` |
| `include/qa/sliding_window_stats.hpp` | A05 `SlidingWindowStats`、`SlidingWindowSnapshot` |
| `include/qa/reorder_buffer.hpp` | A06 `sort_by_timestamp_stable`、`BoundedReorderBuffer` |
| `include/calib/clock_calibration.hpp` | C01 `apply_fixed_offset`、C02/C03 `LinearClockCalibrator`、`ClockCalibrationResult` |
| `include/calib/resampler.hpp` | D01–D05 `interpolate_linear`、`zero_order_hold`、`slerp_quaternion`、`interpolate_slerp`、`TimeSeriesResampler`、`Quaternion`、`ResampledSample`、`ResampleQuality` |

---

## 2. 通用数据结构与约束

### 2.1 `StampedSample<T>`
通用带时间戳样本包装器，所有算法均支持直接传入 `std::vector<StampedSample<T>>` 而无需拷贝时间戳数组。
```cpp
template <typename T>
struct StampedSample {
    int64_t timestamp_ns; // 纳秒时间戳 (ns)
    T data;
};
```

### 2.2 `MatchResult`
单次最近邻或一对一匹配结果：
```cpp
struct MatchResult {
    bool is_valid = false;          // exact_abs_diff_ns <= tolerance_ns 时为 true
    size_t matched_index = 0;       // 匹配到的参考序列下标
    int64_t signed_diff_ns = 0;     // target_ts - ref_ts（正值表示参考帧更早），越界饱和至 [INT64_MIN, INT64_MAX]
    int64_t abs_diff_ns = 0;        // |target_ts - ref_ts|，越界饱和至 INT64_MAX；完整值见 exact_abs_diff_ns
    uint64_t exact_abs_diff_ns = 0; // 完整无符号绝对差，可无损表示 INT64_MIN 到 INT64_MAX 跨度
};
```

### 2.3 `SyncStats`
批量匹配统计指标（仅统计 `is_valid == true` 的有效匹配计算误差）：
```cpp
struct SyncStats {
    size_t total_queries = 0;
    size_t valid_matches = 0;
    double match_rate = 0.0;        // valid_matches / total_queries（空输入为 0）
    double mean_abs_error_ms = 0.0; // 有效匹配平均绝对误差 (ms)
    double p99_abs_error_ms = 0.0;  // 有效匹配 P99 误差 (ms)，取 floor(0.99 * (valid_count - 1)) 下标
};
```

### 2.4 投影与迭代器约束
- **默认投影 `detail::DefaultTimestampProj`**：自动识别 `int64_t` 与 `StampedSample<T>`；所有模板接口均支持传入自定义投影 `Proj`（如 `[](const MyFrame& f) { return f.ts_ns; }`）。
- **随机访问迭代器约束**：B01–B07 的所有模板接口均在编译期通过 `detail::require_random_access_iterator` 强制要求随机访问迭代器（支持 `std::vector`、`std::deque`、`std::array`、原生指针；编译期拒绝 `std::list`、`std::set` 等非随机访问容器），以严格保证文档声明的时间复杂度。

---

## 3. 算法选型速查表

| 编号 | 类 / 核心接口 | 适用场景 | 时间复杂度 | 输入有序要求 |
| :--- | :--- | :--- | :--- | :--- |
| **B01** | `LinearNearestNeighborMatcher::find_closest` | 无序参考序列或基线对比 | $O(N)$（精确命中提前退出） | 无要求 |
| **B02** | `BinarySearchNearestNeighborMatcher::find_closest` | 有序参考序列、单次随机查询 | $O(\log N)$ | `refs` 非降序 |
| **B03** | `BinarySearchNearestNeighborMatcher::match_sorted_batch` | 有序参考 + 有序批量查询（多对一允许复用） | $O(N + Q)$ | `refs` & `queries` 非降序 |
| **B05** | `TimeWindowMatcher::find_window` | 闭区间 `[t - L, t + R]` 内全量候选检索 | $O(\log N + K)$（视图定位 $O(\log N)$） | `refs` 非降序 |
| **B06** | `OneToOneBatchMatcher::match` | 有序双序列严格一对一全局最优分配 | $O(N + Q + K \log N)$ | `refs` & `queries` 非降序 |
| **B07** | `MultiStreamSpanMatcher::match` | $M \ge 2$ 路传感器流多路最小跨度对齐 | $O(N_{\text{total}} \cdot M)$ | 所有流非降序 |

---

## 4. 各算法详细 API

### 4.1 B01 `LinearNearestNeighborMatcher`
头文件：`include/sync/nearest_neighbor.hpp`

- **构造函数**：`explicit LinearNearestNeighborMatcher(int64_t tolerance_ns);`
  - 若 `tolerance_ns < 0`，抛出 `std::invalid_argument`。
- **方法**：
  - `int64_t tolerance_ns() const noexcept`
  - `MatchResult find_closest(const std::vector<int64_t>& ref_timestamps, int64_t target_ts) const`
  - `template <typename RandomIt, typename Proj = detail::DefaultTimestampProj> MatchResult find_closest(RandomIt first, RandomIt last, int64_t target_ts, Proj proj = {}) const`
  - `template <typename Container, typename Proj = detail::DefaultTimestampProj> MatchResult find_closest(const Container& ref_seq, int64_t target_ts, Proj proj = {}) const`
- **语义说明**：
  - 遇到 `abs_diff == 0` 时立即提前退出。
  - **等距平局**：严格小于（`<`）更新，保留先出现的较小下标；空输入返回默认 `MatchResult{}`（`is_valid = false`）。

---

### 4.2 B02 / B03 `BinarySearchNearestNeighborMatcher` & `compute_sync_stats`
头文件：`include/sync/nearest_neighbor.hpp`

- **构造函数**：`explicit BinarySearchNearestNeighborMatcher(int64_t tolerance_ns);`（`tolerance_ns < 0` 抛 `std::invalid_argument`）。
- **B02 单次查询接口**：
  - `MatchResult find_closest(const std::vector<int64_t>& sorted_ref_timestamps, int64_t target_ts) const`
  - `find_closest(first, last, target_ts, proj = {})` / `find_closest(sorted_ref_seq, target_ts, proj = {})`
  - `find_closest_checked(ref_seq, target_ts, proj = {})`：额外执行 $O(N)$ 有序性校验，无序时抛出 `std::invalid_argument`。
- **B03 批量双指针接口**：
  - `std::vector<MatchResult> match_sorted_batch(const std::vector<int64_t>& sorted_ref_timestamps, const std::vector<int64_t>& sorted_query_timestamps) const`
  - `match_sorted_batch(ref_first, ref_last, query_first, query_last, ref_proj = {}, query_proj = {})`
  - `match_sorted_batch(sorted_ref_seq, sorted_query_seq, ref_proj = {}, query_proj = {})`
  - `match_sorted_batch_checked(refs, queries, ref_proj = {}, query_proj = {})`：额外校验两路输入非降序，无序抛出 `std::invalid_argument`。
- **语义说明**：
  - 通过 `first_index_of_timestamp` / `plateau_start` 跟踪重复时间戳平台起点，保证 B02/B03 在重复时间戳与等距平局下与 B01（有序输入）结果完全一致（保留最小下标）。
- **统计函数**：
  - `SyncStats compute_sync_stats(const std::vector<MatchResult>& results);`

---

### 4.3 B05 `TimeWindowMatcher`
头文件：`include/sync/window_and_unique_matcher.hpp`

- **核心接口**：
  - `find_window(first, last, target_ts, left_offset_ns, right_offset_ns, proj = {})`：返回 `std::pair<RandomIt, RandomIt>` 零拷贝闭区间 `[target_ts - left_offset_ns, target_ts + right_offset_ns]` 视图（上下界采用饱和加减防 `int64_t` 溢出）。
  - `find_window(const Container& refs, target_ts, left_offset_ns, right_offset_ns, proj = {})`
  - `find_window_checked(...)`：额外校验有序性，无序抛 `std::invalid_argument`。
  - `find_window_copy(const Container& refs, target_ts, left_offset_ns, right_offset_ns, proj = {})`：返回拷贝后的 `std::vector<typename Container::value_type>`。
- **安全约束**：
  - `left_offset_ns < 0 || right_offset_ns < 0` 抛出 `std::invalid_argument`。
  - `find_window` 与 `find_window_checked` 的容器重载显式 `= delete` 了右值临时容器（`Container&&`），防止返回悬空迭代器；临时容器请使用 `find_window_copy`。

---

### 4.4 B06 `OneToOneBatchMatcher`
头文件：`include/sync/window_and_unique_matcher.hpp`

- **构造函数**：`explicit OneToOneBatchMatcher(int64_t tolerance_ns);`（`tolerance_ns < 0` 抛 `std::invalid_argument`）。
- **核心接口**：
  - `template <typename RefContainer, typename QueryContainer, typename RefProj = detail::DefaultTimestampProj, typename QueryProj = detail::DefaultTimestampProj>`
    `std::vector<MatchResult> match(const RefContainer& refs, const QueryContainer& queries, RefProj ref_proj = {}, QueryProj query_proj = {}) const`
- **算法语义与前提**：
  - **前置条件**：强制校验 `refs` 与 `queries` 非降序，乱序抛 `std::invalid_argument`；要求随机访问容器。
  - **候选条件**：仅精确无符号绝对差 `safe_abs_diff(query_ts, ref_ts) <= tolerance_ns` 的候选对可参与匹配，每个 `query` 和 `ref` 下标至多使用一次。
  - **优化目标**：字典序最优——先最大化匹配数量，再最小化总绝对误差（内部使用 128 位 `Cost {high, low}` 防累加溢出）。利用一维绝对误差 + 对称容差的 Monge 性质保证保序最优解存在（不适用于非对称窗口或任意配对权重）。
  - **平局契约**：基数与总误差均相同时，确定性选择先生成的 DP 状态（倾向较早的 `query` 与较小的 `ref` 下标）。
  - **内存与复杂度**：单调双指针滑窗 + Fenwick 树 DP，时间复杂度 $O(N + Q + K \log N)$；内部使用 `std::deque<State>` 并按不相交候选连通分量增量结算释放。

---

### 4.5 B07 `MultiStreamSpanMatcher`
头文件：`include/sync/multi_stream_matcher.hpp`

- **辅助类型**：
  - `struct MultiStreamMatch { std::vector<size_t> indices; uint64_t span_ns = 0; };`
  - `enum class ConsumePolicy { StrictAllAdvance, AdvanceMinOnly };`
    - `StrictAllAdvance`（默认）：每组匹配完成后消费全部 $M$ 路帧（严格不复用，下标严格递增）。
    - `AdvanceMinOnly`：仅推进该组最早时间戳所在的流，其余流可继续参与后续组。
  - `enum class MultiStreamObjective { GreedyMinSpan, MaxCardinality };`
    - `GreedyMinSpan`（默认）：命中容差窗口后在局部向前探测更小的 `span_ns`，优先降低当前组跨度（注意该贪心策略在竞争场景下可能漏组，如 `A={0,5}, B={4,6}, tol=10` 会输出 1 组 `(A1, B0)`）。
    - `MaxCardinality`：命中容差窗口后直接取最早满足容差的组合，在 `StrictAllAdvance` 下可保证全局最大同步组数（上例输出 `(A0, B0)` 与 `(A1, B1)` 共 2 组）。
- **构造函数**：`explicit MultiStreamSpanMatcher(int64_t tolerance_ns);`（`tolerance_ns < 0` 抛 `std::invalid_argument`）。
- **核心接口**：
  - `match(const std::vector<std::vector<int64_t>>& streams, ConsumePolicy policy = ConsumePolicy::StrictAllAdvance, MultiStreamObjective objective = MultiStreamObjective::GreedyMinSpan) const`
  - 模板重载支持任意随机访问流容器与自定义投影 `Proj`：
    - `match(streams, proj = {})`
    - `match(streams, policy, proj = {})`
    - `match(streams, objective, proj = {})`
    - `match(streams, policy, objective, proj = {})`
- **前置检查**：流数量 $M < 2$ 或任一流未按非降序排列时，抛出 `std::invalid_argument`；任一流为空时返回空 `vector`。

---

### 4.6 A01–A04 `TemporalQualityAnalyzer`
头文件：`include/qa/temporal_quality.hpp`

- **辅助类型**：
  - `struct DropGap { size_t start_index = 0; uint64_t interval_ns = 0; size_t estimated_dropped_frames = 0; };`
    - `start_index`：发生长间隔的右端样本下标（`i-1` 到 `i` 之间）。
  - `struct TemporalQualityReport`：包含 `total_samples`、`valid_intervals`、`is_monotonic`、`backward_jump_indices`（$t_i < t_{i-1}$）、`duplicate_indices`（$t_i == t_{i-1}$）、`actual_freq_hz`、`mean_interval_ms`、`jitter_std_ms`（`RMS(interval - expected_period)`）、`max_jitter_ms`、`estimated_dropped_frames`、`drop_gaps`。
- **构造函数**：`TemporalQualityAnalyzer(int64_t expected_period_ns, int64_t drop_tolerance_ns);`
  - `expected_period_ns <= 0` 或 `drop_tolerance_ns < 0` 时抛出 `std::invalid_argument`。
- **核心接口**：
  - `template <typename RandomIt, typename Proj = detail::DefaultTimestampProj> TemporalQualityReport analyze(RandomIt first, RandomIt last, Proj proj = {}) const`
  - `template <typename Container, typename Proj = detail::DefaultTimestampProj> TemporalQualityReport analyze(const Container& samples, Proj proj = {}) const`
- **算法语义**：
  - 单次 $O(N)$ 零拷贝遍历完成 A01–A04 全部统计。
  - 遇到回退或重复帧时记录索引，且**不跨越回退/重复边界推断间隔**，避免负间隔或恢复跳变污染平均频率与丢帧数。
  - 正向间隔 `interval_ns > expected_period_ns + drop_tolerance_ns` 时，按最近周期倍数四舍五入估算丢失帧数。

---

### 4.7 A05 `SlidingWindowStats`
头文件：`include/qa/sliding_window_stats.hpp`

- **构造函数**：`explicit SlidingWindowStats(size_t window_capacity);`（`window_capacity == 0` 抛 `std::invalid_argument`）。
- **核心接口**：
  - `void push_interval(uint64_t interval_ns, bool is_dropped = false) noexcept`：$O(1)$ 写入环形缓冲并增量更新 128 位累加器与丢帧计数。
  - `double local_mean_interval_ms() const noexcept`、`double local_freq_hz() const noexcept`、`double local_drop_rate() const noexcept`
  - `SlidingWindowSnapshot snapshot() const noexcept`：一次性返回当前窗口健康度快照。
  - `void reset() noexcept`、`size_t capacity() const noexcept`、`size_t size() const noexcept`、`bool full() const noexcept`。

---

### 4.8 A06 `sort_by_timestamp_stable` & `BoundedReorderBuffer`
头文件：`include/qa/reorder_buffer.hpp`

- **离线稳定重排**：
  - `sort_by_timestamp_stable(RandomIt first, RandomIt last, Proj proj = {})`
  - `sort_by_timestamp_stable(Container& seq, Proj proj = {})`
  - 基于 `std::stable_sort`，按时间戳非降序重排并严格保持同时间戳的原始到达顺序。
- **在线有界延迟重排 `BoundedReorderBuffer<T, Proj = detail::DefaultTimestampProj>`**：
  - 构造：`explicit BoundedReorderBuffer(int64_t max_delay_ns, Proj proj = {}, size_t max_capacity = 0, ReorderOverflowPolicy overflow_policy = ReorderOverflowPolicy::ForceEmitOldest)`（`max_delay_ns < 0` 抛 `std::invalid_argument`）。
  - 容量与满载策略：
    - `max_capacity == 0` 表示不限制堆内缓冲数量（当输入时间戳长期停滞时内存可能持续增长）。
    - `max_capacity > 0` 时严格受限：每次 `push_and_pop` 会先用新帧时间戳推进水位线并排空所有 `ts <= watermark` 的就绪旧帧；若排空后仍满载，则 `ForceEmitOldest` 入堆并强制弹出堆顶最旧帧，`DropNewest` 丢弃新帧并计入 `dropped_overflow_frames()`（避免满载后因水位线停滞而永久阻塞）。
  - 核心接口：`push(T item)`、`push_and_pop(T item, std::vector<T>& out)`、`flush()`、`flush(std::vector<T>& out)`、`reset()`、`buffered_size()`、`max_capacity()`、`overflow_policy()`、`dropped_late_frames()`、`dropped_overflow_frames()`。
  - 水位线与稳定性：`watermark = saturating_sub_nonnegative(max_seen_ts, max_delay_ns)`，弹出所有 `ts <= watermark` 的就绪帧；同时间戳按入队序号保序，堆清空时自动重置序号为 0（极端非空满额时原地压缩重编号防回绕）；晚于 `last_emitted_ts` 到达的超时迟到帧默认丢弃并计入 `dropped_late_frames()`。

---

### 4.9 C01–C03 `apply_fixed_offset` & `LinearClockCalibrator`
头文件：`include/calib/clock_calibration.hpp`

- **C01 固定时钟偏移补偿**：
  - `int64_t apply_fixed_offset(int64_t timestamp_ns, int64_t offset_ns) noexcept`
  - `apply_fixed_offset(RandomIt first, RandomIt last, int64_t offset_ns, Accessor accessor = {})`（原地零拷贝）
  - `apply_fixed_offset(Container& seq, int64_t offset_ns, Accessor accessor = {})`（原地零拷贝，默认支持 `int64_t` 与 `StampedSample<T>`）
  - 内部复用 `saturating_add_nonnegative` / `saturating_sub_nonnegative` 并安全处理 `INT64_MIN` 偏移，彻底避免溢出 UB。
- **C02 / C03 线性时钟校准 `LinearClockCalibrator`**：
  - `ClockCalibrationResult fit(slave_ts, master_ts, slave_proj = {}, master_proj = {})`（支持迭代器区间与容器双重载）：
    - 先相对首样本锚点 `(x0, y0)` 做整数平移，再按均值中心化计算 $a = \frac{\sum dx \cdot dy}{\sum dx^2}$ 与截距 $b$，在 Unix 纳秒纪元时间戳（`~1.7e18 ns`）下仍保持亚纳秒级拟合精度。
    - 返回 `ClockCalibrationResult { slope, drift_ppm, offset_ns, rmse_ms, max_abs_error_ms, sample_count }`。
    - 长度不等、样本数 `< 2`、所有 `slave_ts` 相同（$\sum dx^2 = 0$）或拟合斜率 `slope <= 0`（要求时钟正向运行）时抛出 `std::invalid_argument`，且保持原拟合状态不变。
  - `int64_t transform(int64_t slave_ts) const`：在最终结果处执行饱和防溢出，保留 `INT64_MIN` 至 `INT64_MAX` 完整 $2^{64}-1$ 跨度；未调用 `fit()` 前调用抛出 `std::logic_error`。

---

### 4.10 D01–D05 插值、ZOH、SLERP 与统一重采样
头文件：`include/calib/resampler.hpp`

- **质量标记与模式**：
  - `enum class ResampleQuality { RAW, INTERPOLATED, ZOH, INVALID_GAP };`
  - `enum class ResampleMode { Linear, ZeroOrderHold, Slerp };`
  - `struct ResampledSample<T> { int64_t timestamp_ns; T value; bool is_valid; ResampleQuality quality; uint64_t gap_ns; };`
- **D01 + D05 线性插值**：`interpolate_linear(target_ts, t0, v0, t1, v1, max_gap_ns)`
  - 支持 `double`、`std::array<double, N>` 与 `std::vector<double>`（维度不一致抛 `std::invalid_argument`），采用防溢出双边加权公式 `(1 - alpha) * v0 + alpha * v1`。
  - 在时间范围合法时**优先命中左右精确端点返回 `RAW`**（不受跨区间 `max_gap_ns` 拒绝）；否则若 `t1 - t0 > max_gap_ns` 或输入含 `NaN`/`±inf` 则返回 `is_valid = false, quality = INVALID_GAP`。
- **D02 零阶保持（ZOH）**：`zero_order_hold(target_ts, t0, v0, max_gap_ns)`
  - 严格因果（`target_ts >= t0` 且 `target_ts - t0 <= max_gap_ns`），精确命中返回 `RAW`，其余返回 `ZOH`。
- **D04 四元数 SLERP**：`slerp_quaternion(q0, q1, alpha)` / `interpolate_slerp(target_ts, t0, q0, t1, q1, max_gap_ns)`
  - 自动单位化；`dot < 0` 时对 `q1` 取反保证最短球面路径；`dot > 1 - 1e-6` 时退化为 NLERP 避免除零。
- **D03 统一批量重采样 `TimeSeriesResampler`**：
  - 构造 `explicit TimeSeriesResampler(int64_t max_gap_ns)`（`< 0` 抛 `std::invalid_argument`）。
  - `resample(source, target_timestamps, mode)`：要求 `source` 非降序（无序抛 `std::invalid_argument`），批量输出带 `ResampleQuality` 标签的重采样序列。

---

## 5. 快速使用示例

```cpp
#include "include/sync/nearest_neighbor.hpp"
#include "include/sync/window_and_unique_matcher.hpp"
#include "include/sync/multi_stream_matcher.hpp"

#include <vector>

int main() {
    using namespace robo_sync;
    constexpr int64_t kMs = 1'000'000;

    std::vector<StampedSample<int>> imu = {{0, 1}, {10 * kMs, 2}, {20 * kMs, 3}, {30 * kMs, 4}};
    std::vector<int64_t> cam = {2 * kMs, 21 * kMs};

    // B03 有序批量匹配 + 统计
    BinarySearchNearestNeighborMatcher batch_matcher(5 * kMs);
    auto batch_res = batch_matcher.match_sorted_batch(imu, cam);
    SyncStats stats = compute_sync_stats(batch_res);

    // B05 闭区间窗口零拷贝视图 [10ms, 25ms]
    TimeWindowMatcher win_matcher;
    auto [win_begin, win_end] = win_matcher.find_window(imu, 20 * kMs, 10 * kMs, 5 * kMs);

    // B06 严格一对一全局最优匹配
    OneToOneBatchMatcher unique_matcher(5 * kMs);
    auto unique_res = unique_matcher.match(imu, cam);

    // B07 三路传感器流对齐（最大同步组数策略）
    MultiStreamSpanMatcher multi_matcher(15 * kMs);
    std::vector<std::vector<int64_t>> streams = {
        {0, 33 * kMs},
        {1 * kMs, 32 * kMs},
        {0, 10 * kMs, 20 * kMs, 30 * kMs}
    };
    auto synced = multi_matcher.match(
        streams, ConsumePolicy::StrictAllAdvance, MultiStreamObjective::MaxCardinality);

    (void)stats; (void)win_begin; (void)win_end; (void)unique_res; (void)synced;
    return 0;
}
```
