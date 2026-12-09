# 版本说明 (CHANGELOG)

本文件记录 `robo_data_engine` 各版本的修改区域、变更摘要及验证基线，采用语义化版本号（`MAJOR.MINOR.PATCH`）进行管理，便于版本追踪与快捷回滚。

---

## [v0.1.0] - 2026-12-09（当前基线版本）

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
