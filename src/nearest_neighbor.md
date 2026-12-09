数据全流程业务逻辑


![alt text](mermaid-diagram.svg)
图例：🔵 调用入口 ｜ ⚪ 胶水转发 ｜ 🟢 核心计算 ｜ 🟠 边界校验（虚线框为 main.cpp 未调用的公共校验接口）

逻辑流程：
参数初始化：构造匹配器时传入时间容差 tolerance_ns，通过 validate_tolerance 校验非负，确保后续有效性判定合法。
零拷贝数据接入：支持直接传入原始 int64_t 序列或 StampedSample<T> 等业务容器，借助 DefaultTimestampProj 在遍历时按需读取纳秒时间戳，避免额外拷贝时间戳数组。
分场景最近邻对齐：
无序序列（B01）：线性扫描全量数据，遇到精确匹配（时间差为 0）提前退出；
有序单次查询（B02）：通过 std::lower_bound 定位并对比左右邻居，遇到重复时间戳平台时回退至首次出现位置；
有序批量对齐（B03）：参考与查询双指针单调推进，一次遍历完成全部匹配。 (三种策略在等距平局时均统一保留较小下标，保证结果语义一致。)
安全结果封装：使用无符号差值 safe_abs_diff 规避极值时间戳相减的溢出风险，再由 make_match_result 完成 int64_t 饱和截断与容差校验（生成 is_valid、下标及时间差）。
同步质量评估：compute_sync_stats 汇总批量 MatchResult，输出总匹配率（match_rate）、有效匹配平均误差（mean_abs_error_ms）及 P99 误差（p99_abs_error_ms），用于算法精度与性能评估。

