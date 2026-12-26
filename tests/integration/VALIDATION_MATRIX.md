# 全链路验证矩阵（L1–L4 & T01–T11 + COMBO）

本文档定义 `robo_data_engine` 从 Phase 1 到 Phase 5 全链路串联后的 **四级验证体系（L1–L4）** 与 **T01–T11 + COMBO 故障注入验证矩阵**，以及 C++ 到 Python 的 JSON 数据契约（`schema_version: 1`）。

---

## 1. 四级验证体系（L1–L4）

| 验证级别 | 定位 | 载体与运行方式 |
|---|---|---|
| **L1 边界与契约** | 非法输入、极值溢出、迭代器/类型契约、数值精度边界 | 原有 9 个 C++ CTest 套件（`-L L1`）+ Python 49 项单元测试与 JSON 契约测试 |
| **L2 正常功能** | 干净数据下各单模块及 T01 全阶段基线正确性 | 原有 9 个 C++ CTest 套件（`-L L2`）+ `pipeline.L3.T01` + Python 正常功能单测 |
| **L3 单故障模块链** | C++ 侧故障注入器驱动 `A01–A06 → C01–C03 → D01–D05 → B01–B07` 量化断言 | `ctest --test-dir build-tests -L L3`（12 个独立套件：`pipeline.L3.T01`..`T11` + `COMBO`） |
| **L4 端到端全链路** | C++ `pipeline_harness` 导出 JSON → Python `run_episode_pipeline`（`E06/E07/E08 → F05 → F04 → F02/F01 → F03` + `F06/F07`）完整校验 | `ctest --test-dir build-tests -L L4`（`pipeline.L4.e2e`，强制设置 `ROBO_REQUIRE_HARNESS=1`） |

---

## 2. T01–T11 + COMBO 故障注入矩阵

基础采集基准：10 s 时长（Unix 纳秒纪元 `1,700,000,000,000,000,000 ns` 起步）、100 Hz 关节状态（解析正弦）、200 Hz IMU 单位四元数（恒角速度 Z 轴旋转）、30 Hz 相机统一目标时间轴（300 帧）；跨平台确定性随机数采用自实现 `SplitMix64`。

| 场景 | 固定种子 | 故障注入 | L3 验收标准（C++） | L4 验收标准（Python） |
|---|---|---|---|---|
| **T01 正常采集** | `1001` | 无 | A01–A04 频率精确 `100.0 Hz`、0 丢帧/回退/重复/抖动；A05 滑窗 `100 Hz` / `0` 丢帧率；B01/B02/B03 三者完全一致；B05 `±15 ms` 窗口返回 3 帧；B06 一对一唯一匹配 300 帧；B07 对齐 300 组 | 全部 `RAW`/`INTERPOLATED`；F01 仅 1 段 `[0, 300)`；F04 与同步准入通过；F03 输出 1 个 Episode `[0, 300)` |
| **T02 随机延迟** | `1002` | 时间戳截断高斯抖动（±2.4 ms ≤ ±3 ms，间隔 RMS ≈ 1 ms） | A04 `jitter_std_ms` 落于 `[0.8, 1.2] ms`，丢帧 0，保持单调；B01/B02/B03 三者完全一致 | F02 无硬切断，F04 与同步准入通过，1 个 Episode |
| **T03 乱序** | `1003` | 15 ms 窗口内相邻帧随机交换 | A01 `backward_jump_indices` 精确匹配注入位置；A06（20 ms 缓冲）0 丢帧且逐帧还原 T01 | 与 T01 输出完全一致 |
| **T04 随机丢包** | `1004` | 50 帧（5%）孤立单帧丢失 | A04 `estimated_dropped_frames == 50`；A05 滑窗基于真实间隔检出 `local_drop_rate > 0`；D05（≤ 25 ms）全部成功插值 | 质量标签含 `INTERPOLATED`、无 `MISSING`；F02 无硬切断；F04 与同步准入通过 |
| **T05 连续中断** | `1005` | 300 ms 连续断流（丢 29 帧） | A04 报 1 个 `300 ms` 间隙、估算丢 29 帧；A05 断流在窗内时 `local_drop_rate > 0` 且恢复后归 `0`；B05 断流中点窗口为空；B07 匹配 292/300 帧；D05 将 `[121..128]` 标为 `INVALID_GAP` | F05 标 `MISSING`；F02 硬切断 1 次；F01 与 F03 均精确切成 `[0, 121)`、`[129, 300)` 共 2 段 |
| **T06 重复数据** | `1006` | 20 帧（2%）重复样本 | A02 检出率 100%（索引精确匹配）；去重后与 T01 逐帧一致 | 与 T01 输出完全一致 |
| **T07 固定偏移** | `1007` | 从时钟 `+50 ms` 固定偏移 | 校准前 B03 与 B06 匹配率均为 0%；C01 补偿后 B03 与 B06 唯一一对一匹配率 100%、误差 0 | F04 与同步准入通过，1 段 `[0, 300)` |
| **T08 时钟漂移** | `1008` | `+250 ppm` 漂移 + `σ = 0.2 ms` 噪声 | C02 斜率误差 `< 1e-5`、RMSE 落于 `[0.14, 0.26] ms`；C03 校准后 P99 误差 `< 1.0 ms` | F04 与同步准入通过，1 个 Episode |
| **T09 数值尖峰** | `1009` | 5 个单点尖峰（`+3.2`）+ 1 次真实阶跃（`+0.4`） | 时间 QA 与多路同步不受影响 | E06 MAD 召回率 100%、误报率 ≤ 1%；F05 标 `OUTLIER`；严格掩码剔除；F01 桥接短缺口保留 1 段 `[0, 300)`，1 个 Episode |
| **T10 多频重采样** | `1010` | 100 Hz 关节 + 200 Hz IMU + 10 Hz Action → 30 Hz 轴 | Linear 最大误差 `< 1e-3`；SLERP 最大角度误差 `< 1e-6 rad`；ZOH 严格因果；质量计数精确（100 RAW + 200 INTERP/ZOH） | 三模态全部通过 F05 `require_unique_source=True`；F04 与同步准入通过 |
| **T11 多路不同步** | `1011` | IMU 注入 `+80 ms` 偏移（40 ms 突发窗、容差 20 ms） | 对照组匹配 `> 0`，故障组 B07 输出 `0` 组（`match_rate = 0.0`）；IMU 重采样全为 `INVALID_GAP` | F04 联合完整率 0.0 且同步门禁失败，`passed_gate = False`，F01 与 F03 均输出空 `[]` |
| **COMBO 组合故障** | `2026` | 同时注入 T02 + T04 + T05 + T08 + T09 | 校准斜率误差 `< 1e-5`、P99 `< 1 ms`、单调性恢复、B07（15 ms 容差）匹配 292/300 帧、精确输出 `[121..129]` `INVALID_GAP` | 准确检出 4 个尖峰与 9 帧断流；F02 硬切断 1 次；F01 与 F03 均精确输出 `[0, 121)` 与 `[130, 300)` 共 2 段；F04 与同步准入通过 |

---

## 3. C++ → Python JSON 数据契约（`schema_version: 1`）

- 必填顶层字段：`schema_version`、`scenario`、`seed`、`target_timestamps_ns`、`modalities`、`qa`、`calibration`、`sync`。
- `sync.match_rate` 统一定义为 B07 多路同步在目标帧数上的覆盖率：`multi_stream_groups / len(target_timestamps_ns)`。
- `expected` 仅供测试断言使用，生产流水线 `run_episode_pipeline()` 不读取 `expected`。

```json
{
  "schema_version": 1,
  "scenario": "T01",
  "seed": 1001,
  "target_timestamps_ns": [1700000000000000000],
  "modalities": {
    "joint_state": { "quality": ["RAW"], "values": [0.0] },
    "imu": { "quality": ["RAW"], "values": [1.0] }
  },
  "episode_states": ["START"],
  "camera_frame_checks": [
    { "frame_idx": 0, "gray_image": [[100, 120, 100, 120]] }
  ],
  "qa": { "total_samples": 1001, "is_monotonic": true, "backward_jumps": 0, "duplicates": 0, "actual_freq_hz": 100.0, "jitter_std_ms": 0.0, "estimated_dropped_frames": 0, "drop_gap_count": 0 },
  "calibration": { "applied": false, "slope": 1.0, "drift_ppm": 0.0, "rmse_ms": 0.0 },
  "sync": { "matched_count": 1001, "match_rate": 1.0, "p99_error_ms": 0.0, "max_error_ms": 0.0, "multi_stream_groups": 300 },
  "expected": { "required_modalities": ["joint_state", "imu"], "passed_gate": true, "hard_cut_count": 0, "valid_segment_count": 1, "valid_segments": [[0, 300]], "episode_count": 1, "spike_indices": [], "missing_indices": [], "exact_match_t01": false, "require_unique_source": true, "bridge_short_gaps": false }
}
```

---

## 4. 一键运行方式

```bash
# 运行完整 L1-L4 流水线验证并生成 Markdown 报告
./scripts/run_pipeline_validation.sh

# 按级别选择运行 CTest（--no-tests=error 防止空集合静默返回 0）
ctest --test-dir build-tests -L L1 --no-tests=error --output-on-failure
ctest --test-dir build-tests -L L3 --no-tests=error --output-on-failure
ctest --test-dir build-tests -L L4 --no-tests=error --output-on-failure --verbose

# 按故障编号选择运行
ctest --test-dir build-tests -L T05 --output-on-failure
```
