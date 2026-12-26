"""EuRoC MAV Python evaluation orchestrator & Markdown report generator.

Bridges C++ `euroc_eval` outputs (pipeline.json + metrics.json) and sampled
8-bit grayscale camera PNGs into `run_episode_pipeline`, adding:
- Hysteresis-based GT velocity -> motion Episode state machine adapter (F03)
- Streaming sampled PNG visual QA with explicit check coverage accounting (F06/F07)
- Per-axis IMU physical range & MAD anomaly auditing (E06/E07/E08)
- Reproducible Markdown report generation for real datasets & CI fixtures
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .episode_builder import analyze_exposure, compute_laplacian_variance
from .euroc_png import decode_gray8_png
from .pipeline_runner import PipelineConfig, PipelineReport, run_episode_pipeline
from .stats_and_anomaly import compute_basic_stats, detect_anomalies_mad

# Default physical limits for EuRoC ADIS16448 IMU axes (rad/s for gyro, m/s^2 for accel)
DEFAULT_EUROC_MODALITY_RANGES: Dict[str, Tuple[float, float]] = {
    "imu_wx": (-20.0, 20.0),
    "imu_wy": (-20.0, 20.0),
    "imu_wz": (-20.0, 20.0),
    "imu_ax": (-200.0, 200.0),
    "imu_ay": (-200.0, 200.0),
    "imu_az": (-200.0, 200.0),
}


@dataclass(frozen=True)
class VisualAuditSummary:
    camera_frames_total: int
    camera_frames_checked: int
    camera_frames_unchecked: int
    camera_check_coverage: float
    checked_indices: List[int]
    blurry_indices: List[int]
    bad_exposure_indices: List[int]
    filename_mismatch_indices: List[int]
    missing_image_indices: List[int]


@dataclass(frozen=True)
class EurocEvalResult:
    sequence: str
    pipeline_report: PipelineReport
    visual_summary: VisualAuditSummary
    motion_episode_mode: str
    report_markdown: str


def velocities_to_motion_states(
    gt_velocities: Sequence[Optional[Sequence[float]]],
    *,
    motion_start_speed_mps: float = 0.15,
    motion_stop_speed_mps: float = 0.08,
    min_motion_frames: int = 3,
    min_idle_frames: int = 3,
) -> List[str]:
    """Convert 3D GT linear velocities into hysteresis-filtered F03 EpisodeState names.

    Uses Euclidean speed norm ||v||_2 with dual thresholds (start >= stop) and
    consecutive-frame confirmation to avoid chatter on velocity noise.
    Missing (None) velocities are treated as non-moving.
    """
    if (
        not math.isfinite(motion_start_speed_mps)
        or not math.isfinite(motion_stop_speed_mps)
        or motion_stop_speed_mps < 0.0
        or motion_start_speed_mps < motion_stop_speed_mps
    ):
        raise ValueError("must satisfy 0 <= motion_stop_speed_mps <= motion_start_speed_mps")
    if (
        type(min_motion_frames) is not int
        or type(min_idle_frames) is not int
        or min_motion_frames < 1
        or min_idle_frames < 1
    ):
        raise ValueError("min_motion_frames and min_idle_frames must be integers >= 1")

    n = len(gt_velocities)
    speeds: List[Optional[float]] = []
    for i, vel in enumerate(gt_velocities):
        if vel is None:
            speeds.append(None)
            continue
        if len(vel) != 3:
            raise ValueError(f"gt_velocities[{i}] must have 3 components (vx, vy, vz)")
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            raise ValueError(f"gt_velocities[{i}] components must be finite")
        speeds.append(math.hypot(vx, vy, vz))

    states: List[str] = ["IDLE"] * n
    in_motion = False
    motion_cand_start: Optional[int] = None
    idle_cand_start: Optional[int] = None

    for i, spd in enumerate(speeds):
        is_above_start = spd is not None and spd >= motion_start_speed_mps
        is_below_stop = spd is None or spd <= motion_stop_speed_mps

        if not in_motion:
            if is_above_start:
                if motion_cand_start is None:
                    motion_cand_start = i
                if i - motion_cand_start + 1 >= min_motion_frames:
                    in_motion = True
                    states[motion_cand_start] = "START"
                    for k in range(motion_cand_start + 1, i + 1):
                        states[k] = "RUNNING"
                    motion_cand_start = None
                    idle_cand_start = None
            else:
                motion_cand_start = None
        else:
            if is_below_stop:
                if idle_cand_start is None:
                    idle_cand_start = i
                if i - idle_cand_start + 1 >= min_idle_frames:
                    # Close motion cleanly at the last active frame before the idle run
                    end_idx = idle_cand_start - 1
                    if end_idx >= 0:
                        states[end_idx] = "END"
                    for k in range(idle_cand_start, i + 1):
                        states[k] = "IDLE"
                    in_motion = False
                    idle_cand_start = None
                    motion_cand_start = None
                else:
                    states[i] = "RUNNING"
            else:
                idle_cand_start = None
                states[i] = "RUNNING"

    # Trim any unconfirmed trailing idle frames if still in motion at EOF
    if in_motion and idle_cand_start is not None:
        end_idx = idle_cand_start - 1
        if end_idx >= 0:
            states[end_idx] = "END"
        for k in range(idle_cand_start, n):
            states[k] = "IDLE"

    return states


def audit_euroc_camera_frames(
    mav0_dir: Optional[Path],
    timestamps_ns: Sequence[int],
    filenames: Sequence[str],
    *,
    image_stride: int = 10,
    max_images: int = 100,
    blur_threshold: float = 100.0,
) -> VisualAuditSummary:
    """Stream-audit sampled cam0 8-bit grayscale PNGs with explicit coverage accounting.

    Only actually checked frames receive F06/F07 verdicts; unchecked frames are
    explicitly reported as unchecked rather than marked visually passed.
    """
    if type(image_stride) is not int or image_stride < 1:
        raise ValueError("image_stride must be an integer >= 1")
    if type(max_images) is not int or max_images < 0:
        raise ValueError("max_images must be an integer >= 0")

    total = len(filenames)
    if len(timestamps_ns) != total:
        raise ValueError("camera_filenames length must match target_timestamps_ns")

    if mav0_dir is None or max_images == 0 or total == 0:
        return VisualAuditSummary(
            camera_frames_total=total,
            camera_frames_checked=0,
            camera_frames_unchecked=total,
            camera_check_coverage=0.0,
            checked_indices=[],
            blurry_indices=[],
            bad_exposure_indices=[],
            filename_mismatch_indices=[],
            missing_image_indices=[],
        )

    cam0_data_dir = Path(mav0_dir) / "cam0" / "data"
    checked: List[int] = []
    blurry: List[int] = []
    bad_exp: List[int] = []
    mismatched_names: List[int] = []
    missing_imgs: List[int] = []

    candidates = list(range(0, total, image_stride))
    if len(candidates) <= max_images:
        selected_indices = candidates
    elif max_images == 1:
        selected_indices = [candidates[0]]
    else:
        selected_indices = [
            candidates[round(i * (len(candidates) - 1) / (max_images - 1))]
            for i in range(max_images)
        ]

    for idx in selected_indices:
        fname = filenames[idx]
        ts = timestamps_ns[idx]
        if not fname.startswith(f"{ts}."):
            mismatched_names.append(idx)
        img_path = cam0_data_dir / fname
        if not img_path.is_file():
            missing_imgs.append(idx)
            continue
        decoded = decode_gray8_png(img_path)
        blur_rep = compute_laplacian_variance(decoded.pixels, blur_threshold=blur_threshold)
        exp_rep = analyze_exposure(decoded.pixels)
        checked.append(idx)
        if blur_rep.is_blurry:
            blurry.append(idx)
        if exp_rep.is_bad_exposure:
            bad_exp.append(idx)

    cov = (len(checked) / total) if total > 0 else 0.0
    return VisualAuditSummary(
        camera_frames_total=total,
        camera_frames_checked=len(checked),
        camera_frames_unchecked=total - len(checked),
        camera_check_coverage=cov,
        checked_indices=checked,
        blurry_indices=blurry,
        bad_exposure_indices=bad_exp,
        filename_mismatch_indices=mismatched_names,
        missing_image_indices=missing_imgs,
    )


def render_euroc_markdown_report(
    metrics: Mapping[str, Any],
    pipeline_report: PipelineReport,
    visual: VisualAuditSummary,
    motion_episode_mode: str,
    imu_axis_diagnostics: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> str:
    """Render a reproducible, resume-ready Markdown evaluation report."""
    lines: List[str] = []
    seq = metrics.get("sequence", pipeline_report.scenario)
    cfg = metrics.get("config", {})
    lines.append(f"# EuRoC MAV 数据集实战评测报告（`{seq}`）\n")
    lines.append(f"- 版本：`{metrics.get('version', 'v0.8.0')}`")
    lines.append(f"- 数据目录：`{metrics.get('mav0_dir', '')}`")
    lines.append(
        f"- 评测参数：`sync_tol={cfg.get('sync_tol_ms')} ms`、`max_gap={cfg.get('max_gap_ms')} ms`、"
        f"`bench_runs={cfg.get('bench_runs')}`"
    )
    lines.append(
        f"- 总体准入结论：**{'PASS' if pipeline_report.passed_gate else 'FAIL'}** "
        f"（F04 完整率门禁：`{pipeline_report.completeness.passed_gate}`，B07 同步门禁：`{pipeline_report.sync_gate_passed}`）\n"
    )

    # 1. A01-A06 Stream QA
    lines.append("## 1. 真实传感器时间质量分析（A01–A06）\n")
    lines.append(
        "| 流名称 | 样本数 | 实测频率 (Hz) | 平均间隔 (ms) | RMS 偏差 (ms) | 最大偏差 (ms) | 回退 | 重复 | 估算丢帧 | A05 峰值丢帧率 | A06 丢弃 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in metrics.get("streams_qa", []):
        a06_drop = s["a06_dropped_late"] + s["a06_dropped_overflow"]
        lines.append(
            f"| `{s['stream_name']}` | {s['total_samples']} | {s['actual_freq_hz']:.3f} | "
            f"{s['mean_interval_ms']:.3f} | {s['rms_deviation_ms']:.4f} | {s['max_deviation_ms']:.4f} | "
            f"{s['backward_jumps']} | {s['duplicates']} | {s['estimated_dropped_frames']} | "
            f"{s['peak_sliding_drop_rate'] * 100.0:.2f}% | {a06_drop} |"
        )
    lines.append(
        "\n> 口径说明：`RMS 偏差` 为 `TemporalQualityAnalyzer::jitter_std_ms`，表示相对标称周期的均方根偏差。\n"
    )

    # 2. B01-B07 Sync & Throughput
    sync = metrics.get("sync", {})
    bm = sync.get("b01_b02_b03_benchmark", {})
    ci = sync.get("cam0_imu_nearest_ms", {})
    st = sync.get("stereo_b03_ms", {})
    win = sync.get("b05_half_open_imu_windows", {})
    b07 = sync.get("b07_strict", {})
    ca = sync.get("camera_anchored", {})

    lines.append("## 2. 多传感器时间同步与吞吐对拍（B01–B07）\n")
    lines.append("### 2.1 B01 / B02 / B03 公平性能对拍（`cam0 → imu0`）\n")
    lines.append("| 算法 | 规模（ref × query） | 中位耗时 (ms) | 相对 B01 加速比 | 输出一致 |")
    lines.append("|---|---|---:|---:|---|")
    scale = f"{bm.get('ref_count', 0)} × {bm.get('query_count', 0)}"
    parity = "PASS" if bm.get("parity_ok") else "FAIL"
    lines.append(f"| B01 线性扫描 | {scale} | {bm.get('b01_median_ms', 0.0):.4f} | 1.00× | {parity} |")
    lines.append(
        f"| B02 二分查找 | {scale} | {bm.get('b02_median_ms', 0.0):.4f} | "
        f"{bm.get('speedup_b02_vs_b01', 0.0):.2f}× | {parity} |"
    )
    lines.append(
        f"| B03 双指针批量 | {scale} | {bm.get('b03_median_ms', 0.0):.4f} | "
        f"{bm.get('speedup_b03_vs_b01', 0.0):.2f}× | {parity} |\n"
    )

    lines.append("### 2.2 同步误差分布、B05 窗口与 B07 双口径覆盖率\n")
    lines.append("| 指标 | 口径说明 | 结果 |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Camera-IMU 最近邻时间差 | B03 (`tol={bm.get('tolerance_ms')} ms`) | "
        f"mean={ci.get('mean', 0.0):.4f} ms, P50={ci.get('p50', 0.0):.4f} ms, "
        f"P95={ci.get('p95', 0.0):.4f} ms, P99={ci.get('p99', 0.0):.4f} ms, max={ci.get('max', 0.0):.4f} ms |"
    )
    if sync.get("stereo_available"):
        lines.append(
            f"| 双目触发偏差 (`cam0 ↔ cam1`) | B03 / B06 一对一 | "
            f"P99={st.get('p99', 0.0):.4f} ms, max={st.get('max', 0.0):.4f} ms, B06 匹配={sync.get('stereo_b06_matched', 0)} |"
        )
    lines.append(
        f"| B05 相邻相机帧间 IMU 窗 | 半开区间 `[t_i, t_i+1)` 无重复计边 | "
        f"min={win.get('min_imu', 0)}, median={win.get('median_imu', 0.0):.1f}, "
        f"mean={win.get('mean_imu', 0.0):.2f}, max={win.get('max_imu', 0)}, "
        f"不足 {win.get('expected_min_per_window', 10)} 帧窗数={win.get('underfilled_windows', 0)}/{win.get('window_count', 0)} |"
    )
    b07_span = b07.get("span_ms", {})
    lines.append(
        f"| **B07 严格多路（覆盖上界）** | `{b07.get('policy')}`, `tol={b07.get('tolerance_ms')} ms`, 分母=`cam0` ({b07.get('denominator_cam0_frames')}) | "
        f"**{b07.get('matched_groups')}/{b07.get('denominator_cam0_frames')} ({b07.get('coverage', 0.0) * 100.0:.2f}%)**, "
        f"span mean={b07_span.get('mean', 0.0):.4f} ms, P99={b07_span.get('p99', 0.0):.4f} ms |"
    )
    b07_gms = sync.get("b07_greedy_min_span")
    if b07_gms:
        gms_span = b07_gms.get("span_ms", {})
        lines.append(
            f"| **B07 严格多路（最小跨度）** | `{b07_gms.get('policy')}`, `tol={b07_gms.get('tolerance_ms')} ms`, 分母=`cam0` ({b07_gms.get('denominator_cam0_frames')}) | "
            f"**{b07_gms.get('matched_groups')}/{b07_gms.get('denominator_cam0_frames')} ({b07_gms.get('coverage', 0.0) * 100.0:.2f}%)**, "
            f"span mean={gms_span.get('mean', 0.0):.6f} ms, P99={gms_span.get('p99', 0.0):.6f} ms, max={gms_span.get('max', 0.0):.6f} ms |"
        )
    lines.append(
        f"| **相机锚定覆盖率** | 允许 IMU/GT 高频帧复用 (`cam0` 锚定) | "
        f"IMU={ca.get('imu_coverage', 0.0) * 100.0:.2f}%, GT={ca.get('gt_coverage', 0.0) * 100.0:.2f}%, "
        f"联合={ca.get('joint_coverage', 0.0) * 100.0:.2f}% |"
    )
    lines.append(
        f"| **GT 有效插值覆盖率** | D01/D04 在 `max_gap={cfg.get('max_gap_ms')} ms` 内可插值比例 | "
        f"{ca.get('gt_interpolation_valid', 0)}/{b07.get('denominator_cam0_frames', 0)} "
        f"({ca.get('gt_interpolation_coverage', 0.0) * 100.0:.2f}%) |\n"
    )

    # 3. C01-C03 Clock Experiments
    clk = metrics.get("clock_experiments", {})
    exp_a = clk.get("experiment_a_raw_pairing_trend", {})
    lines.append("## 3. 时钟一致性分析与可控扰动恢复（C01–C03）\n")
    lines.append(
        f"- **实验 A（原始时间戳配对趋势，不宣称为硬件漂移）**：配对数 `{exp_a.get('pair_count', 0)}`，"
        f"配对趋势 `{exp_a.get('trend_ppm', 0.0):.3f} ppm`，拟合 RMSE `{exp_a.get('rmse_ms', 0.0):.4f} ms`。\n"
    )
    lines.append("### 实验 B：可控时钟扰动恢复（70% 校准集拟合 + 30% 独立外推验证集）\n")
    lines.append(
        "| 实验组 | 方法 | 注入偏移 (ms) | 恢复误差 (ms) | 注入漂移 (ppm) | 漂移误差 (ppm) | 噪声 σ (ms) | 校准前 RMSE (ms) | 训练集 RMSE (ms) | 独立验证集 RMSE (ms) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in clk.get("experiment_b_perturbation_recovery", []):
        lines.append(
            f"| `{c['name']}` | {c['method']} | {c['injected_offset_ms']:+.2f} | {c['offset_error_ms']:.6f} | "
            f"{c['injected_drift_ppm']:+.2f} | {c['drift_error_ppm']:.6f} | "
            f"{c.get('injected_noise_std_ms', 0.0):.3f} | {c['pre_calib_rmse_ms']:.4f} | "
            f"{c['train_rmse_ms']:.6f} | {c['val_rmse_ms']:.6f} |"
        )
    lines.append("")

    # 4. D01/D04 Two-Fold Hold-out
    ho = metrics.get("holdout_pose_interpolation", {})
    lines.append("## 4. 双折留一位姿插值一致性实验（D01 位置线性 / D04 四元数 SLERP）\n")
    lines.append(
        f"- GT 来源：`{ho.get('gt_source', 'none')}`，Fold A={ho.get('fold_a_evaluated', 0)} 帧，Fold B={ho.get('fold_b_evaluated', 0)} 帧（仅统计左右均有有效邻居的样本）。"
    )
    lines.append(f"- 解释边界：{ho.get('scope_note', '')}\n")
    lines.append("| 维度 | 有效样本 | D05 拒绝 | Mean | P50 | P95 | P99 | Max | RMSE |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    if ho.get("position_available"):
        pe = ho.get("position_error_mm", {})
        lines.append(
            f"| D01 位置误差 (mm) | {ho.get('valid_position_samples', 0)} | {ho.get('rejected_position_d05', 0)} | "
            f"{pe.get('mean', 0.0):.4f} | {pe.get('p50', 0.0):.4f} | {pe.get('p95', 0.0):.4f} | "
            f"{pe.get('p99', 0.0):.4f} | {pe.get('max', 0.0):.4f} | {pe.get('rmse', 0.0):.4f} |"
        )
    if ho.get("orientation_available"):
        oe = ho.get("orientation_error_deg", {})
        lines.append(
            f"| D04 姿态误差 (deg) | {ho.get('valid_orientation_samples', 0)} | {ho.get('rejected_orientation_d05', 0)} | "
            f"{oe.get('mean', 0.0):.5f} | {oe.get('p50', 0.0):.5f} | {oe.get('p95', 0.0):.5f} | "
            f"{oe.get('p99', 0.0):.5f} | {oe.get('max', 0.0):.5f} | {oe.get('rmse', 0.0):.5f} |"
        )
    lines.append("")

    # 5. Python QA, Visual Coverage & Motion Episodes (E06-E08 + F01-F07)
    lines.append("## 5. Python 质检、视觉抽检覆盖率与运动 Episode 构建（E01–E08 / F01–F07）\n")
    if imu_axis_diagnostics:
        lines.append("### 5.1 IMU 各轴独立统计与异常诊断（E01–E03 / E06 / E07）\n")
        lines.append("| 轴 | 有效样本 | 均值 | 中位数 | P95 | P99 | 超量程数 (E07) | MAD 极端机动/尖峰数 (E06, 诊断) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for axis_name, diag in imu_axis_diagnostics.items():
            lines.append(
                f"| `{axis_name}` | {diag['count']} | {diag['mean']:.4f} | {diag['median']:.4f} | "
                f"{diag['p95']:.4f} | {diag['p99']:.4f} | {diag['range_violations']} | {diag['mad_flags']} |"
            )
        lines.append("")
    span_desc = (
        f"，抽检帧区间 `[{visual.checked_indices[0]}..{visual.checked_indices[-1]}]`"
        if visual.checked_indices
        else ""
    )
    lines.append(
        f"- **视觉质检覆盖率（F06/F07）**：已抽检 `{visual.camera_frames_checked}/{visual.camera_frames_total}` 帧"
        f"（覆盖率 `{visual.camera_check_coverage * 100.0:.2f}%`{span_desc}，未评估帧 `{visual.camera_frames_unchecked}` 帧不计为视觉合格）；"
        f"模糊帧 `{len(visual.blurry_indices)}`（`{visual.blurry_indices}`），异常曝光帧 `{len(visual.bad_exposure_indices)}`（`{visual.bad_exposure_indices}`）。"
    )
    lines.append(
        f"- **多模态联合完整率（F04）**：`{pipeline_report.completeness.joint_valid_frames}/{pipeline_report.total_frames}` "
        f"（`{pipeline_report.completeness.joint_completeness_rate * 100.0:.2f}%`），不达标模态：`{pipeline_report.completeness.failed_modalities}`。"
    )
    lines.append(
        f"- **有效片段（F01/F02）**：硬切断 `{len(pipeline_report.hard_cut_segments)}` 处，提取有效片段 `{len(pipeline_report.valid_segments)}` 段："
        f"`{[(s.start_idx, s.end_idx) for s in pipeline_report.valid_segments]}`。"
    )
    lines.append(
        f"- **运动 Episode（F03，模式：`{motion_episode_mode}`）**：共 `{len(pipeline_report.episodes)}` 段：\n"
    )
    if pipeline_report.episodes:
        lines.append("| Episode ID | 区间 `[start, end)` | 帧数 | 时长 (s) | 触发原因 |")
        lines.append("|---:|---|---:|---:|---|")
        for ep in pipeline_report.episodes:
            dur_s = (ep.duration_ns or 0) / 1e9
            lines.append(
                f"| {ep.episode_id} | `[{ep.start_idx}, {ep.end_idx})` | {ep.end_idx - ep.start_idx} | "
                f"{dur_s:.3f} | `{ep.trigger_reason}` |"
            )
    else:
        lines.append("- 无可用运动 Episode（准入未通过或有效运动帧数不足）。")
    lines.append("")
    return "\n".join(lines)


def run_euroc_evaluation(
    pipeline_json_path: Path,
    metrics_json_path: Path,
    *,
    mav0_dir: Optional[Path] = None,
    out_report_md: Optional[Path] = None,
    image_stride: int = 10,
    max_images: int = 100,
    blur_threshold: float = 100.0,
    motion_start_speed_mps: float = 0.15,
    motion_stop_speed_mps: float = 0.08,
    min_motion_frames: int = 3,
    min_idle_frames: int = 3,
    min_modality_completeness: float = 0.85,
    min_joint_completeness: float = 0.85,
    min_sync_match_rate: float = 0.85,
    bridge_short_gaps: bool = False,
) -> EurocEvalResult:
    """Execute Python QA, sampled PNG checks, F03 motion slicing, and Markdown reporting."""
    payload = json.loads(Path(pipeline_json_path).read_text(encoding="utf-8"))
    metrics = json.loads(Path(metrics_json_path).read_text(encoding="utf-8"))

    ts = payload["target_timestamps_ns"]
    filenames = payload.get("camera_filenames", [])
    visual = audit_euroc_camera_frames(
        mav0_dir,
        ts,
        filenames,
        image_stride=image_stride,
        max_images=max_images,
        blur_threshold=blur_threshold,
    )

    # F03 GT linear-velocity hysteresis adapter -> episode_states
    gt_velocities = payload.get("gt_velocities")
    if gt_velocities is not None:
        episode_states = velocities_to_motion_states(
            gt_velocities,
            motion_start_speed_mps=motion_start_speed_mps,
            motion_stop_speed_mps=motion_stop_speed_mps,
            min_motion_frames=min_motion_frames,
            min_idle_frames=min_idle_frames,
        )
        motion_mode = (
            f"gt_velocity_hysteresis(start={motion_start_speed_mps}m/s,"
            f"stop={motion_stop_speed_mps}m/s)"
        )
    else:
        episode_states = ["RUNNING"] * len(ts)
        if ts:
            episode_states[0] = "START"
        if len(ts) >= 2:
            episode_states[-1] = "END"
        motion_mode = "fallback_full_sequence_no_gt_velocity"

    enriched_payload = dict(payload)
    enriched_payload["episode_states"] = episode_states

    present_mods = tuple(payload["modalities"].keys())
    imu_axes = tuple(m for m in ("imu_wx", "imu_wy", "imu_wz", "imu_ax", "imu_ay", "imu_az") if m in present_mods)
    cfg = PipelineConfig(
        mad_threshold=5.0,
        max_gap_ns=150_000_000,
        min_segment_frames=1,
        min_episode_frames=min_motion_frames,
        min_modality_completeness=min_modality_completeness,
        min_joint_completeness=min_joint_completeness,
        min_sync_match_rate=min_sync_match_rate,
        min_multi_stream_groups=1,
        required_modalities=present_mods,
        blur_threshold=blur_threshold,
        require_unique_source=True,
        bridge_short_gaps=bridge_short_gaps,
        # Hard gating uses per-axis E07 physical ranges + E08 NaN/Inf; E06 MAD is reported
        # per-axis as non-blocking diagnostic so agile flight maneuvers are not falsely dropped.
        anomaly_modalities=(),
        range_modalities=(),
        modality_ranges={k: v for k, v in DEFAULT_EUROC_MODALITY_RANGES.items() if k in present_mods},
        precomputed_blurry_indices=tuple(visual.blurry_indices),
        precomputed_bad_exposure_indices=tuple(visual.bad_exposure_indices),
    )

    rep = run_episode_pipeline(enriched_payload, config=cfg)

    # Per-axis E01-E03 + E06 MAD diagnostic summary (keeps gyro & accel distributions strictly separate)
    imu_axis_diag: Dict[str, Dict[str, Any]] = {}
    for axis in imu_axes:
        raw_vals = [float(v) if v is not None else math.nan for v in payload["modalities"][axis]["values"]]
        stats = compute_basic_stats(raw_vals)
        mad_rep = detect_anomalies_mad(raw_vals, threshold=5.0)
        rc = rep.modality_results[axis].range_check
        range_viol = len(rc.below_min_indices) + len(rc.above_max_indices) if rc is not None else 0
        imu_axis_diag[axis] = {
            "count": stats.count,
            "mean": stats.mean,
            "median": stats.median,
            "p95": stats.p95,
            "p99": stats.p99,
            "range_violations": range_viol,
            "mad_flags": len(mad_rep.anomaly_indices),
        }

    md = render_euroc_markdown_report(metrics, rep, visual, motion_mode, imu_axis_diag)

    if out_report_md is not None:
        out_p = Path(out_report_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")

    return EurocEvalResult(
        sequence=str(metrics.get("sequence", rep.scenario)),
        pipeline_report=rep,
        visual_summary=visual,
        motion_episode_mode=motion_mode,
        report_markdown=md,
    )


def _cli() -> int:
    parser = argparse.ArgumentParser(description="EuRoC MAV Python QA & Markdown report runner")
    parser.add_argument("--pipeline-json", required=True, type=Path)
    parser.add_argument("--metrics-json", required=True, type=Path)
    parser.add_argument("--mav0", type=Path, default=None)
    parser.add_argument("--out-report", required=True, type=Path)
    parser.add_argument("--image-stride", type=int, default=10)
    parser.add_argument("--max-images", type=int, default=100)
    parser.add_argument("--blur-threshold", type=float, default=100.0)
    parser.add_argument("--motion-start-speed-mps", type=float, default=0.15)
    parser.add_argument("--motion-stop-speed-mps", type=float, default=0.08)
    parser.add_argument("--min-motion-frames", type=int, default=3)
    parser.add_argument("--min-idle-frames", type=int, default=3)
    args = parser.parse_args()

    res = run_euroc_evaluation(
        args.pipeline_json,
        args.metrics_json,
        mav0_dir=args.mav0,
        out_report_md=args.out_report,
        image_stride=args.image_stride,
        max_images=args.max_images,
        blur_threshold=args.blur_threshold,
        motion_start_speed_mps=args.motion_start_speed_mps,
        motion_stop_speed_mps=args.motion_stop_speed_mps,
        min_motion_frames=args.min_motion_frames,
        min_idle_frames=args.min_idle_frames,
    )
    print(
        f"EuRoC Python report generated: sequence={res.sequence}, "
        f"passed_gate={res.pipeline_report.passed_gate}, "
        f"checked_imgs={res.visual_summary.camera_frames_checked}/{res.visual_summary.camera_frames_total}, "
        f"episodes={len(res.pipeline_report.episodes)}, report={args.out_report}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
