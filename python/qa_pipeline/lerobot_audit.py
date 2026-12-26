"""LeRobot v2.0 / v2.1 embodied dataset audit orchestrator & tiered admission engine.

Bridges:
1. Python metadata/tabular loader (`lerobot_loader.py`) & container-only MP4 inspector (`mp4_inspector.py`)
2. C++ `lerobot_eval` (`A01-A05` temporal quality + `D01` linear state / `D02` causal ZOH action resampling)
3. Python embodied QA (`E01-E03` raw stats cross-check, per-dim `E07`/`E08`/`E09`, velocity-based static
   ratios, `F01-F05` valid segmentation) and two-tier admission (`balanced` / `strict` / `custom`)
4. Reproducible `audit_manifest.json` + `report.md` generation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .episode_builder import (
    STRICT_REJECT_MASK,
    FrameQualityFlag,
    compute_multimodal_completeness,
    extract_valid_segments,
    flags_to_valid_mask,
    generate_frame_quality_flags,
)
from .lerobot_loader import (
    LeRobotDatasetMeta,
    LeRobotEpisodeData,
    load_lerobot_dataset_meta,
    load_lerobot_episode,
)
from .mp4_inspector import Mp4AuditResult, audit_mp4_container
from .stats_and_anomaly import (
    check_physical_range,
    compute_basic_stats,
    detect_rate_of_change,
)

ALL_REASON_CODES: Set[str] = {
    "NON_FINITE",
    "TIMESTAMP_BACKWARD",
    "VIDEO_FRAME_MISMATCH",
    "VIDEO_CORRUPT",
    "VIDEO_MISSING",
    "UNSUPPORTED_VIDEO_FORMAT",
    "OUT_OF_RANGE",
    "LOW_COMPLETENESS",
    "DIMENSION_MISMATCH",
    "STRUCTURAL_ERROR",
    "ACTION_RATE_SPIKE",
    "SEVERE_ACTION_RATE_SPIKE",
    "EXCESSIVE_STATIC_RATIO",
    "STATS_MISMATCH",
    "MISSING_LIMITS",
    "ZOH_CAUSALITY_VIOLATION",
}

BALANCED_BLOCKING_REASONS: Set[str] = {
    "NON_FINITE",
    "TIMESTAMP_BACKWARD",
    "VIDEO_FRAME_MISMATCH",
    "VIDEO_CORRUPT",
    "VIDEO_MISSING",
    "OUT_OF_RANGE",
    "LOW_COMPLETENESS",
    "DIMENSION_MISMATCH",
    "STRUCTURAL_ERROR",
    "SEVERE_ACTION_RATE_SPIKE",
    "STATS_MISMATCH",
    "ZOH_CAUSALITY_VIOLATION",
}

STRICT_BLOCKING_REASONS: Set[str] = BALANCED_BLOCKING_REASONS | {
    "ACTION_RATE_SPIKE",
    "EXCESSIVE_STATIC_RATIO",
    "UNSUPPORTED_VIDEO_FORMAT",
    "MISSING_LIMITS",
}


@dataclass(frozen=True)
class ChannelConstraint:
    name: str = ""
    unit: str = ""
    min_limit: Optional[float] = None
    max_limit: Optional[float] = None
    max_abs_rate: Optional[float] = None     # warning-level spike threshold (unit/s)
    severe_abs_rate: Optional[float] = None  # severe safety-violating rate threshold (unit/s)
    angle_wrap: bool = False
    is_discrete: bool = False


@dataclass(frozen=True)
class LeRobotAuditConfig:
    policy: str = "balanced"  # "balanced" | "strict" | "custom"
    blocking_reasons: Optional[Tuple[str, ...]] = None
    min_usable_episode_ratio: float = 0.75
    min_usable_frame_ratio: float = 0.75
    min_episode_completeness: float = 0.85
    max_gap_ns: Optional[int] = None
    min_segment_frames: int = 1
    max_static_ratio: float = 0.40
    static_speed_eps: float = 1e-2
    sustained_spike_frames: int = 3
    stats_abs_tol: float = 1e-3
    stats_rel_tol: float = 1e-2
    require_video_audit: bool = True
    state_constraints: Optional[Tuple[ChannelConstraint, ...]] = None
    action_constraints: Optional[Tuple[ChannelConstraint, ...]] = None
    cpp_eval_binary: Optional[Path] = None


@dataclass(frozen=True)
class StaticRatioBreakdown:
    leading_static_ratio: float
    trailing_static_ratio: float
    internal_static_ratio: float
    total_static_ratio: float
    static_frame_count: int
    total_transitions: int


@dataclass(frozen=True)
class LeRobotEpisodeAudit:
    episode_index: int
    status: str  # "PASS" | "QUARANTINE"
    frame_count: int
    usable_frame_count: int
    completeness_rate: float
    timestamp_source: str
    reason_codes: Tuple[str, ...]
    warnings: Tuple[str, ...]
    valid_segments: Tuple[Tuple[int, int], ...]
    resample_valid_ratio: float
    state_valid_ratio: float
    action_valid_ratio: float
    zoh_invalid_gap_count: int
    zoh_causality_verified: bool
    video_audit_status: str
    video_audit_details: Dict[str, Dict[str, Any]]
    stats_check_status: str
    stats_mismatches: Tuple[str, ...]
    static_ratios: StaticRatioBreakdown
    action_spike_frames: Tuple[int, ...]
    severe_action_spike_frames: Tuple[int, ...]
    out_of_range_frames: Tuple[int, ...]
    cpp_metrics: Dict[str, Any]


@dataclass(frozen=True)
class LeRobotAuditResult:
    dataset_root: str
    dataset_version: str
    data_format: str
    video_mode: str
    video_audit_scope: str
    policy: str
    passed_gate: bool
    usable_episode_ratio: float
    usable_frame_ratio: float
    total_episodes: int
    accepted_episodes: Tuple[int, ...]
    quarantined_episodes: Tuple[Dict[str, Any], ...]
    raw_total_frames: int
    usable_total_frames: int
    reason_code_counts: Dict[str, int]
    episodes: Tuple[LeRobotEpisodeAudit, ...]
    manifest: Dict[str, Any]
    report_markdown: str


def _resolve_blocking_set(cfg: LeRobotAuditConfig) -> Set[str]:
    if cfg.policy == "balanced":
        return set(BALANCED_BLOCKING_REASONS)
    if cfg.policy == "strict":
        return set(STRICT_BLOCKING_REASONS)
    if cfg.policy == "custom":
        if cfg.blocking_reasons is None:
            raise ValueError("policy='custom' requires explicit blocking_reasons")
        unknown = set(cfg.blocking_reasons) - ALL_REASON_CODES
        if unknown:
            raise ValueError(f"unknown blocking reason codes: {sorted(unknown)}")
        return set(cfg.blocking_reasons)
    raise ValueError(f"unsupported audit policy {cfg.policy!r} (expected balanced|strict|custom)")


def _locate_lerobot_eval(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None
    env_p = os.environ.get("ROBO_LEROBOT_EVAL")
    if env_p:
        p = Path(env_p)
        return p if p.is_file() else None
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        repo_root / "build-tests" / "lerobot_eval",
        repo_root / "build-ci" / "lerobot_eval",
        repo_root / "build" / "lerobot_eval",
    ):
        if cand.is_file():
            return cand
    return None


def _sanitize_matrix_for_json(mat: Optional[List[List[float]]]) -> Optional[List[List[Optional[float]]]]:
    if mat is None:
        return None
    return [[v if math.isfinite(v) else None for v in row] for row in mat]


def _run_cpp_lerobot_eval(
    episodes: Sequence[LeRobotEpisodeData],
    *,
    fps: float,
    max_gap_ns: int,
    binary: Path,
) -> Dict[int, Dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="robo_lerobot_bridge_") as tmp_dir:
        tmp = Path(tmp_dir)
        in_ndjson = tmp / "episodes.ndjson"
        out_json = tmp / "cpp_metrics.json"
        with in_ndjson.open("w", encoding="utf-8") as fp:
            for ep in episodes:
                # Only pass valid uniform-dim matrices to C++ bridge; dim-corrupt rows handled in Python
                has_dim_err = bool(ep.dimension_errors)
                rec = {
                    "schema_version": 1,
                    "episode_index": ep.episode_index,
                    "fps": fps,
                    "max_gap_ns": max_gap_ns,
                    "timestamps_ns": ep.timestamps_ns,
                    "states": None if has_dim_err else _sanitize_matrix_for_json(ep.states),
                    "actions": None if has_dim_err else _sanitize_matrix_for_json(ep.actions),
                }
                fp.write(json.dumps(rec, allow_nan=False) + "\n")

        proc = subprocess.run(
            [str(binary), "--in-episodes", str(in_ndjson), "--out-metrics", str(out_json)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"C++ lerobot_eval failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise RuntimeError(f"unexpected C++ lerobot_eval schema_version: {payload.get('schema_version')}")
        return {int(item["episode_index"]): item for item in payload["episodes"]}


def _wrap_angle_diff(curr: float, prev: float) -> float:
    return math.remainder(curr - prev, 2.0 * math.pi)


def _compute_static_ratios(
    states: Optional[List[List[float]]],
    timestamps_ns: Sequence[int],
    constraints: Optional[Sequence[ChannelConstraint]],
    *,
    static_speed_eps: float,
) -> StaticRatioBreakdown:
    if not states or len(states) < 2:
        return StaticRatioBreakdown(0.0, 0.0, 0.0, 0.0, 0, 0)

    dim = len(states[0])
    active_dims = [
        d for d in range(dim)
        if not (constraints and d < len(constraints) and constraints[d].is_discrete)
    ]
    if not active_dims:
        active_dims = list(range(dim))

    is_static: List[bool] = []
    for i in range(1, len(states)):
        dt_s = (timestamps_ns[i] - timestamps_ns[i - 1]) / 1e9
        if dt_s <= 0.0 or len(states[i]) != dim or len(states[i - 1]) != dim:
            is_static.append(False)
            continue
        max_rate = 0.0
        finite_ok = True
        for d in active_dims:
            a, b = states[i - 1][d], states[i][d]
            if not (math.isfinite(a) and math.isfinite(b)):
                finite_ok = False
                break
            use_wrap = bool(constraints and d < len(constraints) and constraints[d].angle_wrap)
            delta = _wrap_angle_diff(b, a) if use_wrap else (b - a)
            max_rate = max(max_rate, abs(delta) / dt_s)
        is_static.append(finite_ok and max_rate < static_speed_eps)

    n = len(is_static)
    if n == 0:
        return StaticRatioBreakdown(0.0, 0.0, 0.0, 0.0, 0, 0)

    lead = 0
    while lead < n and is_static[lead]:
        lead += 1
    trail = 0
    if lead < n:
        while trail < (n - lead) and is_static[n - 1 - trail]:
            trail += 1
    total_static = sum(1 for x in is_static if x)
    internal = max(0, total_static - lead - trail)
    return StaticRatioBreakdown(
        leading_static_ratio=lead / n,
        trailing_static_ratio=trail / n,
        internal_static_ratio=internal / n,
        total_static_ratio=total_static / n,
        static_frame_count=total_static,
        total_transitions=n,
    )


def _cross_check_raw_stats(
    ep: LeRobotEpisodeData,
    *,
    has_global_stats_only: bool,
    abs_tol: float,
    rel_tol: float,
) -> Tuple[str, Tuple[str, ...]]:
    """Verify raw episode per-dim min/max/mean/std against meta/episodes_stats.jsonl."""
    if ep.expected_stats is None:
        if has_global_stats_only:
            return "GLOBAL_STATS_SKIPPED", ()
        return "NOT_AVAILABLE", ()
    if ep.non_finite_state_frames or ep.non_finite_action_frames or ep.dimension_errors:
        return "SKIPPED_NON_FINITE", ()

    mismatches: List[str] = []
    for feat_name, mat in (("observation.state", ep.states), ("action", ep.actions)):
        if mat is None or feat_name not in ep.expected_stats:
            continue
        spec = ep.expected_stats[feat_name]
        if not isinstance(spec, dict):
            mismatches.append(f"{feat_name}: invalid stats object")
            continue
        dim = len(mat[0]) if mat else 0
        n_rows = len(mat)

        if "count" in spec:
            cnt_raw = spec["count"]
            exp_cnt = cnt_raw[0] if isinstance(cnt_raw, list) and cnt_raw else cnt_raw
            if exp_cnt != n_rows:
                mismatches.append(f"{feat_name}.count: actual={n_rows} != meta={exp_cnt}")

        # Compute raw per-dim min/max/mean/std (ddof=0 matching NumPy/LeRobot convention)
        for d in range(dim):
            col = [row[d] for row in mat]
            st = compute_basic_stats(col, ddof=0)
            actual = {
                "min": min(col),
                "max": max(col),
                "mean": st.mean,
                "std": st.std,
            }
            for stat_key, act_val in actual.items():
                if stat_key not in spec:
                    continue
                meta_vec = spec[stat_key]
                if not isinstance(meta_vec, list) or len(meta_vec) != dim:
                    mismatches.append(f"{feat_name}.{stat_key}: dim mismatch")
                    break
                exp_val = float(meta_vec[d])
                tol = abs_tol + rel_tol * abs(exp_val)
                if abs(act_val - exp_val) > tol:
                    mismatches.append(
                        f"{feat_name}.{stat_key}[{d}]: actual={act_val:.6g} != meta={exp_val:.6g}"
                    )

    return ("MISMATCH", tuple(mismatches)) if mismatches else ("MATCHED", ())


def _check_channel_limits_and_rates(
    mat: Optional[List[List[float]]],
    timestamps_ns: Sequence[int],
    constraints: Optional[Sequence[ChannelConstraint]],
    *,
    check_rates: bool,
) -> Tuple[Set[int], Set[int], Set[int], bool]:
    """Return (out_of_range_frames, rate_spike_frames, severe_spike_frames, limits_missing)."""
    oor: Set[int] = set()
    warn_spikes: Set[int] = set()
    severe_spikes: Set[int] = set()
    if not mat:
        return oor, warn_spikes, severe_spikes, False

    dim = len(mat[0])
    if constraints is None or len(constraints) == 0:
        return oor, warn_spikes, severe_spikes, True

    ts_s = [(t - timestamps_ns[0]) / 1e9 for t in timestamps_ns]
    has_any_limit = False

    for d in range(min(dim, len(constraints))):
        c = constraints[d]
        col = [row[d] if d < len(row) else math.nan for row in mat]

        if c.min_limit is not None or c.max_limit is not None:
            has_any_limit = True
            rc = check_physical_range(col, min_limit=c.min_limit, max_limit=c.max_limit)
            oor.update(rc.below_min_indices)
            oor.update(rc.above_max_indices)

        if check_rates and not c.is_discrete and (c.max_abs_rate is not None or c.severe_abs_rate is not None):
            if c.angle_wrap:
                for i in range(1, len(col)):
                    dt = ts_s[i] - ts_s[i - 1]
                    if dt <= 0.0 or not (math.isfinite(col[i]) and math.isfinite(col[i - 1])):
                        continue
                    rate = abs(_wrap_angle_diff(col[i], col[i - 1])) / dt
                    if c.severe_abs_rate is not None and rate > c.severe_abs_rate:
                        severe_spikes.add(i)
                    elif c.max_abs_rate is not None and rate > c.max_abs_rate:
                        warn_spikes.add(i)
            else:
                # Only invoke E09 detect_rate_of_change on strictly increasing timestamp transitions
                if all(ts_s[i] > ts_s[i - 1] for i in range(1, len(ts_s))):
                    if c.severe_abs_rate is not None:
                        sev_rep = detect_rate_of_change(col, ts_s, max_abs_rate=c.severe_abs_rate)
                        severe_spikes.update(sev_rep.jump_indices)
                    if c.max_abs_rate is not None:
                        warn_rep = detect_rate_of_change(col, ts_s, max_abs_rate=c.max_abs_rate)
                        for idx in warn_rep.jump_indices:
                            if idx not in severe_spikes:
                                warn_spikes.add(idx)
                else:
                    for i in range(1, len(col)):
                        dt = ts_s[i] - ts_s[i - 1]
                        if dt <= 0.0 or not (math.isfinite(col[i]) and math.isfinite(col[i - 1])):
                            continue
                        rate = abs(col[i] - col[i - 1]) / dt
                        if c.severe_abs_rate is not None and rate > c.severe_abs_rate:
                            severe_spikes.add(i)
                        elif c.max_abs_rate is not None and rate > c.max_abs_rate:
                            warn_spikes.add(i)

    return oor, warn_spikes, severe_spikes, (not has_any_limit)


def _render_lerobot_markdown_report(result: LeRobotAuditResult, meta: LeRobotDatasetMeta) -> str:
    lines: List[str] = []
    lines.append(f"# LeRobot 具身数据集准入审计报告（`{Path(result.dataset_root).name}`）\n")
    lines.append(f"- 审计版本：`v0.9.1` | 数据集版本：`{result.dataset_version}` | 表格格式：`{result.data_format}`")
    lines.append(f"- 采样率：`{meta.fps:.2f} Hz` | 视频模式：`{result.video_mode}`（审计口径：**`{result.video_audit_scope}`**，仅校验 ISO-BMFF 容器结构/帧数/时长，不代表像素级可解码验证）")
    lines.append(f"- 准入策略：`{result.policy}`")
    lines.append(
        f"- **Dataset 级总结论**：**{'PASS' if result.passed_gate else 'FAIL'}** | "
        f"可用 Episode 比例：`{len(result.accepted_episodes)}/{result.total_episodes}` (`{result.usable_episode_ratio * 100.0:.2f}%`) | "
        f"可用帧比例：`{result.usable_total_frames}/{result.raw_total_frames}` (`{result.usable_frame_ratio * 100.0:.2f}%`)\n"
    )
    if not result.passed_gate and result.accepted_episodes:
        lines.append(
            f"> 注意：整包未通过 Dataset 级准入门槛，但清洗白名单 `accepted_episodes = {list(result.accepted_episodes)}` 仍已保留在 `audit_manifest.json` 中供下游参考。\n"
        )

    lines.append("## 1. 原因码与告警统计\n")
    if result.reason_code_counts:
        lines.append("| 原因码 | 触发 Episode 数 |")
        lines.append("|---|---:|")
        for code, cnt in sorted(result.reason_code_counts.items()):
            lines.append(f"| `{code}` | {cnt} |")
    else:
        lines.append("- 无触发阻断或告警原因码。")
    lines.append("")

    lines.append("## 2. 逐 Episode 审计明细（A01–A05 / D01–D02–D05 / E07–E09 / MP4 / F01–F05）\n")
    if len(result.episodes) > 30:
        flagged = [e for e in result.episodes if e.status != "PASS" or e.warnings]
        clean_head = [e for e in result.episodes if e.status == "PASS" and not e.warnings][:10]
        shown_eps = sorted({e.episode_index: e for e in (flagged + clean_head)}.values(), key=lambda x: x.episode_index)
        lines.append(
            f"> 注：数据集共 `{len(result.episodes)}` 条 Episode，下表展示全部异常/告警 Episode（`{len(flagged)}` 条）及前 `{len(clean_head)}` 条全清洁样本；完整全量明细请见同目录 `audit_manifest.json`。\n"
        )
    else:
        shown_eps = list(result.episodes)
    lines.append(
        "| Ep | 状态 | 帧数 | 有效率 | 重采样有效率 | ZOH 拒插 | 因果校验 | 静止占比 (总/首/尾/内) | MP4 (`container_only`) | 统计校验 | 阻断原因 | 告警 |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|---|---:|---|---|---|---|")
    for ep in shown_eps:
        sr = ep.static_ratios
        static_str = (
            f"{sr.total_static_ratio * 100:.1f}% "
            f"({sr.leading_static_ratio * 100:.0f}/{sr.trailing_static_ratio * 100:.0f}/{sr.internal_static_ratio * 100:.0f}%)"
        )
        rc_str = ", ".join(ep.reason_codes) if ep.reason_codes else "-"
        warn_str = ", ".join(ep.warnings) if ep.warnings else "-"
        lines.append(
            f"| {ep.episode_index} | **{ep.status}** | {ep.frame_count} | "
            f"{ep.completeness_rate * 100.0:.2f}% | {ep.resample_valid_ratio * 100.0:.2f}% | "
            f"{ep.zoh_invalid_gap_count} | {'OK' if ep.zoh_causality_verified else 'FAIL'} | "
            f"{static_str} | `{ep.video_audit_status}` | `{ep.stats_check_status}` | "
            f"`{rc_str}` | `{warn_str}` |"
        )
    lines.append("")

    lines.append("## 3. 可用白名单与候选有效片段（F01）\n")
    if len(result.accepted_episodes) <= 30:
        lines.append(f"- **Accepted Episodes**：`{list(result.accepted_episodes)}`")
    else:
        lines.append(
            f"- **Accepted Episodes**：共 `{len(result.accepted_episodes)}` 条（首尾示例：`{list(result.accepted_episodes[:5])} ... {list(result.accepted_episodes[-5:])}`，完整列表见 `audit_manifest.json`）"
        )
    lines.append(
        f"- **Quarantined Episodes**：`{[q['episode_index'] for q in result.quarantined_episodes]}`\n"
    )
    for ep in shown_eps:
        lines.append(
            f"- Episode `{ep.episode_index}` (`{ep.status}`, timestamp=`{ep.timestamp_source}`): "
            f"valid_segments=`{[list(s) for s in ep.valid_segments]}`"
        )
    lines.append("")
    return "\n".join(lines)


def run_lerobot_audit(
    dataset_root: Path,
    *,
    config: Optional[LeRobotAuditConfig] = None,
    out_manifest_json: Optional[Path] = None,
    out_report_md: Optional[Path] = None,
) -> LeRobotAuditResult:
    """Run full LeRobot v2.0/v2.1 dataset audit (C++ core + Python embodied QA)."""
    cfg = config or LeRobotAuditConfig()
    blocking_set = _resolve_blocking_set(cfg)

    meta = load_lerobot_dataset_meta(Path(dataset_root))
    episodes_data = [load_lerobot_episode(meta, ep.episode_index) for ep in meta.episodes]

    nominal_period_ns = max(1, round(1_000_000_000.0 / meta.fps))
    effective_max_gap_ns = (
        cfg.max_gap_ns if cfg.max_gap_ns is not None else round(1.5 * nominal_period_ns)
    )

    binary = _locate_lerobot_eval(cfg.cpp_eval_binary)
    if binary is None:
        raise RuntimeError(
            "C++ lerobot_eval binary not found (build target `lerobot_eval` or set ROBO_LEROBOT_EVAL)"
        )
    cpp_by_ep = _run_cpp_lerobot_eval(
        episodes_data, fps=meta.fps, max_gap_ns=effective_max_gap_ns, binary=binary
    )

    ep_audits: List[LeRobotEpisodeAudit] = []
    reason_counts: Dict[str, int] = {}

    for ep in episodes_data:
        cpp = cpp_by_ep[ep.episode_index]
        triggered: List[str] = []

        if ep.structural_errors:
            triggered.append("STRUCTURAL_ERROR")
        if ep.dimension_errors:
            triggered.append("DIMENSION_MISMATCH")
        if ep.non_finite_state_frames or ep.non_finite_action_frames:
            triggered.append("NON_FINITE")
        if not cpp["is_monotonic"]:
            triggered.append("TIMESTAMP_BACKWARD")
        if not cpp["zoh_causality_verified"]:
            triggered.append("ZOH_CAUSALITY_VIOLATION")

        # MP4 container-only audit across all configured camera streams
        video_details: Dict[str, Dict[str, Any]] = {}
        tabular_span_s = (
            (ep.timestamps_ns[-1] - ep.timestamps_ns[0]) / 1e9 if len(ep.timestamps_ns) >= 2 else 0.0
        )
        if meta.video_mode == "mp4_streams":
            vid_statuses: List[str] = []
            for vkey, vpath in ep.video_paths.items():
                vres: Mp4AuditResult = audit_mp4_container(
                    vpath,
                    expected_frame_count=ep.actual_length,
                    fps=meta.fps,
                    tabular_span_s=tabular_span_s,
                )
                vid_statuses.append(vres.status)
                video_details[vkey] = {
                    "status": vres.status,
                    "audit_scope": vres.audit_scope,
                    "detail": vres.detail,
                    "video_frame_count": vres.video_frame_count,
                    "expected_frame_count": vres.expected_frame_count,
                    "video_duration_s": vres.video_duration_s,
                    "expected_duration_full_s": vres.expected_duration_full_s,
                    "expected_duration_span_s": vres.expected_duration_span_s,
                    "duration_error_full_s": vres.duration_error_full_s,
                    "tabular_span_s": vres.tabular_span_s,
                    "has_ctts": vres.has_ctts,
                    "has_identity_elst": vres.has_identity_elst,
                }
                if cfg.require_video_audit:
                    if vres.status == "MISSING":
                        triggered.append("VIDEO_MISSING")
                    elif vres.status == "CORRUPT":
                        triggered.append("VIDEO_CORRUPT")
                    elif vres.status == "MISMATCH":
                        triggered.append("VIDEO_FRAME_MISMATCH")
                    elif vres.status == "UNSUPPORTED":
                        triggered.append("UNSUPPORTED_VIDEO_FORMAT")
            if all(s == "OK" for s in vid_statuses):
                overall_vid_status = "OK"
            elif "MISSING" in vid_statuses:
                overall_vid_status = "MISSING"
            elif "CORRUPT" in vid_statuses:
                overall_vid_status = "CORRUPT"
            elif "MISMATCH" in vid_statuses:
                overall_vid_status = "MISMATCH"
            else:
                overall_vid_status = "UNSUPPORTED"
        elif meta.video_mode == "embedded_image_unsupported":
            overall_vid_status = "UNSUPPORTED"
            if cfg.require_video_audit:
                triggered.append("UNSUPPORTED_VIDEO_FORMAT")
        else:
            overall_vid_status = "NO_VIDEO"

        # Per-dim E07 limits & E09 action rate-of-change
        state_oor, _, _, state_missing_lim = _check_channel_limits_and_rates(
            ep.states, ep.timestamps_ns, cfg.state_constraints, check_rates=False
        )
        act_oor, act_warn_spikes, act_sev_spikes, act_missing_lim = _check_channel_limits_and_rates(
            ep.actions, ep.timestamps_ns, cfg.action_constraints, check_rates=True
        )
        all_oor = sorted(state_oor | act_oor)
        if all_oor:
            triggered.append("OUT_OF_RANGE")
        if (ep.states is not None and state_missing_lim) or (ep.actions is not None and act_missing_lim):
            triggered.append("MISSING_LIMITS")
        if act_sev_spikes or len(act_warn_spikes) >= cfg.sustained_spike_frames:
            triggered.append("SEVERE_ACTION_RATE_SPIKE")
        elif act_warn_spikes:
            triggered.append("ACTION_RATE_SPIKE")

        # Raw-episode stats cross-check against meta/episodes_stats.jsonl
        stats_status, stats_mismatches = _cross_check_raw_stats(
            ep,
            has_global_stats_only=meta.has_global_stats_only,
            abs_tol=cfg.stats_abs_tol,
            rel_tol=cfg.stats_rel_tol,
        )
        if stats_status == "MISMATCH":
            triggered.append("STATS_MISMATCH")

        # State velocity static / idle ratio
        static_ratios = _compute_static_ratios(
            ep.states, ep.timestamps_ns, cfg.state_constraints, static_speed_eps=cfg.static_speed_eps
        )
        if static_ratios.total_static_ratio > cfg.max_static_ratio:
            triggered.append("EXCESSIVE_STATIC_RATIO")

        # F05 -> F01 -> F04 valid frame mask & segmentation
        n_frames = ep.actual_length
        state_non_finite = set(ep.non_finite_state_frames)
        action_non_finite = set(ep.non_finite_action_frames)
        modality_masks: Dict[str, List[bool]] = {}
        if ep.states is not None:
            s_flags = generate_frame_quality_flags(
                n_frames,
                source_qualities=["RAW"] * n_frames,
                non_finite_indices=sorted(state_non_finite),
                outlier_indices=sorted(state_oor),
            )
            modality_masks["observation.state"] = flags_to_valid_mask(
                s_flags, STRICT_REJECT_MASK, require_unique_source=True
            )
        if ep.actions is not None:
            a_flags = generate_frame_quality_flags(
                n_frames,
                source_qualities=["RAW"] * n_frames,
                non_finite_indices=sorted(action_non_finite),
                outlier_indices=sorted(act_oor | act_sev_spikes),
            )
            modality_masks["action"] = flags_to_valid_mask(
                a_flags, STRICT_REJECT_MASK, require_unique_source=True
            )

        if modality_masks and n_frames > 0:
            comp = compute_multimodal_completeness(
                modality_masks,
                min_modality_completeness=cfg.min_episode_completeness,
                min_joint_completeness=cfg.min_episode_completeness,
            )
            joint_mask = comp.joint_valid_mask
            comp_rate = comp.joint_completeness_rate
            usable_cnt = comp.joint_valid_frames
            if not comp.passed_gate:
                triggered.append("LOW_COMPLETENESS")
        else:
            joint_mask = [False] * n_frames
            comp_rate = 0.0
            usable_cnt = 0
            triggered.append("LOW_COMPLETENESS")

        if n_frames > 0 and cpp["is_monotonic"]:
            segs = extract_valid_segments(
                joint_mask,
                timestamps_ns=ep.timestamps_ns,
                max_gap_ns=effective_max_gap_ns,
                min_frames=cfg.min_segment_frames,
            )
            valid_segs = tuple((s.start_idx, s.end_idx) for s in segs)
        else:
            valid_segs = ()

        # Deduplicate while preserving deterministic order
        unique_triggered = list(dict.fromkeys(triggered))
        ep_blocking = tuple(c for c in unique_triggered if c in blocking_set)
        ep_warnings = tuple(c for c in unique_triggered if c not in blocking_set)
        for code in unique_triggered:
            reason_counts[code] = reason_counts.get(code, 0) + 1

        ep_status = "QUARANTINE" if ep_blocking else "PASS"
        ep_audits.append(
            LeRobotEpisodeAudit(
                episode_index=ep.episode_index,
                status=ep_status,
                frame_count=n_frames,
                usable_frame_count=usable_cnt if ep_status == "PASS" else 0,
                completeness_rate=comp_rate,
                timestamp_source=ep.timestamp_source,
                reason_codes=ep_blocking,
                warnings=ep_warnings,
                valid_segments=valid_segs,
                resample_valid_ratio=float(cpp["joint_resample_valid_ratio"]),
                state_valid_ratio=float(cpp["state_valid_ratio"]),
                action_valid_ratio=float(cpp["action_valid_ratio"]),
                zoh_invalid_gap_count=int(cpp["action_invalid_gap_count"]),
                zoh_causality_verified=bool(cpp["zoh_causality_verified"]),
                video_audit_status=overall_vid_status,
                video_audit_details=video_details,
                stats_check_status=stats_status,
                stats_mismatches=stats_mismatches,
                static_ratios=static_ratios,
                action_spike_frames=tuple(sorted(act_warn_spikes)),
                severe_action_spike_frames=tuple(sorted(act_sev_spikes)),
                out_of_range_frames=tuple(all_oor),
                cpp_metrics=cpp,
            )
        )

    total_eps = len(ep_audits)
    accepted = tuple(e.episode_index for e in ep_audits if e.status == "PASS")
    quarantined = tuple(
        {"episode_index": e.episode_index, "reason_codes": list(e.reason_codes), "warnings": list(e.warnings)}
        for e in ep_audits
        if e.status == "QUARANTINE"
    )
    raw_total_frames = sum(e.frame_count for e in ep_audits)
    usable_total_frames = sum(e.usable_frame_count for e in ep_audits)
    usable_ep_ratio = (len(accepted) / total_eps) if total_eps > 0 else 0.0
    usable_frame_ratio = (usable_total_frames / raw_total_frames) if raw_total_frames > 0 else 0.0

    passed_gate = (
        total_eps > 0
        and len(accepted) > 0
        and usable_ep_ratio >= cfg.min_usable_episode_ratio
        and usable_frame_ratio >= cfg.min_usable_frame_ratio
    )

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "version": "v0.9.1",
        "dataset_root": str(dataset_root),
        "dataset_version": meta.codebase_version,
        "data_format": meta.data_format,
        "video_mode": meta.video_mode,
        "video_audit_scope": "container_only",
        "fps": meta.fps,
        "policy": cfg.policy,
        "passed_gate": passed_gate,
        "usable_episode_ratio": usable_ep_ratio,
        "usable_frame_ratio": usable_frame_ratio,
        "total_episodes": total_eps,
        "accepted_episode_count": len(accepted),
        "quarantined_episode_count": len(quarantined),
        "raw_total_frames": raw_total_frames,
        "usable_total_frames": usable_total_frames,
        "reason_code_counts": reason_counts,
        "accepted_episodes": list(accepted),
        "quarantined_episodes": list(quarantined),
        "episodes": [
            {
                "episode_index": e.episode_index,
                "status": e.status,
                "frame_count": e.frame_count,
                "usable_frame_count": e.usable_frame_count,
                "completeness_rate": e.completeness_rate,
                "timestamp_source": e.timestamp_source,
                "reason_codes": list(e.reason_codes),
                "warnings": list(e.warnings),
                "valid_segments": [list(s) for s in e.valid_segments],
                "resample_valid_ratio": e.resample_valid_ratio,
                "state_valid_ratio": e.state_valid_ratio,
                "action_valid_ratio": e.action_valid_ratio,
                "zoh_invalid_gap_count": e.zoh_invalid_gap_count,
                "zoh_causality_verified": e.zoh_causality_verified,
                "video_audit_status": e.video_audit_status,
                "video_audit_scope": "container_only",
                "video_audit_details": e.video_audit_details,
                "stats_check_status": e.stats_check_status,
                "stats_mismatches": list(e.stats_mismatches),
                "static_ratios": {
                    "leading": e.static_ratios.leading_static_ratio,
                    "trailing": e.static_ratios.trailing_static_ratio,
                    "internal": e.static_ratios.internal_static_ratio,
                    "total": e.static_ratios.total_static_ratio,
                },
                "action_spike_frames": list(e.action_spike_frames),
                "severe_action_spike_frames": list(e.severe_action_spike_frames),
                "out_of_range_frames": list(e.out_of_range_frames),
                "cpp_metrics": e.cpp_metrics,
            }
            for e in ep_audits
        ],
    }

    placeholder = LeRobotAuditResult(
        dataset_root=str(dataset_root),
        dataset_version=meta.codebase_version,
        data_format=meta.data_format,
        video_mode=meta.video_mode,
        video_audit_scope="container_only",
        policy=cfg.policy,
        passed_gate=passed_gate,
        usable_episode_ratio=usable_ep_ratio,
        usable_frame_ratio=usable_frame_ratio,
        total_episodes=total_eps,
        accepted_episodes=accepted,
        quarantined_episodes=quarantined,
        raw_total_frames=raw_total_frames,
        usable_total_frames=usable_total_frames,
        reason_code_counts=reason_counts,
        episodes=tuple(ep_audits),
        manifest=manifest,
        report_markdown="",
    )
    md = _render_lerobot_markdown_report(placeholder, meta)
    result = LeRobotAuditResult(
        dataset_root=placeholder.dataset_root,
        dataset_version=placeholder.dataset_version,
        data_format=placeholder.data_format,
        video_mode=placeholder.video_mode,
        video_audit_scope=placeholder.video_audit_scope,
        policy=placeholder.policy,
        passed_gate=placeholder.passed_gate,
        usable_episode_ratio=placeholder.usable_episode_ratio,
        usable_frame_ratio=placeholder.usable_frame_ratio,
        total_episodes=placeholder.total_episodes,
        accepted_episodes=placeholder.accepted_episodes,
        quarantined_episodes=placeholder.quarantined_episodes,
        raw_total_frames=placeholder.raw_total_frames,
        usable_total_frames=placeholder.usable_total_frames,
        reason_code_counts=placeholder.reason_code_counts,
        episodes=placeholder.episodes,
        manifest=manifest,
        report_markdown=md,
    )

    if out_manifest_json is not None:
        mp = Path(out_manifest_json)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if out_report_md is not None:
        rp = Path(out_report_md)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(md, encoding="utf-8")

    return result


def default_6dof_arm_constraints() -> Tuple[Tuple[ChannelConstraint, ...], Tuple[ChannelConstraint, ...]]:
    """Sensible default per-dim constraints for a 5-joint + 1-gripper 6-DoF manipulator."""
    state_c = (
        ChannelConstraint("j0_base", "rad", -3.1416, 3.1416, 6.0, 20.0, angle_wrap=True),
        ChannelConstraint("j1_shoulder", "rad", -3.1416, 3.1416, 6.0, 20.0),
        ChannelConstraint("j2_elbow", "rad", -3.1416, 3.1416, 6.0, 20.0),
        ChannelConstraint("j3_wrist_p", "rad", -3.1416, 3.1416, 8.0, 25.0),
        ChannelConstraint("j4_wrist_r", "rad", -3.1416, 3.1416, 8.0, 25.0, angle_wrap=True),
        ChannelConstraint("gripper", "norm", 0.0, 1.0, is_discrete=True),
    )
    action_c = (
        ChannelConstraint("a0_base", "rad", -3.1416, 3.1416, 6.0, 25.0, angle_wrap=True),
        ChannelConstraint("a1_shoulder", "rad", -3.1416, 3.1416, 6.0, 25.0),
        ChannelConstraint("a2_elbow", "rad", -3.1416, 3.1416, 6.0, 25.0),
        ChannelConstraint("a3_wrist_p", "rad", -3.1416, 3.1416, 8.0, 30.0),
        ChannelConstraint("a4_wrist_r", "rad", -3.1416, 3.1416, 8.0, 30.0, angle_wrap=True),
        ChannelConstraint("a5_gripper", "norm", 0.0, 1.0, is_discrete=True),
    )
    return state_c, action_c


def default_pusht_2d_constraints() -> Tuple[Tuple[ChannelConstraint, ...], Tuple[ChannelConstraint, ...]]:
    """Physical constraints for the 2D PushT workspace (512x512 px canvas, 10 Hz)."""
    state_c = (
        ChannelConstraint("agent_x", "px", 0.0, 512.0, 600.0, 1800.0),
        ChannelConstraint("agent_y", "px", 0.0, 512.0, 600.0, 1800.0),
    )
    action_c = (
        ChannelConstraint("target_x", "px", 0.0, 512.0, 600.0, 1800.0),
        ChannelConstraint("target_y", "px", 0.0, 512.0, 600.0, 1800.0),
    )
    return state_c, action_c


def _cli() -> int:
    parser = argparse.ArgumentParser(description="LeRobot v2.0/v2.1 embodied dataset QA & admission auditor")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-manifest", required=True, type=Path)
    parser.add_argument("--out-report", required=True, type=Path)
    parser.add_argument("--policy", choices=("balanced", "strict"), default="balanced")
    parser.add_argument("--min-usable-episode-ratio", type=float, default=0.50)
    parser.add_argument("--min-usable-frame-ratio", type=float, default=0.50)
    parser.add_argument("--preset", choices=("none", "6dof", "pusht"), default="none")
    parser.add_argument("--use-default-6dof-limits", action="store_true")
    parser.add_argument("--cpp-eval", type=Path, default=None)
    args = parser.parse_args()

    preset = "6dof" if args.use_default_6dof_limits and args.preset == "none" else args.preset
    static_eps = 1e-2
    if preset == "6dof":
        state_c, action_c = default_6dof_arm_constraints()
    elif preset == "pusht":
        state_c, action_c = default_pusht_2d_constraints()
        static_eps = 5.0  # 0.5 px per 0.1s frame on 512x512 PushT canvas
    else:
        state_c, action_c = None, None
    cfg = LeRobotAuditConfig(
        policy=args.policy,
        min_usable_episode_ratio=args.min_usable_episode_ratio,
        min_usable_frame_ratio=args.min_usable_frame_ratio,
        static_speed_eps=static_eps,
        state_constraints=state_c,
        action_constraints=action_c,
        cpp_eval_binary=args.cpp_eval,
    )
    res = run_lerobot_audit(
        args.dataset,
        config=cfg,
        out_manifest_json=args.out_manifest,
        out_report_md=args.out_report,
    )
    print(
        f"LeRobot audit completed: policy={res.policy}, passed_gate={res.passed_gate}, "
        f"accepted={list(res.accepted_episodes)}, quarantined={[q['episode_index'] for q in res.quarantined_episodes]}, "
        f"usable_ep={res.usable_episode_ratio * 100:.1f}%, usable_frames={res.usable_frame_ratio * 100:.1f}%, "
        f"report={args.out_report}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
