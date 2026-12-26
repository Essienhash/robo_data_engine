"""End-to-end Python QA & Episode Pipeline runner (E01-E11 + F01-F07).

Consumes JSON artifacts exported by the C++ integration harness (schema_version=1)
and executes the full offline QA -> visual checks -> frame tagging ->
completeness & sync gating -> gap/segment extraction -> hard-cut-aware episode
slicing pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .episode_builder import (
    STRICT_REJECT_MASK,
    EpisodeSlice,
    EpisodeState,
    FrameQualityFlag,
    MissingSegment,
    MultimodalCompletenessReport,
    ValidSegment,
    analyze_exposure,
    compute_laplacian_variance,
    compute_multimodal_completeness,
    detect_episode_boundaries,
    detect_missing_segments,
    extract_valid_segments,
    flags_to_valid_mask,
    generate_frame_quality_flags,
)
from .stats_and_anomaly import (
    AnomalyDetectionResult,
    NumericValidityReport,
    RangeCheckReport,
    check_numeric_validity,
    check_physical_range,
    detect_anomalies_mad,
)

SUPPORTED_SCHEMA_VERSION = 1

_EPISODE_STATE_MAP: Dict[str, EpisodeState] = {member.value: member for member in EpisodeState}


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration for offline QA, gating, segment extraction, and episode slicing.

    Notes:
    - required_modalities: optional required modality names for F04 admission;
      an explicit required_modalities argument to run_episode_pipeline() takes
      precedence over this field. When both are None, no extra required-modality
      list is enforced (present modalities are still checked against completeness
      thresholds and joint_valid_frames > 0).
    - min_sync_match_rate: minimum B07 multi-stream match coverage on target frames
      in [0.0, 1.0]. Set to None to disable the match-rate sync gate.
    - min_multi_stream_groups: minimum B07 matched multi-stream group count (>= 0).
      Set to None to disable the group-count sync gate.
    - min_episode_frames: minimum count of *valid* frames (not raw index span)
      required for an intersected episode slice to be emitted.
    """

    physical_min: float = -4.0
    physical_max: float = 4.0
    mad_threshold: float = 3.5
    max_gap_ns: int = 100_000_000
    min_segment_frames: int = 1
    min_episode_frames: int = 1
    min_modality_completeness: float = 0.90
    min_joint_completeness: float = 0.90
    min_sync_match_rate: Optional[float] = 0.90
    min_multi_stream_groups: Optional[int] = 1
    required_modalities: Optional[Tuple[str, ...]] = None
    blur_threshold: float = 100.0
    require_unique_source: bool = True
    bridge_short_gaps: bool = False
    anomaly_modalities: Tuple[str, ...] = ("joint_state",)
    range_modalities: Tuple[str, ...] = ("joint_state",)
    modality_ranges: Optional[Mapping[str, Tuple[float, float]]] = None
    precomputed_blurry_indices: Optional[Tuple[int, ...]] = None
    precomputed_bad_exposure_indices: Optional[Tuple[int, ...]] = None


@dataclass(frozen=True)
class ModalityPipelineResult:
    modality: str
    numeric_validity: NumericValidityReport
    range_check: Optional[RangeCheckReport]
    anomaly_result: Optional[AnomalyDetectionResult]
    quality_flags: List[FrameQualityFlag]
    valid_mask: List[bool]


@dataclass(frozen=True)
class PipelineReport:
    schema_version: int
    scenario: str
    seed: int
    total_frames: int
    modality_results: Dict[str, ModalityPipelineResult]
    blurry_indices: List[int]
    bad_exposure_indices: List[int]
    completeness: MultimodalCompletenessReport
    missing_segments: List[MissingSegment]
    hard_cut_segments: List[MissingSegment]
    valid_segments: List[ValidSegment]
    episodes: List[EpisodeSlice]
    passed_gate: bool
    sync_gate_passed: bool = True
    raw_episodes: List[EpisodeSlice] = field(default_factory=list)


def _require_builtin_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be a built-in int")
    return value


def _require_non_negative_int(value: object, name: str) -> int:
    iv = _require_builtin_int(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0")
    return iv


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        fv = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be a finite number")
    return fv


def _require_rate(value: object, name: str) -> float:
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    if isinstance(value, int):
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
        return float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    return 0.0 if value == 0.0 else float(value)


def _require_ordered_seq(value: object, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, SequenceABC):
        raise ValueError(f"{name} must be an ordered sequence")
    return value


def _validate_config(cfg: PipelineConfig) -> None:
    pmin = _require_finite_float(cfg.physical_min, "config.physical_min")
    pmax = _require_finite_float(cfg.physical_max, "config.physical_max")
    if pmin > pmax:
        raise ValueError("config.physical_min must be <= config.physical_max")
    mad_thr = _require_finite_float(cfg.mad_threshold, "config.mad_threshold")
    if mad_thr <= 0.0:
        raise ValueError("config.mad_threshold must be > 0")
    _require_non_negative_int(cfg.max_gap_ns, "config.max_gap_ns")
    if _require_builtin_int(cfg.min_segment_frames, "config.min_segment_frames") < 1:
        raise ValueError("config.min_segment_frames must be >= 1")
    if _require_builtin_int(cfg.min_episode_frames, "config.min_episode_frames") < 1:
        raise ValueError("config.min_episode_frames must be >= 1")
    _require_rate(cfg.min_modality_completeness, "config.min_modality_completeness")
    _require_rate(cfg.min_joint_completeness, "config.min_joint_completeness")
    if cfg.min_sync_match_rate is not None:
        _require_rate(cfg.min_sync_match_rate, "config.min_sync_match_rate")
    if cfg.min_multi_stream_groups is not None:
        _require_non_negative_int(cfg.min_multi_stream_groups, "config.min_multi_stream_groups")
    blur_thr = _require_finite_float(cfg.blur_threshold, "config.blur_threshold")
    if blur_thr < 0.0:
        raise ValueError("config.blur_threshold must be >= 0")
    _require_bool(cfg.require_unique_source, "config.require_unique_source")
    _require_bool(cfg.bridge_short_gaps, "config.bridge_short_gaps")
    if cfg.modality_ranges is not None:
        if not isinstance(cfg.modality_ranges, MappingABC):
            raise ValueError("config.modality_ranges must be a mapping")
        for mod_name, bounds in cfg.modality_ranges.items():
            if not isinstance(mod_name, str) or not mod_name.strip():
                raise ValueError("config.modality_ranges keys must be non-empty strings")
            bseq = _require_ordered_seq(bounds, f"config.modality_ranges[{mod_name!r}]")
            if len(bseq) != 2:
                raise ValueError(f"config.modality_ranges[{mod_name!r}] must have 2 bounds (min, max)")
            lo = _require_finite_float(bseq[0], f"config.modality_ranges[{mod_name!r}][0]")
            hi = _require_finite_float(bseq[1], f"config.modality_ranges[{mod_name!r}][1]")
            if lo > hi:
                raise ValueError(f"config.modality_ranges[{mod_name!r}] min must be <= max")


def _validate_qa_metadata(raw_qa: object) -> Dict[str, Any]:
    if not isinstance(raw_qa, MappingABC):
        raise ValueError("payload['qa'] must be a mapping")
    required_int_fields = (
        "total_samples",
        "backward_jumps",
        "duplicates",
        "estimated_dropped_frames",
        "drop_gap_count",
    )
    out: Dict[str, Any] = {}
    for key in required_int_fields:
        if key not in raw_qa:
            raise ValueError(f"payload['qa'] is missing required field {key!r}")
        out[key] = _require_non_negative_int(raw_qa[key], f"qa.{key}")
    if "is_monotonic" not in raw_qa:
        raise ValueError("payload['qa'] is missing required field 'is_monotonic'")
    out["is_monotonic"] = _require_bool(raw_qa["is_monotonic"], "qa.is_monotonic")
    for key in ("actual_freq_hz", "jitter_std_ms"):
        if key not in raw_qa:
            raise ValueError(f"payload['qa'] is missing required field {key!r}")
        val = _require_finite_float(raw_qa[key], f"qa.{key}")
        if val < 0.0:
            raise ValueError(f"qa.{key} must be >= 0")
        out[key] = val
    return out


def _validate_calibration_metadata(raw_calib: object) -> Dict[str, Any]:
    if not isinstance(raw_calib, MappingABC):
        raise ValueError("payload['calibration'] must be a mapping")
    if "applied" not in raw_calib:
        raise ValueError("payload['calibration'] is missing required field 'applied'")
    applied = _require_bool(raw_calib["applied"], "calibration.applied")
    if "slope" not in raw_calib:
        raise ValueError("payload['calibration'] is missing required field 'slope'")
    slope = _require_finite_float(raw_calib["slope"], "calibration.slope")
    if slope <= 0.0:
        raise ValueError("calibration.slope must be > 0")
    if "drift_ppm" not in raw_calib:
        raise ValueError("payload['calibration'] is missing required field 'drift_ppm'")
    drift_ppm = _require_finite_float(raw_calib["drift_ppm"], "calibration.drift_ppm")
    if "rmse_ms" not in raw_calib:
        raise ValueError("payload['calibration'] is missing required field 'rmse_ms'")
    rmse_ms = _require_finite_float(raw_calib["rmse_ms"], "calibration.rmse_ms")
    if rmse_ms < 0.0:
        raise ValueError("calibration.rmse_ms must be >= 0")
    return {
        "applied": applied,
        "slope": slope,
        "drift_ppm": drift_ppm,
        "rmse_ms": rmse_ms,
    }


def _validate_sync_metadata(raw_sync: object) -> Dict[str, Any]:
    if not isinstance(raw_sync, MappingABC):
        raise ValueError("payload['sync'] must be a mapping")
    for key in ("matched_count", "multi_stream_groups"):
        if key not in raw_sync:
            raise ValueError(f"payload['sync'] is missing required field {key!r}")
    matched_count = _require_non_negative_int(raw_sync["matched_count"], "sync.matched_count")
    multi_stream_groups = _require_non_negative_int(
        raw_sync["multi_stream_groups"], "sync.multi_stream_groups"
    )
    if "match_rate" not in raw_sync:
        raise ValueError("payload['sync'] is missing required field 'match_rate'")
    match_rate = _require_rate(raw_sync["match_rate"], "sync.match_rate")
    for key in ("p99_error_ms", "max_error_ms"):
        if key not in raw_sync:
            raise ValueError(f"payload['sync'] is missing required field {key!r}")
        val = _require_finite_float(raw_sync[key], f"sync.{key}")
        if val < 0.0:
            raise ValueError(f"sync.{key} must be >= 0")
    return {
        "matched_count": matched_count,
        "match_rate": match_rate,
        "p99_error_ms": float(raw_sync["p99_error_ms"]),
        "max_error_ms": float(raw_sync["max_error_ms"]),
        "multi_stream_groups": multi_stream_groups,
    }


def _parse_numeric_values(raw_values: object, expected_len: int, modality: str) -> List[float]:
    seq = _require_ordered_seq(raw_values, f"modalities[{modality!r}].values")
    if len(seq) != expected_len:
        raise ValueError(
            f"modalities[{modality!r}].values length ({len(seq)}) must match target_timestamps_ns ({expected_len})"
        )
    parsed: List[float] = []
    for i, item in enumerate(seq):
        if item is None:
            parsed.append(math.nan)
        elif isinstance(item, (bool, Enum)) or not isinstance(item, (int, float)):
            raise ValueError(f"modalities[{modality!r}].values[{i}] must be a number or null")
        else:
            try:
                parsed.append(float(item))
            except OverflowError:
                raise ValueError(f"modalities[{modality!r}].values[{i}] overflows float") from None
    return parsed


def _intersect_episodes_with_valid_segments(
    raw_episodes: Sequence[EpisodeSlice],
    valid_segments: Sequence[ValidSegment],
    joint_valid_mask: Sequence[bool],
    timestamps_ns: Sequence[int],
    min_episode_frames: int,
) -> List[EpisodeSlice]:
    """Clip raw state-machine episodes against valid segments (respecting hard cuts).

    Trims any invalid boundary frames inside each intersection and enforces
    min_episode_frames on the count of *valid* frames (crucial when
    bridge_short_gaps=True permits interior missing frames).
    """
    clipped: List[EpisodeSlice] = []
    for ep in raw_episodes:
        for seg in valid_segments:
            s = max(ep.start_idx, seg.start_idx)
            e = min(ep.end_idx, seg.end_idx)
            if s >= e:
                continue
            while s < e and not joint_valid_mask[s]:
                s += 1
            while e > s and not joint_valid_mask[e - 1]:
                e -= 1
            if s >= e:
                continue
            valid_count = sum(1 for idx in range(s, e) if joint_valid_mask[idx])
            if valid_count < min_episode_frames:
                continue
            was_clipped = (s != ep.start_idx) or (e != ep.end_idx)
            reason = f"{ep.trigger_reason}|segment_cut" if was_clipped else ep.trigger_reason
            clipped.append(
                EpisodeSlice(
                    episode_id=len(clipped),
                    start_idx=s,
                    end_idx=e,
                    duration_ns=timestamps_ns[e - 1] - timestamps_ns[s],
                    trigger_reason=reason,
                )
            )
    return clipped


def run_episode_pipeline(
    payload: Mapping[str, Any],
    config: Optional[PipelineConfig] = None,
    required_modalities: Optional[Sequence[str]] = None,
) -> PipelineReport:
    """Run the full Python E06/E07/E08 + F01-F07 pipeline on a C++ JSON artifact.

    Contract (schema_version=1):
    - Requires 'schema_version', 'scenario', 'seed', 'target_timestamps_ns',
      'modalities', 'qa', 'calibration', and 'sync'.
    - Never reads test-only 'expected' fields; required_modalities comes strictly
      from the explicit parameter (highest priority) or config.required_modalities.
      When both are None, no extra required-modality list is enforced.
    - Combines F04 multimodal completeness with sync metadata gating:
      passed_gate = completeness.passed_gate and sync_gate_passed.
    - Intersects raw F03 episodes with F01 valid_segments and emits episodes=[]
      whenever passed_gate is False.
    """
    if not isinstance(payload, MappingABC):
        raise ValueError("payload must be a mapping")

    cfg = config if config is not None else PipelineConfig()
    if not isinstance(cfg, PipelineConfig):
        raise ValueError("config must be a PipelineConfig")
    _validate_config(cfg)

    if "schema_version" not in payload:
        raise ValueError("payload is missing required field 'schema_version'")
    schema_version = _require_builtin_int(payload["schema_version"], "schema_version")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {schema_version}; expected {SUPPORTED_SCHEMA_VERSION}"
        )

    scenario = payload.get("scenario")
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("scenario must be a non-empty string")

    seed = _require_non_negative_int(payload.get("seed"), "seed")

    raw_ts = _require_ordered_seq(payload.get("target_timestamps_ns"), "target_timestamps_ns")
    total_frames = len(raw_ts)
    if total_frames == 0:
        raise ValueError("target_timestamps_ns must be non-empty")
    timestamps_ns: List[int] = []
    for i, t in enumerate(raw_ts):
        it = _require_builtin_int(t, f"target_timestamps_ns[{i}]")
        if i > 0 and it < timestamps_ns[i - 1]:
            raise ValueError(f"target_timestamps_ns must be non-decreasing at index {i}")
        timestamps_ns.append(it)

    # Strict metadata contract validation (qa, calibration, sync)
    for meta_key in ("qa", "calibration", "sync"):
        if meta_key not in payload:
            raise ValueError(f"payload is missing required field {meta_key!r}")
    _validate_qa_metadata(payload["qa"])
    _validate_calibration_metadata(payload["calibration"])
    sync_meta = _validate_sync_metadata(payload["sync"])

    raw_modalities = payload.get("modalities")
    if not isinstance(raw_modalities, MappingABC) or not raw_modalities:
        raise ValueError("modalities must be a non-empty mapping")

    # Visual checks (F06/F07) on any provided camera frame patches
    blurry_indices: List[int] = []
    bad_exposure_indices: List[int] = []
    raw_cam_checks = payload.get("camera_frame_checks", [])
    if raw_cam_checks is not None:
        cam_seq = _require_ordered_seq(raw_cam_checks, "camera_frame_checks")
        for i, entry in enumerate(cam_seq):
            if not isinstance(entry, MappingABC):
                raise ValueError(f"camera_frame_checks[{i}] must be a mapping")
            frame_idx = _require_builtin_int(
                entry.get("frame_idx"), f"camera_frame_checks[{i}].frame_idx"
            )
            if frame_idx < 0 or frame_idx >= total_frames:
                raise ValueError(
                    f"camera_frame_checks[{i}].frame_idx out of bounds for [0, {total_frames})"
                )
            gray = entry.get("gray_image")
            blur_rep = compute_laplacian_variance(gray, blur_threshold=cfg.blur_threshold)
            exp_rep = analyze_exposure(gray)
            if blur_rep.is_blurry:
                blurry_indices.append(frame_idx)
            if exp_rep.is_bad_exposure:
                bad_exposure_indices.append(frame_idx)
    if cfg.precomputed_blurry_indices is not None:
        for i, raw_idx in enumerate(
            _require_ordered_seq(cfg.precomputed_blurry_indices, "config.precomputed_blurry_indices")
        ):
            idx = _require_builtin_int(raw_idx, f"config.precomputed_blurry_indices[{i}]")
            if idx < 0 or idx >= total_frames:
                raise ValueError(
                    f"config.precomputed_blurry_indices[{i}] out of bounds for [0, {total_frames})"
                )
            blurry_indices.append(idx)
    if cfg.precomputed_bad_exposure_indices is not None:
        for i, raw_idx in enumerate(
            _require_ordered_seq(
                cfg.precomputed_bad_exposure_indices, "config.precomputed_bad_exposure_indices"
            )
        ):
            idx = _require_builtin_int(raw_idx, f"config.precomputed_bad_exposure_indices[{i}]")
            if idx < 0 or idx >= total_frames:
                raise ValueError(
                    f"config.precomputed_bad_exposure_indices[{i}] out of bounds for [0, {total_frames})"
                )
            bad_exposure_indices.append(idx)
    blurry_indices = sorted(set(blurry_indices))
    bad_exposure_indices = sorted(set(bad_exposure_indices))

    # Per-modality E08 -> E07 -> E06 -> F05
    modality_results: Dict[str, ModalityPipelineResult] = {}
    modality_masks: Dict[str, List[bool]] = {}
    for mod_name, mod_body in raw_modalities.items():
        if not isinstance(mod_name, str) or not mod_name.strip():
            raise ValueError("modality names must be non-empty strings")
        if not isinstance(mod_body, MappingABC):
            raise ValueError(f"modalities[{mod_name!r}] must be a mapping")

        raw_qualities = _require_ordered_seq(
            mod_body.get("quality"), f"modalities[{mod_name!r}].quality"
        )
        if len(raw_qualities) != total_frames:
            raise ValueError(
                f"modalities[{mod_name!r}].quality length ({len(raw_qualities)}) "
                f"must match target_timestamps_ns ({total_frames})"
            )
        values = _parse_numeric_values(mod_body.get("values"), total_frames, mod_name)

        # E08: numeric validity
        num_rep = check_numeric_validity(values)
        gap_set = {idx for idx, q in enumerate(raw_qualities) if q == "INVALID_GAP"}
        unexpected_non_finite = [idx for idx in num_rep.invalid_indices if idx not in gap_set]

        # E07: physical range (per-modality override takes precedence over global range_modalities)
        range_rep: Optional[RangeCheckReport] = None
        outlier_set = set()
        if cfg.modality_ranges is not None and mod_name in cfg.modality_ranges:
            mod_min, mod_max = cfg.modality_ranges[mod_name]
            range_rep = check_physical_range(values, min_limit=mod_min, max_limit=mod_max)
            outlier_set.update(range_rep.below_min_indices)
            outlier_set.update(range_rep.above_max_indices)
        elif mod_name in cfg.range_modalities:
            range_rep = check_physical_range(
                values, min_limit=cfg.physical_min, max_limit=cfg.physical_max
            )
            outlier_set.update(range_rep.below_min_indices)
            outlier_set.update(range_rep.above_max_indices)

        # E06: MAD anomaly detection (only on configured modalities)
        mad_rep: Optional[AnomalyDetectionResult] = None
        if mod_name in cfg.anomaly_modalities:
            mad_rep = detect_anomalies_mad(values, threshold=cfg.mad_threshold)
            outlier_set.update(mad_rep.anomaly_indices)

        # F05: frame quality flags & mask
        mod_blurry = blurry_indices if mod_name == "camera" else None
        mod_bad_exp = bad_exposure_indices if mod_name == "camera" else None
        flags = generate_frame_quality_flags(
            total_frames=total_frames,
            source_qualities=raw_qualities,
            non_finite_indices=unexpected_non_finite,
            outlier_indices=sorted(outlier_set),
            blurry_indices=mod_blurry,
            bad_exposure_indices=mod_bad_exp,
        )
        valid_mask = flags_to_valid_mask(
            flags,
            reject_mask=STRICT_REJECT_MASK,
            require_unique_source=cfg.require_unique_source,
        )

        modality_results[mod_name] = ModalityPipelineResult(
            modality=mod_name,
            numeric_validity=num_rep,
            range_check=range_rep,
            anomaly_result=mad_rep,
            quality_flags=flags,
            valid_mask=valid_mask,
        )
        modality_masks[mod_name] = valid_mask

    # If visual defects were detected on camera_frame_checks without a separate "camera" modality,
    # synthesize a camera_visual mask so F06/F07 defects participate in joint validity.
    if (blurry_indices or bad_exposure_indices) and "camera" not in modality_masks:
        cam_flags = generate_frame_quality_flags(
            total_frames=total_frames,
            source_qualities=["RAW"] * total_frames,
            blurry_indices=blurry_indices,
            bad_exposure_indices=bad_exposure_indices,
        )
        modality_masks["camera_visual"] = flags_to_valid_mask(
            cam_flags, reject_mask=STRICT_REJECT_MASK, require_unique_source=True
        )

    # F04: multimodal completeness & admission gate
    # Precedence: explicit required_modalities arg > config.required_modalities > None (no extra required list)
    effective_required = (
        required_modalities if required_modalities is not None else cfg.required_modalities
    )
    completeness = compute_multimodal_completeness(
        modality_masks,
        min_modality_completeness=cfg.min_modality_completeness,
        min_joint_completeness=cfg.min_joint_completeness,
        required_modalities=effective_required,
    )

    # Sync metadata gate
    sync_rate_ok = (
        cfg.min_sync_match_rate is None
        or sync_meta["match_rate"] >= cfg.min_sync_match_rate
    )
    sync_groups_ok = (
        cfg.min_multi_stream_groups is None
        or sync_meta["multi_stream_groups"] >= cfg.min_multi_stream_groups
    )
    sync_gate_passed = sync_rate_ok and sync_groups_ok
    passed_gate = completeness.passed_gate and sync_gate_passed

    # F02: missing segments & hard cuts
    missing_segments = detect_missing_segments(
        completeness.joint_valid_mask,
        timestamps_ns=timestamps_ns,
        max_gap_ns=cfg.max_gap_ns,
    )
    hard_cut_segments = [seg for seg in missing_segments if seg.is_hard_cut]

    # F01: extract valid segments
    valid_segments = extract_valid_segments(
        completeness.joint_valid_mask,
        timestamps_ns=timestamps_ns,
        max_gap_ns=cfg.max_gap_ns,
        min_frames=cfg.min_segment_frames,
        bridge_short_gaps=cfg.bridge_short_gaps,
    )

    # F03: raw episode boundaries -> intersect with valid segments; gate failure emits []
    raw_episodes: List[EpisodeSlice] = []
    raw_states = payload.get("episode_states")
    if raw_states is not None:
        state_seq = _require_ordered_seq(raw_states, "episode_states")
        if len(state_seq) != total_frames:
            raise ValueError(
                f"episode_states length ({len(state_seq)}) must match target_timestamps_ns ({total_frames})"
            )
        parsed_states: List[EpisodeState] = []
        for i, s in enumerate(state_seq):
            if not isinstance(s, str) or s not in _EPISODE_STATE_MAP:
                raise ValueError(f"episode_states[{i}] is not a valid EpisodeState")
            parsed_states.append(_EPISODE_STATE_MAP[s])
        raw_episodes = detect_episode_boundaries(timestamps_ns, state_signals=parsed_states)

    if passed_gate:
        episodes = _intersect_episodes_with_valid_segments(
            raw_episodes,
            valid_segments,
            completeness.joint_valid_mask,
            timestamps_ns,
            cfg.min_episode_frames,
        )
    else:
        episodes = []

    return PipelineReport(
        schema_version=schema_version,
        scenario=scenario,
        seed=seed,
        total_frames=total_frames,
        modality_results=modality_results,
        blurry_indices=blurry_indices,
        bad_exposure_indices=bad_exposure_indices,
        completeness=completeness,
        missing_segments=missing_segments,
        hard_cut_segments=hard_cut_segments,
        valid_segments=valid_segments,
        episodes=episodes,
        passed_gate=passed_gate,
        sync_gate_passed=sync_gate_passed,
        raw_episodes=raw_episodes,
    )
