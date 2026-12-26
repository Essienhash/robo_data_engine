"""End-to-end Python QA & Episode Pipeline runner (E01-E11 + F01-F07).

Consumes JSON artifacts exported by the C++ integration harness (schema_version=1)
and executes the full offline QA -> frame tagging -> completeness gating ->
gap/segment extraction -> episode boundary pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass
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
    physical_min: float = -4.0
    physical_max: float = 4.0
    mad_threshold: float = 3.5
    max_gap_ns: int = 100_000_000
    min_segment_frames: int = 1
    min_modality_completeness: float = 0.90
    min_joint_completeness: float = 0.90
    blur_threshold: float = 100.0
    require_unique_source: bool = True
    bridge_short_gaps: bool = False
    anomaly_modalities: Tuple[str, ...] = ("joint_state",)
    range_modalities: Tuple[str, ...] = ("joint_state",)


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


def _require_builtin_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be a built-in int")
    return value


def _require_ordered_seq(value: object, name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, SequenceABC):
        raise ValueError(f"{name} must be an ordered sequence")
    return value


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


def run_episode_pipeline(
    payload: Mapping[str, Any],
    config: Optional[PipelineConfig] = None,
    required_modalities: Optional[Sequence[str]] = None,
) -> PipelineReport:
    """Run the full Python E06/E07/E08 + F01-F07 pipeline on a C++ JSON artifact."""
    if not isinstance(payload, MappingABC):
        raise ValueError("payload must be a mapping")

    cfg = config if config is not None else PipelineConfig()
    if not isinstance(cfg, PipelineConfig):
        raise ValueError("config must be a PipelineConfig")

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

    seed = _require_builtin_int(payload.get("seed"), "seed")
    if seed < 0:
        raise ValueError("seed must be >= 0")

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

        # E07: physical range (only on configured modalities; ignore expected missing gaps)
        range_rep: Optional[RangeCheckReport] = None
        outlier_set = set()
        if mod_name in cfg.range_modalities:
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
    req_mods = required_modalities
    if req_mods is None:
        expected_block = payload.get("expected")
        if isinstance(expected_block, MappingABC) and "required_modalities" in expected_block:
            req_mods = expected_block["required_modalities"]
    completeness = compute_multimodal_completeness(
        modality_masks,
        min_modality_completeness=cfg.min_modality_completeness,
        min_joint_completeness=cfg.min_joint_completeness,
        required_modalities=req_mods,
    )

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

    # F03: episode boundary detection
    episodes: List[EpisodeSlice] = []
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
        episodes = detect_episode_boundaries(timestamps_ns, state_signals=parsed_states)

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
        passed_gate=completeness.passed_gate,
    )
