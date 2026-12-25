"""Valid segment extraction, multi-modal completeness, and frame quality flags (F01-F07).

Pure Python standard-library implementation with zero third-party dependencies,
bridging single-frame QA/resampling outputs to embodied-AI training episode building.

Implemented in Phase 5:
- F05: FrameQualityFlag bitmask, generate_frame_quality_flags, flags_to_valid_mask
- F02: detect_missing_segments (interior neighbor-span vs boundary intra-segment span)
- F01: extract_valid_segments (strict split or short-gap bridging with fragment filtering)
- F04: compute_multimodal_completeness (per-modality & joint alignment completeness gate)

- F03: state-machine or joint-velocity episode boundaries
- F06/F07: Laplacian blur and grayscale exposure analysis
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass, field
from enum import Enum, IntFlag
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence


# ==========================================
# F05: 逐帧数据质量标签（IntFlag 位掩码）
# ==========================================
class FrameQualityFlag(IntFlag):
    """Per-frame composable quality bitmask aligned with C++ ResampleQuality.

    Note: Python 3.11+ normalizes negative integers passed directly to IntFlag
    (e.g., FrameQualityFlag(-255) becomes FrameQualityFlag.RAW). Always use
    parse_frame_quality_flag() / parse_frame_quality_flags() when deserializing
    external integer bitmasks.
    """

    NONE = 0
    RAW = 1 << 0
    INTERPOLATED = 1 << 1
    ZOH = 1 << 2
    MISSING = 1 << 3
    OUTLIER = 1 << 4
    NON_FINITE = 1 << 5
    BLURRY = 1 << 6
    BAD_EXPOSURE = 1 << 7


# 合法来源质量位集合（至少包含其一代表来源已确认）
SOURCE_QUALITY_MASK = (
    FrameQualityFlag.RAW | FrameQualityFlag.INTERPOLATED | FrameQualityFlag.ZOH
)

# 所有已定义质量位的合集，用于校验未知位
ALL_KNOWN_QUALITY_MASK = (
    FrameQualityFlag.RAW
    | FrameQualityFlag.INTERPOLATED
    | FrameQualityFlag.ZOH
    | FrameQualityFlag.MISSING
    | FrameQualityFlag.OUTLIER
    | FrameQualityFlag.NON_FINITE
    | FrameQualityFlag.BLURRY
    | FrameQualityFlag.BAD_EXPOSURE
)
_KNOWN_QUALITY_BITS = int(ALL_KNOWN_QUALITY_MASK)

# 默认致命缺陷掩码：缺失或非有限值直接判无效
FATAL_QUALITY_MASK = FrameQualityFlag.MISSING | FrameQualityFlag.NON_FINITE

# 严格训练准入掩码：同时剔除异常值、运动模糊与异常曝光帧
STRICT_REJECT_MASK = (
    FrameQualityFlag.MISSING
    | FrameQualityFlag.NON_FINITE
    | FrameQualityFlag.OUTLIER
    | FrameQualityFlag.BLURRY
    | FrameQualityFlag.BAD_EXPOSURE
)

_SOURCE_QUALITY_MAP: Dict[str, FrameQualityFlag] = {
    "RAW": FrameQualityFlag.RAW,
    "INTERPOLATED": FrameQualityFlag.INTERPOLATED,
    "ZOH": FrameQualityFlag.ZOH,
    "INVALID_GAP": FrameQualityFlag.MISSING,
}


# ==========================================
# F02 / F01 / F04 数据报告结构
# ==========================================
@dataclass(frozen=True)
class MissingSegment:
    """Contiguous invalid segment [start_idx, end_idx).

    duration_ns semantics:
    - If timestamps_ns is None: None.
    - For an interior missing segment (start_idx > 0 and end_idx < total_frames):
      timestamps_ns[end_idx] - timestamps_ns[start_idx - 1] (true temporal hole
      between neighboring valid frames).
    - For a leading (start_idx == 0) or trailing (end_idx == total_frames) segment:
      timestamps_ns[end_idx - 1] - timestamps_ns[start_idx] (intra-segment span;
      0 for a single missing frame).
    """

    start_idx: int
    end_idx: int
    frame_count: int
    duration_ns: Optional[int]
    is_hard_cut: bool


@dataclass(frozen=True)
class ValidSegment:
    """Extracted usable segment [start_idx, end_idx).

    Both start_idx and end_idx - 1 are guaranteed to be valid frames.
    duration_ns is always timestamps_ns[end_idx - 1] - timestamps_ns[start_idx]
    (0 for a single-frame segment) when timestamps_ns is provided, or None otherwise.
    Note: this intra-segment duration convention differs intentionally from
    MissingSegment's interior neighbor-span convention.
    """

    start_idx: int
    end_idx: int
    frame_count: int
    valid_frame_count: int
    missing_frame_count: int
    duration_ns: Optional[int]


@dataclass(frozen=True)
class ModalityCompleteness:
    modality: str
    total_frames: int
    valid_frames: int
    missing_frames: int
    completeness_rate: float


@dataclass(frozen=True)
class MultimodalCompletenessReport:
    total_frames: int
    modalities: Dict[str, ModalityCompleteness]
    joint_valid_mask: List[bool]
    joint_valid_frames: int
    joint_missing_frames: int
    joint_completeness_rate: float
    passed_gate: bool
    failed_modalities: List[str]
    missing_required_modalities: List[str] = field(default_factory=list)


# ==========================================
# F03 / F06 / F07 数据结构
# ==========================================
class EpisodeState(Enum):
    """Task state machine markers for F03 episode boundary detection."""

    IDLE = "IDLE"
    START = "START"
    RUNNING = "RUNNING"
    END = "END"
    RESET = "RESET"


@dataclass(frozen=True)
class EpisodeSlice:
    episode_id: int
    start_idx: int
    end_idx: int
    duration_ns: Optional[int]
    trigger_reason: str


@dataclass(frozen=True)
class ImageBlurReport:
    laplacian_variance: float
    is_blurry: bool
    threshold: float


@dataclass(frozen=True)
class ImageExposureReport:
    mean_intensity: float
    dark_pixel_ratio: float
    bright_pixel_ratio: float
    is_underexposed: bool
    is_overexposed: bool
    is_bad_exposure: bool


# ==========================================
# 内部参数校验辅助
# ==========================================
def _require_int(value: object, name: str) -> int:
    if isinstance(value, (bool, Enum)) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _require_non_negative_int(value: object, name: str) -> int:
    iv = _require_int(value, name)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0")
    return iv


def _require_sequence(value: object, name: str) -> Sequence[object]:
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, SequenceABC):
        raise ValueError(f"{name} must be an ordered sequence (not str/bytes/set/mapping)")
    return value


def _validate_bool_mask(mask: Sequence[bool], name: str = "valid_mask") -> List[bool]:
    seq = _require_sequence(mask, name)
    validated: List[bool] = []
    for i, item in enumerate(seq):
        if not isinstance(item, bool):
            raise ValueError(f"{name}[{i}] must be a bool")
        validated.append(item)
    return validated


def _validate_timestamps_ns(timestamps_ns: Sequence[int], expected_len: int) -> List[int]:
    seq = _require_sequence(timestamps_ns, "timestamps_ns")
    if len(seq) != expected_len:
        raise ValueError(
            f"timestamps_ns length ({len(seq)}) must match sequence length ({expected_len})"
        )
    validated: List[int] = []
    for i, ts in enumerate(seq):
        its = _require_int(ts, f"timestamps_ns[{i}]")
        if i > 0 and its < validated[i - 1]:
            raise ValueError(
                f"timestamps_ns must be non-decreasing at index {i} "
                f"(timestamps_ns[{i}] < timestamps_ns[{i - 1}])"
            )
        validated.append(its)
    return validated


def _validate_rate_threshold(value: float, name: str) -> float:
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    if isinstance(value, int):
        if value < 0 or value > 1:
            raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
        return float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    return 0.0 if value == 0.0 else float(value)


def _apply_index_flag(
    flags: List[FrameQualityFlag],
    indices: Optional[Sequence[int]],
    flag: FrameQualityFlag,
    name: str,
) -> None:
    if indices is None:
        return
    seq = _require_sequence(indices, name)
    n = len(flags)
    for pos, raw_idx in enumerate(seq):
        idx = _require_int(raw_idx, f"{name}[{pos}]")
        if idx < 0 or idx >= n:
            raise ValueError(f"{name}[{pos}] is out of bounds for [0, {n})")
        flags[idx] |= flag


# ==========================================
# F05: 逐帧数据质量标签生成与掩码投影
# ==========================================
def generate_frame_quality_flags(
    total_frames: int,
    source_qualities: Optional[Sequence[str]] = None,
    missing_indices: Optional[Sequence[int]] = None,
    outlier_indices: Optional[Sequence[int]] = None,
    non_finite_indices: Optional[Sequence[int]] = None,
    blurry_indices: Optional[Sequence[int]] = None,
    bad_exposure_indices: Optional[Sequence[int]] = None,
) -> List[FrameQualityFlag]:
    """Build per-frame FrameQualityFlag bitmasks from resampling and QA outputs.

    Args:
        total_frames: Total frame count (>= 0).
        source_qualities: Optional per-frame string labels from C++ ResampleQuality.
            Allowed values: "RAW", "INTERPOLATED", "ZOH", "INVALID_GAP".
            "INVALID_GAP" automatically sets FrameQualityFlag.MISSING.
        missing_indices: Optional 0-based indices of missing frames.
        outlier_indices: Optional 0-based indices flagged by anomaly/range detectors.
        non_finite_indices: Optional 0-based indices containing NaN/Inf.
        blurry_indices: Optional 0-based indices flagged by F06 blur detection.
        bad_exposure_indices: Optional 0-based indices flagged by F07 exposure detection.
    """
    n = _require_non_negative_int(total_frames, "total_frames")
    flags: List[FrameQualityFlag] = [FrameQualityFlag.NONE] * n

    if source_qualities is not None:
        sq_seq = _require_sequence(source_qualities, "source_qualities")
        if len(sq_seq) != n:
            raise ValueError(
                f"source_qualities length ({len(sq_seq)}) must match total_frames ({n})"
            )
        for i, q in enumerate(sq_seq):
            if not isinstance(q, str):
                raise ValueError(
                    f"source_qualities[{i}] must be a str (got {type(q).__name__}); "
                    f"expected one of {sorted(_SOURCE_QUALITY_MAP.keys())}"
                )
            if q not in _SOURCE_QUALITY_MAP:
                detail = f"={q!r}" if len(q) <= 64 else f" (len={len(q)})"
                raise ValueError(
                    f"source_qualities[{i}]{detail} is invalid; "
                    f"expected one of {sorted(_SOURCE_QUALITY_MAP.keys())}"
                )
            flags[i] |= _SOURCE_QUALITY_MAP[q]

    _apply_index_flag(flags, missing_indices, FrameQualityFlag.MISSING, "missing_indices")
    _apply_index_flag(flags, outlier_indices, FrameQualityFlag.OUTLIER, "outlier_indices")
    _apply_index_flag(flags, non_finite_indices, FrameQualityFlag.NON_FINITE, "non_finite_indices")
    _apply_index_flag(flags, blurry_indices, FrameQualityFlag.BLURRY, "blurry_indices")
    _apply_index_flag(
        flags, bad_exposure_indices, FrameQualityFlag.BAD_EXPOSURE, "bad_exposure_indices"
    )
    return flags


def _validate_quality_flag(flag: object, name: str) -> FrameQualityFlag:
    if not isinstance(flag, FrameQualityFlag):
        raise ValueError(f"{name} must be a FrameQualityFlag")
    raw = int(flag)
    if raw < 0 or (raw & ~_KNOWN_QUALITY_BITS) != 0:
        raise ValueError(
            f"{name} contains unknown quality bits outside 0..{_KNOWN_QUALITY_BITS}"
        )
    return flag


def _parse_raw_quality_flag(raw_value: object, name: str) -> FrameQualityFlag:
    if type(raw_value) is not int:
        raise ValueError(f"{name} must be a built-in int")
    if raw_value < 0:
        raise ValueError(f"{name} must be a non-negative integer bitmask")
    if (raw_value & ~_KNOWN_QUALITY_BITS) != 0:
        raise ValueError(
            f"{name} contains unknown quality bits outside 0..{_KNOWN_QUALITY_BITS} "
            f"(bit_length={raw_value.bit_length()})"
        )
    return FrameQualityFlag(raw_value)


def parse_frame_quality_flag(raw_value: int) -> FrameQualityFlag:
    """Safely deserialize an external raw integer bitmask into FrameQualityFlag.

    Validates that raw_value is a built-in non-negative int containing only defined
    quality bits BEFORE constructing FrameQualityFlag (preventing Python IntFlag's
    negative-integer normalization such as FrameQualityFlag(-255) -> RAW).
    Only validates bitmask legality; source-bit uniqueness is enforced separately
    by flags_to_valid_mask(..., require_unique_source=True).
    """
    return _parse_raw_quality_flag(raw_value, "raw_value")


def parse_frame_quality_flags(raw_values: Sequence[int]) -> List[FrameQualityFlag]:
    """Safely deserialize a sequence of external raw integer bitmasks."""
    seq = _require_sequence(raw_values, "raw_values")
    return [_parse_raw_quality_flag(raw, f"raw_values[{i}]") for i, raw in enumerate(seq)]


def flags_to_valid_mask(
    flags: Sequence[FrameQualityFlag],
    reject_mask: FrameQualityFlag = FATAL_QUALITY_MASK,
    require_source: bool = False,
    require_unique_source: bool = False,
) -> List[bool]:
    """Project FrameQualityFlag sequence to a boolean valid mask.

    A frame is valid iff:
    - (flag & reject_mask) == FrameQualityFlag.NONE, AND
    - source-bit check passes:
      - if require_unique_source=True: exactly 1 bit in SOURCE_QUALITY_MASK is set
        (0 or >= 2 source bits return False; supersedes require_source when both True),
      - elif require_source=True: at least 1 bit in SOURCE_QUALITY_MASK is set
        (rejects unannotated FrameQualityFlag.NONE while keeping multi-modal merged
        source bits compatible),
      - else: no source-bit requirement.

    Always validates reject_mask and every flag for unknown quality bits first.
    External integer bitmasks should be parsed via parse_frame_quality_flag(s) first.
    """
    validated_reject = _validate_quality_flag(reject_mask, "reject_mask")
    if not isinstance(require_source, bool):
        raise ValueError("require_source must be a bool")
    if not isinstance(require_unique_source, bool):
        raise ValueError("require_unique_source must be a bool")
    flag_seq = _require_sequence(flags, "flags")
    mask: List[bool] = []
    for i, flag in enumerate(flag_seq):
        validated_flag = _validate_quality_flag(flag, f"flags[{i}]")
        no_defect = (validated_flag & validated_reject) == FrameQualityFlag.NONE
        source_bits = int(validated_flag & SOURCE_QUALITY_MASK)
        if require_unique_source:
            # Portable O(1) check for popcount(source_bits) == 1 across all Python 3.x
            has_valid_source = source_bits != 0 and (source_bits & (source_bits - 1)) == 0
        elif require_source:
            has_valid_source = source_bits != 0
        else:
            has_valid_source = True
        mask.append(no_defect and has_valid_source)
    return mask


# ==========================================
# F02: 连续缺失区间检测
# ==========================================
def detect_missing_segments(
    valid_mask: Sequence[bool],
    timestamps_ns: Optional[Sequence[int]] = None,
    max_gap_ns: Optional[int] = None,
    max_gap_frames: Optional[int] = None,
) -> List[MissingSegment]:
    """Detect contiguous invalid (False) runs and classify hard-cut breakpoints.

    Duration convention when timestamps_ns is provided:
    - Interior gap (start_idx > 0 and end_idx < n):
      duration_ns = timestamps_ns[end_idx] - timestamps_ns[start_idx - 1]
      (measures the true temporal hole between adjacent valid frames).
    - Leading (start_idx == 0) or trailing (end_idx == n) gap:
      duration_ns = timestamps_ns[end_idx - 1] - timestamps_ns[start_idx]
      (intra-segment span; 0 for a single missing frame).

    A missing segment is marked is_hard_cut=True iff:
    - (max_gap_ns is not None and duration_ns > max_gap_ns), OR
    - (max_gap_frames is not None and frame_count > max_gap_frames).
    """
    mask = _validate_bool_mask(valid_mask, "valid_mask")
    n = len(mask)

    ts: Optional[List[int]] = None
    if timestamps_ns is not None:
        ts = _validate_timestamps_ns(timestamps_ns, n)

    validated_max_gap_ns: Optional[int] = None
    if max_gap_ns is not None:
        validated_max_gap_ns = _require_non_negative_int(max_gap_ns, "max_gap_ns")
        if ts is None:
            raise ValueError("timestamps_ns is required when max_gap_ns is specified")

    validated_max_gap_frames: Optional[int] = None
    if max_gap_frames is not None:
        validated_max_gap_frames = _require_non_negative_int(max_gap_frames, "max_gap_frames")

    segments: List[MissingSegment] = []
    i = 0
    while i < n:
        if mask[i]:
            i += 1
            continue
        start = i
        while i < n and not mask[i]:
            i += 1
        end = i
        frame_count = end - start

        duration_ns: Optional[int]
        if ts is None:
            duration_ns = None
        elif start > 0 and end < n:
            duration_ns = ts[end] - ts[start - 1]
        else:
            duration_ns = ts[end - 1] - ts[start]

        exceeds_time = (
            validated_max_gap_ns is not None
            and duration_ns is not None
            and duration_ns > validated_max_gap_ns
        )
        exceeds_frames = (
            validated_max_gap_frames is not None and frame_count > validated_max_gap_frames
        )

        segments.append(
            MissingSegment(
                start_idx=start,
                end_idx=end,
                frame_count=frame_count,
                duration_ns=duration_ns,
                is_hard_cut=exceeds_time or exceeds_frames,
            )
        )

    return segments


# ==========================================
# F01: 连续有效区间提取与碎片过滤
# ==========================================
def extract_valid_segments(
    valid_mask: Sequence[bool],
    timestamps_ns: Optional[Sequence[int]] = None,
    max_gap_ns: Optional[int] = None,
    max_gap_frames: Optional[int] = None,
    min_frames: int = 1,
    min_duration_ns: Optional[int] = None,
    bridge_short_gaps: bool = False,
) -> List[ValidSegment]:
    """Extract contiguous usable segments and filter out short fragments.

    Segment duration convention (when timestamps_ns is provided):
    - duration_ns = timestamps_ns[end_idx - 1] - timestamps_ns[start_idx]
      (0 for a single-frame segment). Note that this differs from F02's
      interior missing-segment neighbor-span definition.

    Splitting behavior:
    - bridge_short_gaps=False (default): split on every invalid frame; every
      output ValidSegment contains only valid frames (missing_frame_count == 0).
    - bridge_short_gaps=True: split only on F02 missing segments where
      is_hard_cut is True, allowing short interior gaps (<= max_gap_ns and
      <= max_gap_frames) to stay inside the segment while trimming any leading
      or trailing invalid frames so start_idx and end_idx - 1 are always valid.
      Requires at least one of max_gap_ns or max_gap_frames to prevent
      unbounded gap bridging.

    Filtering behavior:
    - Keeps a segment iff valid_frame_count >= min_frames AND
      (min_duration_ns is None or duration_ns >= min_duration_ns).
    """
    mask = _validate_bool_mask(valid_mask, "valid_mask")
    n = len(mask)

    ts: Optional[List[int]] = None
    if timestamps_ns is not None:
        ts = _validate_timestamps_ns(timestamps_ns, n)

    validated_min_frames = _require_int(min_frames, "min_frames")
    if validated_min_frames < 1:
        raise ValueError("min_frames must be >= 1")

    validated_min_duration_ns: Optional[int] = None
    if min_duration_ns is not None:
        validated_min_duration_ns = _require_non_negative_int(min_duration_ns, "min_duration_ns")
        if ts is None:
            raise ValueError("timestamps_ns is required when min_duration_ns is specified")

    if not isinstance(bridge_short_gaps, bool):
        raise ValueError("bridge_short_gaps must be a bool")

    if bridge_short_gaps and max_gap_ns is None and max_gap_frames is None:
        raise ValueError(
            "bridge_short_gaps=True requires at least one of max_gap_ns or max_gap_frames"
        )

    # Validate max_gap_* consistently even when bridge_short_gaps is False
    if max_gap_ns is not None:
        _require_non_negative_int(max_gap_ns, "max_gap_ns")
        if ts is None:
            raise ValueError("timestamps_ns is required when max_gap_ns is specified")
    if max_gap_frames is not None:
        _require_non_negative_int(max_gap_frames, "max_gap_frames")

    if n == 0:
        return []

    raw_chunks: List[tuple[int, int]] = []
    if not bridge_short_gaps:
        i = 0
        while i < n:
            if not mask[i]:
                i += 1
                continue
            start = i
            while i < n and mask[i]:
                i += 1
            raw_chunks.append((start, i))
    else:
        missing_segs = detect_missing_segments(
            mask,
            timestamps_ns=ts,
            max_gap_ns=max_gap_ns,
            max_gap_frames=max_gap_frames,
        )
        hard_cuts = [seg for seg in missing_segs if seg.is_hard_cut]
        cursor = 0
        for cut in hard_cuts:
            if cursor < cut.start_idx:
                raw_chunks.append((cursor, cut.start_idx))
            cursor = cut.end_idx
        if cursor < n:
            raw_chunks.append((cursor, n))

    results: List[ValidSegment] = []
    for chunk_start, chunk_end in raw_chunks:
        s = chunk_start
        e = chunk_end
        while s < e and not mask[s]:
            s += 1
        while e > s and not mask[e - 1]:
            e -= 1
        if s >= e:
            continue

        frame_count = e - s
        valid_count = sum(1 for idx in range(s, e) if mask[idx])
        missing_count = frame_count - valid_count
        duration_ns = (ts[e - 1] - ts[s]) if ts is not None else None

        if valid_count < validated_min_frames:
            continue
        if (
            validated_min_duration_ns is not None
            and duration_ns is not None
            and duration_ns < validated_min_duration_ns
        ):
            continue

        results.append(
            ValidSegment(
                start_idx=s,
                end_idx=e,
                frame_count=frame_count,
                valid_frame_count=valid_count,
                missing_frame_count=missing_count,
                duration_ns=duration_ns,
            )
        )

    return results


# ==========================================
# F04: 多模态数据完整率计算与准入门槛判定
# ==========================================
def compute_multimodal_completeness(
    modality_masks: Mapping[str, Sequence[bool]],
    min_modality_completeness: Optional[float] = None,
    min_joint_completeness: Optional[float] = None,
    required_modalities: Optional[Sequence[str]] = None,
) -> MultimodalCompletenessReport:
    """Compute per-modality and joint-aligned completeness across sensor streams.

    Training admission gate (passed_gate) requires:
    - total_frames > 0 AND joint_valid_frames > 0 (at least one jointly aligned valid frame),
    - all required_modalities (if specified) are present by exact string match,
    - all present modalities meet min_modality_completeness (if specified), AND
    - joint_completeness_rate meets min_joint_completeness (if specified).
    """
    if not isinstance(modality_masks, MappingABC) or not modality_masks:
        raise ValueError("modality_masks must be a non-empty mapping of modality name to bool mask")

    min_mod_thr: Optional[float] = None
    if min_modality_completeness is not None:
        min_mod_thr = _validate_rate_threshold(
            min_modality_completeness, "min_modality_completeness"
        )

    min_joint_thr: Optional[float] = None
    if min_joint_completeness is not None:
        min_joint_thr = _validate_rate_threshold(
            min_joint_completeness, "min_joint_completeness"
        )

    dedup_required: List[str] = []
    if required_modalities is not None:
        req_seq = _require_sequence(required_modalities, "required_modalities")
        seen_required = set()
        for i, req_name in enumerate(req_seq):
            if not isinstance(req_name, str) or not req_name.strip():
                raise ValueError(
                    f"required_modalities[{i}] must be a non-empty, non-whitespace string"
                )
            if req_name not in seen_required:
                seen_required.add(req_name)
                dedup_required.append(req_name)

    validated_masks: Dict[str, List[bool]] = {}
    expected_len: Optional[int] = None
    for name, raw_mask in modality_masks.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("modality names must be non-empty, non-whitespace strings")
        mask = _validate_bool_mask(raw_mask, f"modality_masks[{name!r}]")
        if expected_len is None:
            expected_len = len(mask)
        elif len(mask) != expected_len:
            raise ValueError(
                f"modality {name!r} length ({len(mask)}) does not match expected length ({expected_len})"
            )
        validated_masks[name] = mask

    total_frames = expected_len if expected_len is not None else 0
    modality_reports: Dict[str, ModalityCompleteness] = {}
    failed_modalities: List[str] = []

    for name, mask in validated_masks.items():
        valid_count = sum(1 for v in mask if v)
        missing_count = total_frames - valid_count
        rate = (valid_count / total_frames) if total_frames > 0 else 0.0
        modality_reports[name] = ModalityCompleteness(
            modality=name,
            total_frames=total_frames,
            valid_frames=valid_count,
            missing_frames=missing_count,
            completeness_rate=rate,
        )
        if min_mod_thr is not None and rate < min_mod_thr:
            failed_modalities.append(name)

    missing_required_modalities = [m for m in dedup_required if m not in validated_masks]
    failed_modalities.extend(missing_required_modalities)

    mask_list = list(validated_masks.values())
    joint_valid_mask = [all(m[i] for m in mask_list) for i in range(total_frames)]
    joint_valid_frames = sum(1 for v in joint_valid_mask if v)
    joint_missing_frames = total_frames - joint_valid_frames
    joint_rate = (joint_valid_frames / total_frames) if total_frames > 0 else 0.0

    passed_gate = (
        total_frames > 0
        and joint_valid_frames > 0
        and len(missing_required_modalities) == 0
        and len(failed_modalities) == 0
        and (min_joint_thr is None or joint_rate >= min_joint_thr)
    )

    return MultimodalCompletenessReport(
        total_frames=total_frames,
        modalities=modality_reports,
        joint_valid_mask=joint_valid_mask,
        joint_valid_frames=joint_valid_frames,
        joint_missing_frames=joint_missing_frames,
        joint_completeness_rate=joint_rate,
        passed_gate=passed_gate,
        failed_modalities=failed_modalities,
        missing_required_modalities=missing_required_modalities,
    )


# ==========================================
# F03 / F06 / F07 输入校验
# ==========================================
def _finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, Enum)) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _non_negative_float(value: object, name: str) -> float:
    result = _finite_float(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return result


def _validate_gray_image(
    gray_image: Sequence[Sequence[float]], min_rows: int, min_cols: int
) -> List[List[float]]:
    rows = _require_sequence(gray_image, "gray_image")
    if len(rows) < min_rows:
        raise ValueError(f"gray_image must have at least {min_rows} rows")
    image: List[List[float]] = []
    width: Optional[int] = None
    for r, row in enumerate(rows):
        pixels = _require_sequence(row, f"gray_image[{r}]")
        if width is None:
            width = len(pixels)
            if width < min_cols:
                raise ValueError(f"gray_image must have at least {min_cols} columns")
        elif len(pixels) != width:
            raise ValueError(f"gray_image[{r}] must have {width} columns")
        image.append([
            _finite_float(pixel, f"gray_image[{r}][{c}]")
            for c, pixel in enumerate(pixels)
        ])
    return image


def _validate_joint_velocities(
    joint_velocities: Sequence[Sequence[float]], n: int
) -> List[List[float]]:
    frames = _require_sequence(joint_velocities, "joint_velocities")
    if len(frames) != n:
        raise ValueError("joint_velocities length must match timestamps_ns")
    result: List[List[float]] = []
    width: Optional[int] = None
    for i, frame in enumerate(frames):
        joints = _require_sequence(frame, f"joint_velocities[{i}]")
        if not joints:
            raise ValueError(f"joint_velocities[{i}] must be non-empty")
        if width is None:
            width = len(joints)
        elif len(joints) != width:
            raise ValueError(f"joint_velocities[{i}] has inconsistent joint dimension")
        result.append([
            _finite_float(v, f"joint_velocities[{i}][{j}]")
            for j, v in enumerate(joints)
        ])
    return result


# ==========================================
# F03: 状态机 / 关节速度驱动的 Episode 边界
# ==========================================
def detect_episode_boundaries(
    timestamps_ns: Sequence[int],
    state_signals: Optional[Sequence[EpisodeState]] = None,
    joint_velocities: Optional[Sequence[Sequence[float]]] = None,
    idle_velocity_threshold: float = 1e-2,
    min_episode_frames: int = 1,
    min_idle_frames: int = 1,
    trim_trailing_idle: bool = False,
) -> List[EpisodeSlice]:
    """Extract half-open episode slices using states or joint velocities.

    States take precedence when both inputs are supplied. State-driven slices
    retain terminal frames unless trailing idle trimming is explicitly enabled.
    Velocity-driven slices always exclude the idle run that closes them, and
    trim an unfinished trailing idle run at end of stream. Numeric velocity
    inputs and idle_velocity_threshold are evaluated in IEEE 754 float64.
    """
    timestamps = _require_sequence(timestamps_ns, "timestamps_ns")
    ts = _validate_timestamps_ns(timestamps_ns, len(timestamps))
    n = len(ts)
    if state_signals is None and joint_velocities is None:
        raise ValueError("state_signals or joint_velocities must be provided")
    threshold = _non_negative_float(idle_velocity_threshold, "idle_velocity_threshold")
    min_frames = _require_int(min_episode_frames, "min_episode_frames")
    min_idle = _require_int(min_idle_frames, "min_idle_frames")
    if min_frames < 1 or min_idle < 1:
        raise ValueError("min_episode_frames and min_idle_frames must be >= 1")
    if not isinstance(trim_trailing_idle, bool):
        raise ValueError("trim_trailing_idle must be a bool")

    states: Optional[List[EpisodeState]] = None
    if state_signals is not None:
        seq = _require_sequence(state_signals, "state_signals")
        if len(seq) != n:
            raise ValueError("state_signals length must match timestamps_ns")
        states = []
        for i, state in enumerate(seq):
            if not isinstance(state, EpisodeState):
                raise ValueError(f"state_signals[{i}] must be an EpisodeState")
            states.append(state)

    velocities = (
        _validate_joint_velocities(joint_velocities, n)
        if joint_velocities is not None else None
    )
    idle = (
        [all(abs(v) <= threshold for v in frame) for frame in velocities]
        if velocities is not None else None
    )
    episodes: List[EpisodeSlice] = []

    def close(start: int, end: int, reason: str, trim: bool = False) -> None:
        if trim and idle is not None:
            while end > start and idle[end - 1]:
                end -= 1
        if end - start >= min_frames:
            episodes.append(EpisodeSlice(
                episode_id=len(episodes), start_idx=start, end_idx=end,
                duration_ns=ts[end - 1] - ts[start], trigger_reason=reason,
            ))

    active_start: Optional[int] = None
    if states is not None:
        for i, state in enumerate(states):
            if state is EpisodeState.START:
                if active_start is not None:
                    close(active_start, i, "next_start", trim_trailing_idle)
                active_start = i
            elif state is EpisodeState.RUNNING:
                if active_start is None:
                    active_start = i
            elif state in (EpisodeState.END, EpisodeState.RESET):
                if active_start is not None:
                    reason = "state_end" if state is EpisodeState.END else "state_reset"
                    close(active_start, i + 1, reason, trim_trailing_idle)
                    active_start = None
            elif state is EpisodeState.IDLE and active_start is not None:
                close(active_start, i, "state_idle", trim_trailing_idle)
                active_start = None
        if active_start is not None:
            close(active_start, n, "end_of_stream", trim_trailing_idle)
    else:
        assert idle is not None
        idle_start: Optional[int] = None
        for i, is_idle in enumerate(idle):
            if not is_idle:
                if active_start is None:
                    active_start = i
                idle_start = None
            elif active_start is not None:
                if idle_start is None:
                    idle_start = i
                if i - idle_start + 1 >= min_idle:
                    close(active_start, idle_start, "velocity_idle")
                    active_start = None
                    idle_start = None
        if active_start is not None:
            close(active_start, idle_start if idle_start is not None else n, "end_of_stream")
    return episodes


# ==========================================
# F06: 内部像素的 4 邻域 Laplacian 总体方差
# ==========================================
def _exact_laplacian_pvariance(image: Sequence[Sequence[float]]) -> Fraction:
    """Compute exact population variance of the 4-neighbor Laplacian on interior pixels."""
    exact = [[Fraction.from_float(v) for v in row] for row in image]
    responses = [
        exact[r - 1][c] + exact[r + 1][c] + exact[r][c - 1] + exact[r][c + 1]
        - 4 * exact[r][c]
        for r in range(1, len(exact) - 1)
        for c in range(1, len(exact[0]) - 1)
    ]
    return statistics.pvariance(responses)


def compute_laplacian_variance(
    gray_image: Sequence[Sequence[float]],
    blur_threshold: float = 100.0,
) -> ImageBlurReport:
    """Compute population variance of the 4-neighbor Laplacian on interior pixels.

    Pixel values and blur_threshold are evaluated as finite IEEE 754 float64
    numbers. Near-threshold, overflowing, or underflowing cases fall back to
    exact rational comparison. If the variance itself exceeds the float range,
    raise OverflowError.
    """
    threshold = _non_negative_float(blur_threshold, "blur_threshold")
    image = _validate_gray_image(gray_image, min_rows=3, min_cols=3)

    def laplacian_terms(r: int, c: int) -> tuple[float, ...]:
        center = -image[r][c]
        return (image[r - 1][c], image[r + 1][c], image[r][c - 1], image[r][c + 1],
                center, center, center, center)

    need_exact = False
    variance = 0.0
    scale = 0.0
    try:
        # Center in the convolution sum itself so a large common response cannot
        # round away small differences before the variance is computed.
        negative_anchor = tuple(-v for v in laplacian_terms(1, 1))
        diffs = [
            math.fsum(laplacian_terms(r, c) + negative_anchor)
            for r in range(1, len(image) - 1)
            for c in range(1, len(image[0]) - 1)
        ]
        if not all(math.isfinite(v) for v in diffs):
            raise OverflowError
        scale = max(abs(v) for v in diffs)
        if scale == 0.0:
            variance = 0.0
        elif 1e-140 <= scale <= 1e140:
            # Direct centered variance avoids sqrt-then-square rounding error.
            mean_d = math.fsum(diffs) / len(diffs)
            variance = math.fsum((v - mean_d) ** 2 for v in diffs) / len(diffs)
            if not math.isfinite(variance):
                raise OverflowError
        else:
            scaled = [v / scale for v in diffs]
            mean_scaled = math.fsum(scaled) / len(scaled)
            deviations = [v - mean_scaled for v in scaled]
            max_dev = max(abs(v) for v in deviations)
            if max_dev == 0.0:
                variance = 0.0
            else:
                scaled_var = (
                    math.fsum((v / max_dev) ** 2 for v in deviations) / len(deviations)
                )
                factor = max_dev * scale
                sq = factor * factor
                variance = scaled_var * sq
                if not (math.isfinite(factor) and math.isfinite(sq) and math.isfinite(variance)):
                    raise OverflowError
    except OverflowError:
        need_exact = True

    if (
        need_exact
        or (
            scale > 0.0
            and (
                math.isclose(variance, threshold, rel_tol=1e-11, abs_tol=1e-300)
                or (variance == 0.0 and threshold <= 1e-300)
            )
        )
    ):
        exact_var = _exact_laplacian_pvariance(image)
        is_blurry = exact_var < Fraction.from_float(threshold)
        try:
            variance = float(exact_var)
        except OverflowError:
            raise OverflowError("Laplacian variance exceeds the float range") from None
    else:
        is_blurry = variance < threshold

    return ImageBlurReport(variance, is_blurry, threshold)


# ==========================================
# F07: 灰度曝光质量分析
# ==========================================
def analyze_exposure(
    gray_image: Sequence[Sequence[float]],
    dark_pixel_threshold: float = 15.0,
    bright_pixel_threshold: float = 240.0,
    max_dark_ratio: float = 0.5,
    max_bright_ratio: float = 0.5,
    min_mean_intensity: float = 25.0,
    max_mean_intensity: float = 230.0,
) -> ImageExposureReport:
    """Analyze finite IEEE 754 float64 grayscale pixels using inclusive pixel thresholds.

    Constant images short-circuit to exact pixel mean; overflowing or
    near-threshold means fall back to exact rational sum comparison.
    """
    dark = _non_negative_float(dark_pixel_threshold, "dark_pixel_threshold")
    bright = _non_negative_float(bright_pixel_threshold, "bright_pixel_threshold")
    if dark >= bright:
        raise ValueError("dark_pixel_threshold must be less than bright_pixel_threshold")
    max_dark = _validate_rate_threshold(max_dark_ratio, "max_dark_ratio")
    max_bright = _validate_rate_threshold(max_bright_ratio, "max_bright_ratio")
    min_mean = _non_negative_float(min_mean_intensity, "min_mean_intensity")
    max_mean = _non_negative_float(max_mean_intensity, "max_mean_intensity")
    if min_mean > max_mean:
        raise ValueError("min_mean_intensity must be <= max_mean_intensity")
    image = _validate_gray_image(gray_image, min_rows=1, min_cols=1)
    pixels = [v for row in image for v in row]
    n = len(pixels)
    min_p = min(pixels)
    max_p = max(pixels)
    if min_p == max_p:
        mean = min_p
        under_mean = mean < min_mean
        over_mean = mean > max_mean
    else:
        need_exact = False
        try:
            mean = math.fsum(pixels) / n
        except OverflowError:
            need_exact = True
            mean = 0.0
        if (
            need_exact
            or math.isclose(mean, min_mean, rel_tol=1e-11, abs_tol=1e-300)
            or math.isclose(mean, max_mean, rel_tol=1e-11, abs_tol=1e-300)
        ):
            exact_sum = sum((Fraction.from_float(v) for v in pixels), Fraction(0))
            mean = float(exact_sum / n)
            under_mean = exact_sum < n * Fraction.from_float(min_mean)
            over_mean = exact_sum > n * Fraction.from_float(max_mean)
        else:
            under_mean = mean < min_mean
            over_mean = mean > max_mean
    dark_ratio = sum(v <= dark for v in pixels) / n
    bright_ratio = sum(v >= bright for v in pixels) / n
    under = under_mean or dark_ratio > max_dark
    over = over_mean or bright_ratio > max_bright
    return ImageExposureReport(mean, dark_ratio, bright_ratio, under, over, under or over)
