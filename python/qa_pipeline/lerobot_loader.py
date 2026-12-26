"""LeRobot v2.0 / v2.1 dataset metadata & episode loader (pure stdlib + optional pyarrow).

Supported formats:
- LeRobot v2.1 / v2.0 metadata layout (meta/info.json, episodes.jsonl, tasks.jsonl,
  optional episodes_stats.jsonl; v2.0 global stats.json is detected and NOT misapplied
  to per-episode mean comparisons).
- Tabular episode shards:
  - Real ``.parquet`` via optional ``pyarrow.parquet`` (when installed)
  - Project custom zero-dep ``.jsonl`` / ``.csv`` shards (for offline CI regression)
- Explicitly rejects unsupported LeRobot v3.0 multi-episode shard layouts and guards
  all template-expanded paths against directory traversal outside ``dataset_root``.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LeRobotEpisodeMeta:
    episode_index: int
    length: int
    tasks: Tuple[str, ...]


@dataclass(frozen=True)
class LeRobotDatasetMeta:
    dataset_root: Path
    codebase_version: str
    fps: float
    chunks_size: int
    total_episodes: int
    total_frames: int
    data_path_template: str
    video_path_template: Optional[str]
    features: Dict[str, Dict[str, Any]]
    video_keys: Tuple[str, ...]
    embedded_image_keys: Tuple[str, ...]
    video_mode: str  # "mp4_streams" | "no_video_stream" | "embedded_image_unsupported"
    data_format: str  # "parquet" | "custom_jsonl" | "custom_csv"
    episodes: Tuple[LeRobotEpisodeMeta, ...]
    tasks_by_index: Dict[int, str]
    episode_stats: Dict[int, Dict[str, Any]]
    has_global_stats_only: bool
    metadata_warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class LeRobotEpisodeData:
    episode_index: int
    expected_length: int
    actual_length: int
    timestamps_ns: List[int]
    timestamp_source: str  # "recorded_timestamp" | "logical_frame_index"
    frame_indices: List[int]
    global_indices: List[int]
    task_indices: List[int]
    states: Optional[List[List[float]]]
    actions: Optional[List[List[float]]]
    state_dim: Optional[int]
    action_dim: Optional[int]
    video_paths: Dict[str, Path]
    expected_stats: Optional[Dict[str, Any]]
    structural_errors: Tuple[str, ...] = ()
    dimension_errors: Tuple[str, ...] = ()
    non_finite_state_frames: Tuple[int, ...] = ()
    non_finite_action_frames: Tuple[int, ...] = ()


def _require_strict_int(val: Any, name: str, *, min_val: Optional[int] = None) -> int:
    if type(val) is not int:
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    return val


def _parse_float_token(val: Any) -> float:
    """Convert numeric or RFC-8259-safe string token ('NaN'/'Inf'/null) into float."""
    if val is None:
        return math.nan
    if type(val) is bool:
        raise ValueError("boolean cannot be parsed as numeric sensor value")
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("nan", "+nan", "-nan"):
            return math.nan
        if s in ("inf", "+inf", "infinity", "+infinity"):
            return math.inf
        if s in ("-inf", "-infinity"):
            return -math.inf
        return float(s)
    raise ValueError(f"unsupported numeric value type: {type(val).__name__}")


def _resolve_safe_path(root: Path, template: str, **kwargs: Any) -> Path:
    try:
        rel = template.format(**kwargs)
    except Exception as exc:
        raise ValueError(f"failed to format path template {template!r}: {exc}") from exc
    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"template path {rel!r} escapes dataset root {root_resolved}"
        ) from exc
    return candidate


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fp:
        for line_no, raw in enumerate(fp, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path.name}:{line_no} must be a JSON object")
            rows.append(obj)
    return rows


def load_lerobot_dataset_meta(dataset_root: Path) -> LeRobotDatasetMeta:
    """Load and validate LeRobot v2.0 / v2.1 metadata files."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"LeRobot dataset root not found: {root}")

    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"missing required LeRobot metadata file: {info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise ValueError("meta/info.json must contain a JSON object")

    version = str(info.get("codebase_version", "")).strip()
    if version.startswith("v3"):
        raise ValueError(
            f"LeRobot codebase_version '{version}' uses v3.0 multi-episode shards and is not "
            "supported in v0.9.0; expected v2.0 or v2.1"
        )
    if not (version.startswith("v2.") or version == "v2"):
        raise ValueError(
            f"unsupported LeRobot codebase_version '{version}' (expected v2.0 or v2.1)"
        )

    raw_fps = info.get("fps")
    if type(raw_fps) is bool or not isinstance(raw_fps, (int, float)) or not math.isfinite(raw_fps) or raw_fps <= 0:
        raise ValueError(f"meta/info.json fps must be a finite positive number, got {raw_fps!r}")
    fps = float(raw_fps)

    chunks_size = _require_strict_int(info.get("chunks_size", 1000), "chunks_size", min_val=1)
    total_episodes = _require_strict_int(info.get("total_episodes"), "total_episodes", min_val=0)
    total_frames = _require_strict_int(info.get("total_frames"), "total_frames", min_val=0)

    data_path_tpl = info.get("data_path")
    if not isinstance(data_path_tpl, str) or not data_path_tpl.strip():
        raise ValueError("meta/info.json missing valid string data_path template")

    video_path_tpl = info.get("video_path")
    if video_path_tpl is not None and (not isinstance(video_path_tpl, str) or not video_path_tpl.strip()):
        raise ValueError("meta/info.json video_path must be null or a non-empty template string")

    features = info.get("features")
    if not isinstance(features, dict) or not features:
        raise ValueError("meta/info.json must define a non-empty features object")

    video_keys = tuple(
        k for k, spec in features.items() if isinstance(spec, dict) and spec.get("dtype") == "video"
    )
    embedded_image_keys = tuple(
        k for k, spec in features.items() if isinstance(spec, dict) and spec.get("dtype") == "image"
    )
    if embedded_image_keys and not video_keys:
        video_mode = "embedded_image_unsupported"
    elif video_keys and video_path_tpl is not None:
        video_mode = "mp4_streams"
    else:
        video_mode = "no_video_stream"

    lower_tpl = data_path_tpl.lower()
    if lower_tpl.endswith(".parquet"):
        data_format = "parquet"
    elif lower_tpl.endswith(".jsonl"):
        data_format = "custom_jsonl"
    elif lower_tpl.endswith(".csv"):
        data_format = "custom_csv"
    else:
        raise ValueError(f"unsupported data_path extension in template: {data_path_tpl!r}")

    episodes_path = meta_dir / "episodes.jsonl"
    if not episodes_path.is_file():
        raise FileNotFoundError(
            f"missing required LeRobot v2 metadata file: {episodes_path}"
        )
    ep_rows = _read_jsonl(episodes_path)
    episodes_list: List[LeRobotEpisodeMeta] = []
    warnings: List[str] = []

    for expected_idx, row in enumerate(ep_rows):
        ep_idx = _require_strict_int(row.get("episode_index"), f"episodes[{expected_idx}].episode_index", min_val=0)
        if ep_idx != expected_idx:
            raise ValueError(
                f"episodes.jsonl episode_index discontinuity: expected {expected_idx}, got {ep_idx}"
            )
        ep_len = _require_strict_int(row.get("length"), f"episodes[{expected_idx}].length", min_val=0)
        raw_tasks = row.get("tasks", [])
        if not isinstance(raw_tasks, list) or not all(isinstance(t, str) for t in raw_tasks):
            raise ValueError(f"episodes[{expected_idx}].tasks must be a list of strings")
        episodes_list.append(LeRobotEpisodeMeta(episode_index=ep_idx, length=ep_len, tasks=tuple(raw_tasks)))

    if len(episodes_list) != total_episodes:
        raise ValueError(
            f"info.json total_episodes ({total_episodes}) != episodes.jsonl count ({len(episodes_list)})"
        )
    sum_lengths = sum(e.length for e in episodes_list)
    if sum_lengths != total_frames:
        raise ValueError(
            f"info.json total_frames ({total_frames}) != sum(episodes.jsonl length) ({sum_lengths})"
        )

    tasks_by_index: Dict[int, str] = {}
    tasks_path = meta_dir / "tasks.jsonl"
    if tasks_path.is_file():
        for row in _read_jsonl(tasks_path):
            t_idx = _require_strict_int(row.get("task_index"), "task_index", min_val=0)
            task_str = row.get("task")
            if not isinstance(task_str, str):
                raise ValueError(f"tasks.jsonl task for index {t_idx} must be a string")
            tasks_by_index[t_idx] = task_str
        known_task_texts = set(tasks_by_index.values())
        for ep in episodes_list:
            for t in ep.tasks:
                if known_task_texts and t not in known_task_texts:
                    warnings.append(f"episode {ep.episode_index} references unknown task {t!r}")
    else:
        warnings.append("meta/tasks.jsonl not found; task referential check skipped")

    episode_stats: Dict[int, Dict[str, Any]] = {}
    ep_stats_path = meta_dir / "episodes_stats.jsonl"
    global_stats_path = meta_dir / "stats.json"
    has_global_stats_only = False
    if ep_stats_path.is_file():
        for row in _read_jsonl(ep_stats_path):
            ep_idx = _require_strict_int(row.get("episode_index"), "episodes_stats.episode_index", min_val=0)
            stats_obj = row.get("stats")
            if not isinstance(stats_obj, dict):
                raise ValueError(f"episodes_stats.jsonl episode {ep_idx} missing stats object")
            episode_stats[ep_idx] = stats_obj
    elif global_stats_path.is_file():
        has_global_stats_only = True
        warnings.append(
            "only v2.0 global meta/stats.json found (no per-episode episodes_stats.jsonl); "
            "per-episode stats cross-check skipped"
        )

    return LeRobotDatasetMeta(
        dataset_root=root,
        codebase_version=version,
        fps=fps,
        chunks_size=chunks_size,
        total_episodes=total_episodes,
        total_frames=total_frames,
        data_path_template=data_path_tpl,
        video_path_template=video_path_tpl,
        features=features,
        video_keys=video_keys,
        embedded_image_keys=embedded_image_keys,
        video_mode=video_mode,
        data_format=data_format,
        episodes=tuple(episodes_list),
        tasks_by_index=tasks_by_index,
        episode_stats=episode_stats,
        has_global_stats_only=has_global_stats_only,
        metadata_warnings=tuple(warnings),
    )


def _read_episode_rows(path: Path, data_format: str) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"episode data file not found: {path}")

    if data_format == "parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read real Parquet shard {path}: optional dependency 'pyarrow' is not installed. "
                "Install pyarrow (e.g. `pip install pyarrow`) or export shards to JSONL/CSV."
            ) from exc
        table = pq.read_table(path)
        return table.to_pylist()

    if data_format == "custom_jsonl":
        return _read_jsonl(path)

    if data_format == "custom_csv":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            for raw in reader:
                row: Dict[str, Any] = {}
                for k, v in raw.items():
                    if k is None:
                        continue
                    s = v.strip() if isinstance(v, str) else v
                    if isinstance(s, str) and s.startswith("[") and s.endswith("]"):
                        row[k] = json.loads(s)
                    elif k in ("frame_index", "episode_index", "index", "task_index"):
                        row[k] = int(s)
                    elif k == "timestamp":
                        row[k] = _parse_float_token(s)
                    else:
                        row[k] = s
                rows.append(row)
        return rows

    raise ValueError(f"unsupported data_format: {data_format}")


def _expected_feature_dim(features: Mapping[str, Dict[str, Any]], key: str) -> Optional[int]:
    spec = features.get(key)
    if not isinstance(spec, dict):
        return None
    shape = spec.get("shape")
    if isinstance(shape, list) and len(shape) == 1 and type(shape[0]) is int and shape[0] >= 1:
        return shape[0]
    return None


def load_lerobot_episode(meta: LeRobotDatasetMeta, episode_index: int) -> LeRobotEpisodeData:
    """Load one LeRobot episode shard with strict path, index, dimension, and NaN/Inf parsing."""
    if episode_index < 0 or episode_index >= len(meta.episodes):
        raise IndexError(f"episode_index {episode_index} out of range [0, {len(meta.episodes)})")

    ep_meta = meta.episodes[episode_index]
    chunk = episode_index // meta.chunks_size

    data_file = _resolve_safe_path(
        meta.dataset_root,
        meta.data_path_template,
        episode_chunk=chunk,
        episode_index=episode_index,
    )
    video_paths: Dict[str, Path] = {}
    if meta.video_mode == "mp4_streams" and meta.video_path_template is not None:
        for vkey in meta.video_keys:
            video_paths[vkey] = _resolve_safe_path(
                meta.dataset_root,
                meta.video_path_template,
                episode_chunk=chunk,
                episode_index=episode_index,
                video_key=vkey,
            )

    rows = _read_episode_rows(data_file, meta.data_format)
    structural_errors: List[str] = []
    dimension_errors: List[str] = []

    if len(rows) != ep_meta.length:
        structural_errors.append(
            f"row count {len(rows)} != episodes.jsonl length {ep_meta.length}"
        )

    has_state = "observation.state" in meta.features
    has_action = "action" in meta.features
    exp_state_dim = _expected_feature_dim(meta.features, "observation.state") if has_state else None
    exp_action_dim = _expected_feature_dim(meta.features, "action") if has_action else None

    states: Optional[List[List[float]]] = [] if has_state else None
    actions: Optional[List[List[float]]] = [] if has_action else None
    non_finite_state: List[int] = []
    non_finite_action: List[int] = []
    timestamps_ns: List[int] = []
    frame_indices: List[int] = []
    global_indices: List[int] = []
    task_indices: List[int] = []

    any_recorded_ts = any("timestamp" in r and r["timestamp"] is not None for r in rows)
    ts_source = "recorded_timestamp" if any_recorded_ts else "logical_frame_index"

    for i, r in enumerate(rows):
        fi = r.get("frame_index", i)
        if type(fi) is not int:
            structural_errors.append(f"row {i}: non-integer frame_index")
            fi = i
        elif fi != i:
            structural_errors.append(f"row {i}: frame_index={fi} != expected {i}")
        frame_indices.append(fi)

        ei = r.get("episode_index", episode_index)
        if type(ei) is not int or ei != episode_index:
            structural_errors.append(f"row {i}: episode_index={ei!r} != {episode_index}")

        gi = r.get("index", i)
        global_indices.append(gi if type(gi) is int else i)

        ti = r.get("task_index", 0)
        if type(ti) is not int or (meta.tasks_by_index and ti not in meta.tasks_by_index):
            structural_errors.append(f"row {i}: invalid task_index={ti!r}")
        task_indices.append(ti if type(ti) is int else 0)

        if ts_source == "recorded_timestamp":
            if "timestamp" not in r or r["timestamp"] is None:
                structural_errors.append(f"row {i}: missing timestamp in recorded_timestamp episode")
                timestamps_ns.append(round(i * 1_000_000_000.0 / meta.fps))
            else:
                ts_val = _parse_float_token(r["timestamp"])
                if not math.isfinite(ts_val):
                    structural_errors.append(f"row {i}: non-finite timestamp")
                    timestamps_ns.append(round(i * 1_000_000_000.0 / meta.fps))
                else:
                    timestamps_ns.append(round(ts_val * 1_000_000_000.0))
        else:
            timestamps_ns.append(round(i * 1_000_000_000.0 / meta.fps))

        if states is not None:
            raw_s = r.get("observation.state")
            if not isinstance(raw_s, list):
                dimension_errors.append(f"row {i}: observation.state is not a vector")
                states.append([math.nan] * (exp_state_dim or 1))
                non_finite_state.append(i)
            else:
                vec = [_parse_float_token(x) for x in raw_s]
                if exp_state_dim is None:
                    exp_state_dim = len(vec)
                if len(vec) != exp_state_dim:
                    dimension_errors.append(
                        f"row {i}: observation.state dim={len(vec)} != expected {exp_state_dim}"
                    )
                if any(not math.isfinite(x) for x in vec):
                    non_finite_state.append(i)
                states.append(vec)

        if actions is not None:
            raw_a = r.get("action")
            if not isinstance(raw_a, list):
                dimension_errors.append(f"row {i}: action is not a vector")
                actions.append([math.nan] * (exp_action_dim or 1))
                non_finite_action.append(i)
            else:
                vec = [_parse_float_token(x) for x in raw_a]
                if exp_action_dim is None:
                    exp_action_dim = len(vec)
                if len(vec) != exp_action_dim:
                    dimension_errors.append(
                        f"row {i}: action dim={len(vec)} != expected {exp_action_dim}"
                    )
                if any(not math.isfinite(x) for x in vec):
                    non_finite_action.append(i)
                actions.append(vec)

    return LeRobotEpisodeData(
        episode_index=episode_index,
        expected_length=ep_meta.length,
        actual_length=len(rows),
        timestamps_ns=timestamps_ns,
        timestamp_source=ts_source,
        frame_indices=frame_indices,
        global_indices=global_indices,
        task_indices=task_indices,
        states=states,
        actions=actions,
        state_dim=exp_state_dim,
        action_dim=exp_action_dim,
        video_paths=video_paths,
        expected_stats=meta.episode_stats.get(episode_index),
        structural_errors=tuple(structural_errors),
        dimension_errors=tuple(dimension_errors),
        non_finite_state_frames=tuple(non_finite_state),
        non_finite_action_frames=tuple(non_finite_action),
    )
