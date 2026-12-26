"""Zero-dependency ISO-BMFF MP4 container inspector for LeRobot video alignment audits.

Audit scope is strictly ``container_only``: verifies MP4 box structure, video track
(``hdlr == vide``), ``mdhd`` timescale/duration, ``stts``/``stsz`` sample counts,
and ``stsc``/``stco``/``co64`` vs ``mdat`` offset integrity without pixel decoding.
Explicitly flags unsupported layouts (fragmented ``moof``/``mvex``, compact ``stz2``,
edit list ``elst``) as ``UNSUPPORTED`` rather than silently misreporting.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, List, Optional, Sequence, Tuple

MAX_BOX_DEPTH = 16
MAX_BOX_COUNT = 8192
MAX_TABLE_ENTRIES = 2_000_000


@dataclass(frozen=True)
class Mp4AuditResult:
    status: str  # "OK" | "MISMATCH" | "CORRUPT" | "MISSING" | "UNSUPPORTED"
    audit_scope: str  # always "container_only"
    detail: str
    video_frame_count: Optional[int] = None
    expected_frame_count: Optional[int] = None
    timescale: Optional[int] = None
    video_duration_s: Optional[float] = None
    mdhd_duration_s: Optional[float] = None
    expected_duration_full_s: Optional[float] = None  # L / fps
    expected_duration_span_s: Optional[float] = None  # max(L - 1, 0) / fps
    duration_error_full_s: Optional[float] = None     # |T_video - L / fps|
    tabular_span_s: Optional[float] = None
    has_ctts: bool = False
    has_mdat: bool = False
    has_identity_elst: bool = False
    video_track_count: int = 0


@dataclass(frozen=True)
class _Box:
    box_type: bytes
    start: int
    data_start: int
    end: int


class _Mp4FormatError(ValueError):
    """Raised when the MP4 container is truncated or structurally corrupt."""


class _Mp4UnsupportedError(ValueError):
    """Raised when the MP4 uses an unsupported ISO-BMFF feature (e.g. moof/stz2/elst)."""


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise _Mp4FormatError(f"truncated MP4 read: expected {n} bytes, got {len(data)}")
    return data


def _iter_boxes(
    fp: BinaryIO,
    start: int,
    end: int,
    counter: List[int],
    depth: int = 0,
) -> List[_Box]:
    if depth > MAX_BOX_DEPTH:
        raise _Mp4FormatError("MP4 box nesting exceeds safety depth limit")
    boxes: List[_Box] = []
    pos = start
    while pos < end:
        if end - pos < 8:
            raise _Mp4FormatError(f"truncated MP4 box header at offset {pos}")
        counter[0] += 1
        if counter[0] > MAX_BOX_COUNT:
            raise _Mp4FormatError("MP4 box count exceeds safety resource limit")
        fp.seek(pos)
        size32, btype = struct.unpack(">I4s", _read_exact(fp, 8))
        header_len = 8
        if size32 == 0:
            box_end = end
        elif size32 == 1:
            if end - pos < 16:
                raise _Mp4FormatError(f"truncated 64-bit MP4 box header at offset {pos}")
            (size64,) = struct.unpack(">Q", _read_exact(fp, 8))
            header_len = 16
            if size64 < 16:
                raise _Mp4FormatError(f"invalid 64-bit MP4 box size {size64} at offset {pos}")
            box_end = pos + size64
        else:
            if size32 < 8:
                raise _Mp4FormatError(f"invalid 32-bit MP4 box size {size32} at offset {pos}")
            box_end = pos + size32

        if btype == b"uuid":
            if box_end - (pos + header_len) < 16:
                raise _Mp4FormatError(f"truncated uuid box at offset {pos}")
            header_len += 16

        if box_end > end or box_end <= pos:
            raise _Mp4FormatError(f"MP4 box {btype!r} at {pos} extends past parent end {end}")

        boxes.append(_Box(box_type=btype, start=pos, data_start=pos + header_len, end=box_end))
        pos = box_end
    return boxes


def _parse_mdhd(fp: BinaryIO, box: _Box) -> Tuple[int, int]:
    payload_len = box.end - box.data_start
    if payload_len < 4:
        raise _Mp4FormatError("truncated mdhd box")
    fp.seek(box.data_start)
    version = _read_exact(fp, 1)[0]
    _read_exact(fp, 3)  # flags
    if version == 0:
        if payload_len < 24:
            raise _Mp4FormatError("truncated mdhd v0 box")
        _ctime, _mtime, timescale, duration = struct.unpack(">IIII", _read_exact(fp, 16))
    elif version == 1:
        if payload_len < 36:
            raise _Mp4FormatError("truncated mdhd v1 box")
        _ctime, _mtime, timescale, duration = struct.unpack(">QQIQ", _read_exact(fp, 28))
    else:
        raise _Mp4UnsupportedError(f"unsupported mdhd version {version}")
    if timescale == 0:
        raise _Mp4FormatError("mdhd timescale must be > 0")
    return timescale, duration


def _parse_mvhd_timescale(fp: BinaryIO, box: _Box) -> int:
    payload_len = box.end - box.data_start
    if payload_len < 4:
        raise _Mp4FormatError("truncated mvhd box")
    fp.seek(box.data_start)
    version = _read_exact(fp, 1)[0]
    _read_exact(fp, 3)
    if version == 0:
        if payload_len < 20:
            raise _Mp4FormatError("truncated mvhd v0 box")
        _ctime, _mtime, timescale, _duration = struct.unpack(">IIII", _read_exact(fp, 16))
    elif version == 1:
        if payload_len < 32:
            raise _Mp4FormatError("truncated mvhd v1 box")
        _ctime, _mtime, timescale, _duration = struct.unpack(">QQIQ", _read_exact(fp, 28))
    else:
        raise _Mp4UnsupportedError(f"unsupported mvhd version {version}")
    if timescale == 0:
        raise _Mp4FormatError("mvhd timescale must be > 0")
    return timescale


def _parse_elst_entries(fp: BinaryIO, box: _Box) -> List[Tuple[int, int, int, int]]:
    payload_len = box.end - box.data_start
    if payload_len < 8:
        raise _Mp4FormatError("truncated elst box")
    fp.seek(box.data_start)
    version = _read_exact(fp, 1)[0]
    _read_exact(fp, 3)
    (entry_count,) = struct.unpack(">I", _read_exact(fp, 4))
    if entry_count > MAX_TABLE_ENTRIES:
        raise _Mp4FormatError("elst entry_count exceeds resource limit")
    stride = 12 if version == 0 else (20 if version == 1 else 0)
    if stride == 0:
        raise _Mp4UnsupportedError(f"unsupported elst version {version}")
    if payload_len < 8 + entry_count * stride:
        raise _Mp4FormatError("truncated elst table entries")
    fmt = ">IiHH" if version == 0 else ">QqHH"
    entries: List[Tuple[int, int, int, int]] = []
    for _ in range(entry_count):
        seg_dur, media_time, rate_int, rate_frac = struct.unpack(fmt, _read_exact(fp, stride))
        entries.append((seg_dur, media_time, rate_int, rate_frac))
    return entries


def _parse_hdlr_type(fp: BinaryIO, box: _Box) -> bytes:
    payload_len = box.end - box.data_start
    if payload_len < 12:
        raise _Mp4FormatError("truncated hdlr box")
    fp.seek(box.data_start + 8)  # version(1) + flags(3) + pre_defined(4)
    return _read_exact(fp, 4)


def _parse_stts(fp: BinaryIO, box: _Box) -> Tuple[int, int]:
    payload_len = box.end - box.data_start
    if payload_len < 8:
        raise _Mp4FormatError("truncated stts box")
    fp.seek(box.data_start)
    _ver_flags, entry_count = struct.unpack(">II", _read_exact(fp, 8))
    if entry_count > MAX_TABLE_ENTRIES:
        raise _Mp4FormatError("stts entry_count exceeds resource limit")
    if payload_len < 8 + entry_count * 8:
        raise _Mp4FormatError("truncated stts table entries")
    total_samples = 0
    total_duration = 0
    for _ in range(entry_count):
        cnt, delta = struct.unpack(">II", _read_exact(fp, 8))
        total_samples += cnt
        total_duration += cnt * delta
    return total_samples, total_duration


def _parse_stsz(fp: BinaryIO, box: _Box) -> int:
    payload_len = box.end - box.data_start
    if payload_len < 12:
        raise _Mp4FormatError("truncated stsz box")
    fp.seek(box.data_start)
    _ver_flags, sample_size, sample_count = struct.unpack(">III", _read_exact(fp, 12))
    if sample_count > MAX_TABLE_ENTRIES:
        raise _Mp4FormatError("stsz sample_count exceeds resource limit")
    if sample_size == 0 and payload_len < 12 + sample_count * 4:
        raise _Mp4FormatError("truncated stsz sample size table")
    return sample_count


def _validate_stsc(fp: BinaryIO, box: _Box) -> int:
    payload_len = box.end - box.data_start
    if payload_len < 8:
        raise _Mp4FormatError("truncated stsc box")
    fp.seek(box.data_start)
    _ver_flags, entry_count = struct.unpack(">II", _read_exact(fp, 8))
    if entry_count > MAX_TABLE_ENTRIES:
        raise _Mp4FormatError("stsc entry_count exceeds resource limit")
    if payload_len < 8 + entry_count * 12:
        raise _Mp4FormatError("truncated stsc entries")
    prev_first_chunk = 0
    for _ in range(entry_count):
        first_chunk, samples_per_chunk, _desc_idx = struct.unpack(">III", _read_exact(fp, 12))
        if first_chunk < 1 or first_chunk <= prev_first_chunk or samples_per_chunk < 1:
            raise _Mp4FormatError("invalid stsc chunk mapping")
        prev_first_chunk = first_chunk
    return entry_count


def _validate_chunk_offsets(
    fp: BinaryIO,
    box: _Box,
    *,
    is_64bit: bool,
    file_size: int,
    mdat_ranges: Sequence[Tuple[int, int]],
) -> int:
    payload_len = box.end - box.data_start
    if payload_len < 8:
        raise _Mp4FormatError("truncated stco/co64 box")
    fp.seek(box.data_start)
    _ver_flags, entry_count = struct.unpack(">II", _read_exact(fp, 8))
    if entry_count > MAX_TABLE_ENTRIES:
        raise _Mp4FormatError("stco/co64 entry_count exceeds resource limit")
    stride = 8 if is_64bit else 4
    if payload_len < 8 + entry_count * stride:
        raise _Mp4FormatError("truncated stco/co64 offset table")
    fmt = ">Q" if is_64bit else ">I"
    for _ in range(entry_count):
        (offset,) = struct.unpack(fmt, _read_exact(fp, stride))
        if offset >= file_size:
            raise _Mp4FormatError(f"chunk offset {offset} exceeds file size {file_size}")
        if mdat_ranges and not any(s <= offset < e for s, e in mdat_ranges):
            raise _Mp4FormatError(f"chunk offset {offset} does not point inside mdat payload")
    return entry_count


def audit_mp4_container(
    mp4_path: Path,
    *,
    expected_frame_count: int,
    fps: float,
    duration_tol_s: Optional[float] = None,
    tabular_span_s: Optional[float] = None,
) -> Mp4AuditResult:
    """Audit a LeRobot MP4 file at container level (``container_only``).

    Checks non-fragmented ISO-BMFF structure, ``hdlr == vide`` track selection,
    ``stts`` vs ``stsz`` sample-count consistency, chunk offset bounds, frame count
    vs ``expected_frame_count`` (L), and ``|T_video - L / fps|``.
    """
    if type(expected_frame_count) is not int or expected_frame_count < 0:
        raise ValueError("expected_frame_count must be an int >= 0")
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be finite and > 0")

    exp_full_s = expected_frame_count / fps
    exp_span_s = max(expected_frame_count - 1, 0) / fps
    tol_s = duration_tol_s if duration_tol_s is not None else max(1.5 / fps, 0.05)

    p = Path(mp4_path)
    if not p.is_file():
        return Mp4AuditResult(
            status="MISSING",
            audit_scope="container_only",
            detail=f"MP4 file not found: {p}",
            expected_frame_count=expected_frame_count,
            expected_duration_full_s=exp_full_s,
            expected_duration_span_s=exp_span_s,
            tabular_span_s=tabular_span_s,
        )

    file_size = p.stat().st_size
    if file_size < 16:
        return Mp4AuditResult(
            status="CORRUPT",
            audit_scope="container_only",
            detail=f"MP4 file too small ({file_size} bytes)",
            expected_frame_count=expected_frame_count,
            expected_duration_full_s=exp_full_s,
            expected_duration_span_s=exp_span_s,
            tabular_span_s=tabular_span_s,
        )

    counter = [0]
    try:
        with p.open("rb") as fp:
            top_boxes = _iter_boxes(fp, 0, file_size, counter, depth=0)
            has_ftyp = any(b.box_type == b"ftyp" for b in top_boxes)
            if not has_ftyp:
                raise _Mp4FormatError("missing required top-level ftyp box")
            if any(b.box_type == b"moof" for b in top_boxes):
                raise _Mp4UnsupportedError("fragmented_mp4_moof")

            moov_boxes = [b for b in top_boxes if b.box_type == b"moov"]
            if len(moov_boxes) != 1:
                raise _Mp4FormatError(f"expected exactly 1 moov box, found {len(moov_boxes)}")
            moov = moov_boxes[0]

            mdat_ranges = [(b.data_start, b.end) for b in top_boxes if b.box_type == b"mdat"]
            has_mdat = bool(mdat_ranges)

            moov_children = _iter_boxes(fp, moov.data_start, moov.end, counter, depth=1)
            if any(b.box_type == b"mvex" for b in moov_children):
                raise _Mp4UnsupportedError("fragmented_mp4_mvex")

            mvhd_list = [b for b in moov_children if b.box_type == b"mvhd"]
            mvhd_timescale = _parse_mvhd_timescale(fp, mvhd_list[0]) if mvhd_list else None

            video_tracks: List[Tuple[int, int, int, int, bool, bool]] = []
            for trak in (b for b in moov_children if b.box_type == b"trak"):
                trak_children = _iter_boxes(fp, trak.data_start, trak.end, counter, depth=2)
                mdia_list = [b for b in trak_children if b.box_type == b"mdia"]
                if not mdia_list:
                    continue
                mdia = mdia_list[0]
                mdia_children = _iter_boxes(fp, mdia.data_start, mdia.end, counter, depth=3)
                hdlr_list = [b for b in mdia_children if b.box_type == b"hdlr"]
                if not hdlr_list or _parse_hdlr_type(fp, hdlr_list[0]) != b"vide":
                    continue

                elst_boxes: List[_Box] = []
                for edts in (b for b in trak_children if b.box_type == b"edts"):
                    edts_children = _iter_boxes(fp, edts.data_start, edts.end, counter, depth=3)
                    elst_boxes.extend(b for b in edts_children if b.box_type == b"elst")

                mdhd_list = [b for b in mdia_children if b.box_type == b"mdhd"]
                if not mdhd_list:
                    raise _Mp4FormatError("video track missing mdhd box")
                timescale, mdhd_duration = _parse_mdhd(fp, mdhd_list[0])

                minf_list = [b for b in mdia_children if b.box_type == b"minf"]
                if not minf_list:
                    raise _Mp4FormatError("video track missing minf box")
                minf_children = _iter_boxes(fp, minf_list[0].data_start, minf_list[0].end, counter, depth=4)
                stbl_list = [b for b in minf_children if b.box_type == b"stbl"]
                if not stbl_list:
                    raise _Mp4FormatError("video track missing stbl box")
                stbl_children = _iter_boxes(fp, stbl_list[0].data_start, stbl_list[0].end, counter, depth=5)

                if any(b.box_type == b"stz2" for b in stbl_children):
                    raise _Mp4UnsupportedError("compact_sample_size_stz2")
                has_ctts = any(b.box_type == b"ctts" for b in stbl_children)

                stts_list = [b for b in stbl_children if b.box_type == b"stts"]
                stsz_list = [b for b in stbl_children if b.box_type == b"stsz"]
                if not stts_list or not stsz_list:
                    raise _Mp4FormatError("video stbl missing required stts or stsz box")

                stts_count, stts_duration = _parse_stts(fp, stts_list[0])
                stsz_count = _parse_stsz(fp, stsz_list[0])
                if stts_count != stsz_count:
                    raise _Mp4FormatError(
                        f"stts sample count ({stts_count}) != stsz sample count ({stsz_count})"
                    )

                # Allow FFmpeg's standard single-entry identity edit list (no delay/trim/rate change);
                # reject any non-identity edit list as UNSUPPORTED.
                has_identity_elst = False
                if elst_boxes:
                    vid_dur_check = stts_duration / timescale
                    elst_tol = max(1e-3, 0.5 / fps)
                    for eb in elst_boxes:
                        entries = _parse_elst_entries(fp, eb)
                        if len(entries) != 1 or mvhd_timescale is None:
                            raise _Mp4UnsupportedError("non_identity_edit_list_elst")
                        seg_dur, media_time, rate_int, rate_frac = entries[0]
                        seg_dur_s = seg_dur / mvhd_timescale
                        if (
                            media_time != 0
                            or rate_int != 1
                            or rate_frac != 0
                            or abs(seg_dur_s - vid_dur_check) > elst_tol
                        ):
                            raise _Mp4UnsupportedError("non_identity_edit_list_elst")
                    has_identity_elst = True

                for stsc in (b for b in stbl_children if b.box_type == b"stsc"):
                    _validate_stsc(fp, stsc)
                for stco in (b for b in stbl_children if b.box_type == b"stco"):
                    _validate_chunk_offsets(
                        fp, stco, is_64bit=False, file_size=file_size, mdat_ranges=mdat_ranges
                    )
                for co64 in (b for b in stbl_children if b.box_type == b"co64"):
                    _validate_chunk_offsets(
                        fp, co64, is_64bit=True, file_size=file_size, mdat_ranges=mdat_ranges
                    )

                video_tracks.append(
                    (stsz_count, timescale, stts_duration, mdhd_duration, has_ctts, has_identity_elst)
                )

            if not video_tracks:
                raise _Mp4FormatError("no video track (hdlr=vide) found in moov")

            frame_count, timescale, stts_dur, mdhd_dur, has_ctts, has_identity_elst = video_tracks[0]
            vid_dur_s = stts_dur / timescale
            mdhd_dur_s = mdhd_dur / timescale
            dur_err_full = abs(vid_dur_s - exp_full_s)

            mismatches: List[str] = []
            if frame_count != expected_frame_count:
                mismatches.append(f"video_frames={frame_count} != tabular_rows={expected_frame_count}")
            if dur_err_full > tol_s:
                mismatches.append(
                    f"|T_video - L/fps|={dur_err_full:.4f}s > tol={tol_s:.4f}s"
                )

            if mismatches:
                return Mp4AuditResult(
                    status="MISMATCH",
                    audit_scope="container_only",
                    detail="; ".join(mismatches),
                    video_frame_count=frame_count,
                    expected_frame_count=expected_frame_count,
                    timescale=timescale,
                    video_duration_s=vid_dur_s,
                    mdhd_duration_s=mdhd_dur_s,
                    expected_duration_full_s=exp_full_s,
                    expected_duration_span_s=exp_span_s,
                    duration_error_full_s=dur_err_full,
                    tabular_span_s=tabular_span_s,
                    has_ctts=has_ctts,
                    has_mdat=has_mdat,
                    has_identity_elst=has_identity_elst,
                    video_track_count=len(video_tracks),
                )

            return Mp4AuditResult(
                status="OK",
                audit_scope="container_only",
                detail="container_only check passed (frame count & duration match)",
                video_frame_count=frame_count,
                expected_frame_count=expected_frame_count,
                timescale=timescale,
                video_duration_s=vid_dur_s,
                mdhd_duration_s=mdhd_dur_s,
                expected_duration_full_s=exp_full_s,
                expected_duration_span_s=exp_span_s,
                duration_error_full_s=dur_err_full,
                tabular_span_s=tabular_span_s,
                has_ctts=has_ctts,
                has_mdat=has_mdat,
                has_identity_elst=has_identity_elst,
                video_track_count=len(video_tracks),
            )
    except _Mp4UnsupportedError as exc:
        return Mp4AuditResult(
            status="UNSUPPORTED",
            audit_scope="container_only",
            detail=str(exc),
            expected_frame_count=expected_frame_count,
            expected_duration_full_s=exp_full_s,
            expected_duration_span_s=exp_span_s,
            tabular_span_s=tabular_span_s,
        )
    except _Mp4FormatError as exc:
        return Mp4AuditResult(
            status="CORRUPT",
            audit_scope="container_only",
            detail=str(exc),
            expected_frame_count=expected_frame_count,
            expected_duration_full_s=exp_full_s,
            expected_duration_span_s=exp_span_s,
            tabular_span_s=tabular_span_s,
        )


def _pack_box(box_type: bytes, payload: bytes, *, use_64bit_size: bool = False) -> bytes:
    if use_64bit_size:
        return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload
    return struct.pack(">I4s", 8 + len(payload), box_type) + payload


def build_synthetic_mp4_container_bytes(
    *,
    frame_count: int,
    fps: int = 30,
    timescale: int = 30000,
    stsz_count_override: Optional[int] = None,
    include_audio_track: bool = False,
    include_moof: bool = False,
    include_elst: bool = False,
    include_identity_elst: bool = False,
    use_stz2: bool = False,
    use_64bit_boxes: bool = False,
    include_ctts: bool = False,
) -> bytes:
    """Build a valid ISO-BMFF MP4 container (container_only synthetic test fixture)."""
    delta = timescale // fps
    total_dur = frame_count * delta
    stsz_cnt = frame_count if stsz_count_override is None else stsz_count_override

    ftyp = _pack_box(b"ftyp", b"isom" + struct.pack(">I", 512) + b"isomiso2mp41")
    mdat_payload = b"\x00" * max(16, stsz_cnt * 4)
    mdat_box = _pack_box(b"mdat", mdat_payload, use_64bit_size=use_64bit_boxes)
    mdat_data_offset = len(ftyp) + (16 if use_64bit_boxes else 8)

    def make_track(handler: bytes, is_video: bool) -> bytes:
        mdhd_payload = struct.pack(">IIIIIIH2s", 0, 0, 0, timescale, total_dur, 0x55C40000, 0, b"\x00\x00")
        # Full mdhd v0 is 24 bytes payload: ver/flags(4)+ctime(4)+mtime(4)+timescale(4)+dur(4)+lang/pre(4)
        mdhd_payload = struct.pack(">IIIIIHH", 0, 0, 0, timescale, total_dur, 0x55C4, 0)
        mdhd = _pack_box(b"mdhd", mdhd_payload)
        hdlr_payload = struct.pack(">II4sIII", 0, 0, handler, 0, 0, 0) + b"Handler\x00"
        hdlr = _pack_box(b"hdlr", hdlr_payload)

        stts = _pack_box(b"stts", struct.pack(">IIII", 0, 1, frame_count, delta))
        if is_video and use_stz2:
            stsz_or_z2 = _pack_box(b"stz2", struct.pack(">III", 0, 8, stsz_cnt) + b"\x04" * stsz_cnt)
        else:
            stsz_or_z2 = _pack_box(b"stsz", struct.pack(">III", 0, 4, stsz_cnt))
        stsc = _pack_box(b"stsc", struct.pack(">IIIII", 0, 1, 1, max(1, stsz_cnt), 1))
        if use_64bit_boxes:
            chunk_box = _pack_box(b"co64", struct.pack(">IIQ", 0, 1, mdat_data_offset))
        else:
            chunk_box = _pack_box(b"stco", struct.pack(">III", 0, 1, mdat_data_offset))

        stbl_children = stts + stsz_or_z2 + stsc + chunk_box
        if is_video and include_ctts:
            stbl_children += _pack_box(b"ctts", struct.pack(">IIII", 0, 1, frame_count, 0))
        stbl = _pack_box(b"stbl", stbl_children)
        minf = _pack_box(b"minf", stbl)
        mdia = _pack_box(b"mdia", mdhd + hdlr + minf)

        trak_children = mdia
        if is_video and include_elst:
            # Non-identity edit list (non-zero media_time trim/offset)
            elst = _pack_box(b"elst", struct.pack(">IIIiHH", 0, 1, total_dur, 100, 1, 0))
            trak_children = _pack_box(b"edts", elst) + trak_children
        elif is_video and include_identity_elst:
            # Standard FFmpeg single-entry identity edit list (media_time=0, rate=1.0)
            elst = _pack_box(b"elst", struct.pack(">IIIiHH", 0, 1, total_dur, 0, 1, 0))
            trak_children = _pack_box(b"edts", elst) + trak_children
        return _pack_box(b"trak", trak_children, use_64bit_size=use_64bit_boxes)

    mvhd = _pack_box(b"mvhd", struct.pack(">IIIII", 0, 0, 0, timescale, total_dur) + b"\x00" * 80)
    tracks = b""
    if include_audio_track:
        tracks += make_track(b"soun", is_video=False)
    tracks += make_track(b"vide", is_video=True)
    moov = _pack_box(b"moov", mvhd + tracks, use_64bit_size=use_64bit_boxes)

    out = ftyp + mdat_box + moov
    if include_moof:
        out += _pack_box(b"moof", _pack_box(b"mfhd", struct.pack(">II", 0, 1)))
    return out
