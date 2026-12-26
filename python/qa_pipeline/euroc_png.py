"""Zero-dependency pure-stdlib 8-bit grayscale PNG decoder for EuRoC MAV cameras.

Strictly supports:
- PNG 8-byte signature
- IHDR: 8-bit depth, color_type=0 (grayscale), compression=0, filter=0, interlace=0
- CRC32 verification on every chunk
- Multi-IDAT concatenation & bounded zlib decompression (anti-zip-bomb guard)
- All 5 PNG scanline filters: 0 (None), 1 (Sub), 2 (Up), 3 (Average), 4 (Paeth)
- IEND termination check
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_MAX_WIDTH = 4096
DEFAULT_MAX_HEIGHT = 4096
DEFAULT_MAX_PIXELS = 16_777_216  # 4096 x 4096


@dataclass(frozen=True)
class DecodedGray8Image:
    width: int
    height: int
    pixels: List[List[int]]


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_gray8_png_bytes(
    data: bytes,
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    max_height: int = DEFAULT_MAX_HEIGHT,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> DecodedGray8Image:
    """Decode raw bytes of an 8-bit non-interlaced grayscale PNG into a 2D int matrix."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("PNG data must be bytes-like")
    buf = bytes(data)
    if len(buf) < len(_PNG_SIGNATURE) or buf[:8] != _PNG_SIGNATURE:
        raise ValueError("invalid PNG signature")

    pos = 8
    n = len(buf)
    ihdr_seen = False
    iend_seen = False
    width = 0
    height = 0
    idat_parts: List[bytes] = []

    while pos < n:
        if pos + 12 > n:
            raise ValueError("truncated PNG chunk header")
        chunk_len = struct.unpack(">I", buf[pos : pos + 4])[0]
        chunk_type = buf[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + chunk_len
        crc_end = data_end + 4
        if crc_end > n:
            raise ValueError(f"truncated PNG chunk {chunk_type!r}")
        chunk_data = buf[data_start:data_end]
        expected_crc = struct.unpack(">I", buf[data_end:crc_end])[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {chunk_type!r}")
        pos = crc_end

        if chunk_type == b"IHDR":
            if ihdr_seen:
                raise ValueError("duplicate IHDR chunk")
            if chunk_len != 13:
                raise ValueError("invalid IHDR chunk length")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if width <= 0 or height <= 0:
                raise ValueError("PNG width and height must be positive")
            if width > max_width or height > max_height or (width * height) > max_pixels:
                raise ValueError(
                    f"PNG dimensions {width}x{height} exceed safety limits "
                    f"({max_width}x{max_height}, max_pixels={max_pixels})"
                )
            if bit_depth != 8:
                raise ValueError(f"unsupported PNG bit_depth={bit_depth}; only 8-bit is supported")
            if color_type != 0:
                raise ValueError(
                    f"unsupported PNG color_type={color_type}; only grayscale (0) is supported"
                )
            if comp != 0 or filt != 0:
                raise ValueError("unsupported PNG compression or filter method")
            if interlace != 0:
                raise ValueError("interlaced PNG is not supported")
            ihdr_seen = True
        elif chunk_type == b"IDAT":
            if not ihdr_seen:
                raise ValueError("IDAT chunk encountered before IHDR")
            if iend_seen:
                raise ValueError("IDAT chunk encountered after IEND")
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            if chunk_len != 0:
                raise ValueError("IEND chunk must be empty")
            iend_seen = True
            break
        else:
            if not ihdr_seen:
                raise ValueError(f"chunk {chunk_type!r} encountered before IHDR")

    if not ihdr_seen:
        raise ValueError("missing IHDR chunk")
    if not iend_seen:
        raise ValueError("missing IEND chunk")
    if not idat_parts:
        raise ValueError("missing IDAT chunk")

    expected_raw_len = height * (1 + width)
    compressed = b"".join(idat_parts)
    decomp = zlib.decompressobj()
    try:
        raw = decomp.decompress(compressed, expected_raw_len + 1)
        if not decomp.eof:
            if decomp.unconsumed_tail:
                raise ValueError("decompressed PNG data exceeds expected scanline size")
            tail = decomp.flush(expected_raw_len + 1 - len(raw))
            raw += tail
    except zlib.error as exc:
        raise ValueError(f"zlib decompression failed: {exc}") from None

    if len(raw) != expected_raw_len:
        raise ValueError(
            f"unexpected decompressed PNG length {len(raw)} (expected {expected_raw_len})"
        )

    pixels: List[List[int]] = []
    prev_row = [0] * width
    stride = 1 + width
    for r in range(height):
        offset = r * stride
        filter_type = raw[offset]
        row = [0] * width
        if filter_type == 0:  # None
            for c in range(width):
                row[c] = raw[offset + 1 + c]
        elif filter_type == 1:  # Sub
            for c in range(width):
                a = row[c - 1] if c > 0 else 0
                row[c] = (raw[offset + 1 + c] + a) & 0xFF
        elif filter_type == 2:  # Up
            for c in range(width):
                row[c] = (raw[offset + 1 + c] + prev_row[c]) & 0xFF
        elif filter_type == 3:  # Average
            for c in range(width):
                a = row[c - 1] if c > 0 else 0
                b = prev_row[c]
                row[c] = (raw[offset + 1 + c] + ((a + b) // 2)) & 0xFF
        elif filter_type == 4:  # Paeth
            for c in range(width):
                a = row[c - 1] if c > 0 else 0
                b = prev_row[c]
                c_ul = prev_row[c - 1] if c > 0 else 0
                row[c] = (raw[offset + 1 + c] + _paeth_predictor(a, b, c_ul)) & 0xFF
        else:
            raise ValueError(f"unsupported PNG scanline filter type {filter_type} at row {r}")
        pixels.append(row)
        prev_row = row

    return DecodedGray8Image(width=width, height=height, pixels=pixels)


def decode_gray8_png(
    path: Union[str, Path],
    *,
    max_width: int = DEFAULT_MAX_WIDTH,
    max_height: int = DEFAULT_MAX_HEIGHT,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> DecodedGray8Image:
    """Read and decode an 8-bit non-interlaced grayscale PNG file from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PNG file not found: {p}")
    return decode_gray8_png_bytes(
        p.read_bytes(),
        max_width=max_width,
        max_height=max_height,
        max_pixels=max_pixels,
    )
