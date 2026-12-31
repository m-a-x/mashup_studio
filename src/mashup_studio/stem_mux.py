"""Native Instruments 5-stream ``.stem.mp4`` / ``.stem.m4a`` container muxer.

Implements :class:`mashup_studio.contracts.StemContainerMuxer` under Licensing Track B
(Permissive / LGPL) with ZERO copyleft tagging dependencies (no ``mutagen``):

- Muxes 5 stereo audio streams (Master, Drums, Bass, Melody/Other, Vocals) in ALAC or
  AAC via LGPL ``ffmpeg`` (resolved via ``shutil.which("ffmpeg")``), setting stream 0
  to ``default`` disposition for backward-compatible playback and streams 1-4 to ``0``.
- Embeds the Native Instruments Stems JSON metadata atom at
  ``moov -> udta -> meta -> stem`` using a pure-Python ISO BMFF / MP4 box writer that
  properly preserves the ``meta`` FullBox version/flags header and patches ``stco`` /
  ``co64`` chunk offsets whenever ``moov`` precedes ``mdat`` (e.g. ``+faststart``).
- Writes outputs atomically via temporary staging files and ``os.replace``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Final

import numpy as np
import soundfile

from mashup_studio.app import find_bundled_executable
from mashup_studio.contracts import (
    DEFAULT_NI_STEM_SPECS,
    AudioProcessingError,
    ContractValidationError,
    StemMuxCodec,
    StemMuxRequest,
    StemTrackSpec,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


_NI_STEM_FORMAT_VERSION: Final[int] = 1
_CHUNK_CONTAINER_TYPES: Final[frozenset[bytes]] = frozenset({b"trak", b"mdia", b"minf", b"stbl"})
_UINT32_MAX: Final[int] = 0xFFFFFFFF
_MAX_OFFSET_FIXPOINT_ITERS: Final[int] = 4
_STREAM_COPY_CHUNK_BYTES: Final[int] = 1_048_576
_FFMPEG_MUX_TIMEOUT_SECONDS: Final[float] = 600.0
_ITUNES_MEAN: Final[str] = "com.apple.iTunes"

_DEFAULT_NI_MASTERING_DSP: Final[dict[str, dict[str, object]]] = {
    "compressor": {
        "enabled": False,
        "ratio": 1,
        "output_gain": 0,
        "release": 0.3,
        "attack": 0.003,
        "input_gain": 0,
        "threshold": 0,
        "hp_cutoff": 300,
        "dry_wet": 50,
    },
    "limiter": {
        "enabled": False,
        "release": 0.05,
        "threshold": 0,
        "ceiling": -1.0,
    },
}


# ---------------------------------------------------------------------------
# Pure-Python ISO BMFF / MP4 Box Parser & Rewriter (Track B, Zero mutagen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Mp4Box:
    """Parsed ISO BMFF box slice within a parent buffer."""

    box_type: bytes
    start: int
    end: int
    header_size: int
    raw: bytes

    @property
    def payload(self) -> bytes:
        return self.raw[self.header_size :]


def _parse_boxes(data: bytes) -> list[_Mp4Box]:
    """Parse sequential ISO BMFF boxes from ``data``."""
    boxes: list[_Mp4Box] = []
    pos = 0
    total = len(data)
    while pos < total:
        if pos + 8 > total:
            raise AudioProcessingError(
                f"Truncated ISO BMFF box header at offset {pos} (total {total} bytes)."
            )
        size32, box_type = struct.unpack_from(">I4s", data, pos)
        if size32 == 1:
            if pos + 16 > total:
                raise AudioProcessingError(
                    f"Truncated extended ISO BMFF box header at offset {pos}."
                )
            (size64,) = struct.unpack_from(">Q", data, pos + 8)
            header_size = 16
            box_size = int(size64)
        elif size32 == 0:
            header_size = 8
            box_size = total - pos
        else:
            header_size = 8
            box_size = int(size32)

        if box_size < header_size or pos + box_size > total:
            raise AudioProcessingError(
                f"Invalid ISO BMFF box {box_type!r} size {box_size} at offset {pos} "
                f"(container size {total})."
            )

        end = pos + box_size
        boxes.append(
            _Mp4Box(
                box_type=box_type,
                start=pos,
                end=end,
                header_size=header_size,
                raw=data[pos:end],
            )
        )
        pos = end
    return boxes


def _pack_box(box_type: bytes, payload: bytes) -> bytes:
    """Serialize an ISO BMFF box with 32-bit or 64-bit extended size header."""
    if len(box_type) != 4:
        raise AudioProcessingError(f"ISO BMFF box type must be 4 bytes, got {box_type!r}.")
    total32 = 8 + len(payload)
    if total32 <= _UINT32_MAX:
        return struct.pack(">I4s", total32, box_type) + payload
    total64 = 16 + len(payload)
    return struct.pack(">I4sQ", 1, box_type, total64) + payload


def _build_mdir_hdlr_box() -> bytes:
    """Build a valid ISO BMFF ``hdlr`` FullBox with Apple ``mdir`` metadata handler."""
    # FullBox header (4B zero) + pre_defined (4B zero) + handler_type (4B 'mdir')
    # + manufacturer (4B 'appl') + reserved (8B zero) + NUL terminator
    payload = struct.pack(">II4s4s8s", 0, 0, b"mdir", b"appl", b"\x00" * 8) + b"\x00"
    return _pack_box(b"hdlr", payload)


def _pack_ilst_data_box(data_type: int, value_bytes: bytes) -> bytes:
    return _pack_box(b"data", struct.pack(">II", data_type, 0) + value_bytes)


def _pack_itunes_freeform_atom(name: str, value: str, *, mean: str = _ITUNES_MEAN) -> bytes:
    mean_box = _pack_box(b"mean", b"\x00\x00\x00\x00" + mean.encode("utf-8"))
    name_box = _pack_box(b"name", b"\x00\x00\x00\x00" + name.encode("utf-8"))
    data_box = _pack_ilst_data_box(1, value.encode("utf-8"))
    return _pack_box(b"----", mean_box + name_box + data_box)


def _validate_stem_bpm(bpm: float) -> float:
    """Validate optional BPM for Apple ``tmpo`` integer and freeform ``bpm`` atoms."""
    if (
        isinstance(bpm, bool)
        or not isinstance(bpm, (int, float))
        or not math.isfinite(bpm)
        or not (0.0 < float(bpm) <= 65_535.0)
    ):
        raise ContractValidationError(f"bpm must be a finite float in (0, 65535], got {bpm!r}.")
    return float(bpm)


def _build_apple_ilst_items(
    *,
    title: str | None = None,
    artist: str | None = None,
    bpm: float | None = None,
    key_text: str | None = None,
) -> tuple[list[bytes], set[bytes], set[str]]:
    """Build standard Apple ``mdir`` ``ilst`` atoms (©nam, ©ART, tmpo, ----:iTunes)."""
    items: list[bytes] = []
    replaced_types: set[bytes] = set()
    replaced_freeform: set[str] = set()

    if title:
        items.append(_pack_box(b"\xa9nam", _pack_ilst_data_box(1, title.encode("utf-8"))))
        replaced_types.add(b"\xa9nam")
    if artist:
        items.append(_pack_box(b"\xa9ART", _pack_ilst_data_box(1, artist.encode("utf-8"))))
        replaced_types.add(b"\xa9ART")
    if bpm is not None:
        valid_bpm = _validate_stem_bpm(bpm)
        tmpo_int = max(0, min(65_535, round(valid_bpm)))
        # QuickTime type 21 is big-endian signed int (1/2/3/4/8B); pack >h up to 32767
        # and >i for 32768..65535 so signed decoding never wraps negative.
        tmpo_bytes = (
            struct.pack(">h", tmpo_int) if tmpo_int <= 32_767 else struct.pack(">i", tmpo_int)
        )
        items.append(_pack_box(b"tmpo", _pack_ilst_data_box(21, tmpo_bytes)))
        replaced_types.add(b"tmpo")
        bpm_str = _format_bpm_tag(valid_bpm)
        items.append(_pack_itunes_freeform_atom("bpm", bpm_str))
        replaced_freeform.add("bpm")
    if key_text:
        items.append(_pack_itunes_freeform_atom("initialkey", key_text))
        items.append(_pack_itunes_freeform_atom("initial_key", key_text))
        replaced_freeform.update({"initialkey", "initial_key"})

    return items, replaced_types, replaced_freeform


def _extract_freeform_name(item_box: _Mp4Box) -> str | None:
    if item_box.box_type != b"----":
        return None
    try:
        sub_boxes = _parse_boxes(item_box.payload)
    except AudioProcessingError:
        return None
    name_box = next((b for b in sub_boxes if b.box_type == b"name"), None)
    if name_box is None or len(name_box.payload) <= 4:
        return None
    return name_box.payload[4:].decode("utf-8", errors="replace").strip().lower() or None


def _merge_apple_ilst_box(
    existing_ilst: _Mp4Box | None,
    *,
    new_items: Sequence[bytes],
    replaced_types: set[bytes],
    replaced_freeform: set[str],
) -> bytes:
    kept: list[bytes] = []
    if existing_ilst is not None:
        for item in _parse_boxes(existing_ilst.payload):
            if item.box_type in (b"free", b"skip"):
                continue
            if item.box_type in replaced_types:
                continue
            if item.box_type == b"----":
                ff_name = _extract_freeform_name(item)
                if ff_name is not None and ff_name in replaced_freeform:
                    continue
            kept.append(item.raw)
    kept.extend(new_items)
    return _pack_box(b"ilst", b"".join(kept))


def _is_mdir_hdlr(hdlr_box: _Mp4Box) -> bool:
    return len(hdlr_box.payload) >= 12 and hdlr_box.payload[8:12] == b"mdir"


@dataclass(frozen=True, slots=True)
class _TopLevelBoxRef:
    box_type: bytes
    start: int
    end: int
    header_size: int


def _scan_top_level_boxes(fh: BinaryIO, file_size: int) -> list[_TopLevelBoxRef]:
    """Stream-scan top-level MP4 box headers without loading large ``mdat`` payloads."""
    if file_size < 8:
        raise AudioProcessingError(
            f"File is too small to be a valid MP4 container ({file_size} bytes)."
        )
    refs: list[_TopLevelBoxRef] = []
    pos = 0
    while pos < file_size:
        if pos + 8 > file_size:
            raise AudioProcessingError(
                f"Truncated ISO BMFF box header at offset {pos} (total {file_size} bytes)."
            )
        fh.seek(pos)
        header8 = fh.read(8)
        if len(header8) != 8:
            raise AudioProcessingError(f"Truncated ISO BMFF box header at offset {pos}.")
        size32, box_type = struct.unpack(">I4s", header8)
        if size32 == 1:
            if pos + 16 > file_size:
                raise AudioProcessingError(
                    f"Truncated extended ISO BMFF box header at offset {pos}."
                )
            ext8 = fh.read(8)
            if len(ext8) != 8:
                raise AudioProcessingError(
                    f"Truncated extended ISO BMFF box header at offset {pos}."
                )
            (size64,) = struct.unpack(">Q", ext8)
            header_size = 16
            box_size = int(size64)
        elif size32 == 0:
            header_size = 8
            box_size = file_size - pos
        else:
            header_size = 8
            box_size = int(size32)

        if box_size < header_size or pos + box_size > file_size:
            raise AudioProcessingError(
                f"Invalid ISO BMFF box {box_type!r} size {box_size} at offset {pos} "
                f"(container size {file_size})."
            )
        end = pos + box_size
        refs.append(_TopLevelBoxRef(box_type=box_type, start=pos, end=end, header_size=header_size))
        pos = end
    return refs


def _read_moov_box_from_file(target: Path) -> tuple[_Mp4Box, int]:
    """Read ONLY the top-level ``moov`` box from ``target`` without loading ``mdat``."""
    if not target.is_file():
        raise AudioProcessingError(f"MP4 file does not exist: {target}")
    file_size = target.stat().st_size
    with target.open("rb") as fh:
        refs = _scan_top_level_boxes(fh, file_size)
        moov_ref = next((ref for ref in refs if ref.box_type == b"moov"), None)
        if moov_ref is None:
            raise AudioProcessingError(f"MP4 container is missing a top-level 'moov' box: {target}")
        fh.seek(moov_ref.start)
        moov_raw = fh.read(moov_ref.end - moov_ref.start)
        if len(moov_raw) != (moov_ref.end - moov_ref.start):
            raise AudioProcessingError(f"Failed to read full 'moov' box from {target}.")
    return (
        _Mp4Box(
            box_type=b"moov",
            start=moov_ref.start,
            end=moov_ref.end,
            header_size=moov_ref.header_size,
            raw=moov_raw,
        ),
        file_size,
    )


def _stream_copy_range(
    src_fh: BinaryIO,
    dst_fh: BinaryIO,
    start: int,
    length: int,
) -> None:
    if length <= 0:
        return
    src_fh.seek(start)
    remaining = length
    while remaining > 0:
        block = src_fh.read(min(_STREAM_COPY_CHUNK_BYTES, remaining))
        if not block:
            raise AudioProcessingError("Unexpected EOF while streaming MP4 container data.")
        dst_fh.write(block)
        remaining -= len(block)


def _try_parse_boxes_exact(data: bytes) -> list[_Mp4Box] | None:
    """Attempt to parse ``data`` as valid ISO BMFF child boxes; return None on mismatch."""
    try:
        boxes = _parse_boxes(data)
    except AudioProcessingError:
        return None
    for box in boxes:
        if not all(32 <= byte <= 126 for byte in box.box_type):
            return None
    return boxes


def _split_meta_payload(meta_payload: bytes) -> tuple[bytes, list[_Mp4Box]]:
    """Split a ``meta`` box payload into ``(version_flags_4b, child_boxes)``.

    Handles standard ISO BMFF ``meta`` FullBoxes (4-byte version/flags prefix) as well
    as legacy QuickTime ``meta`` boxes that omit the 4-byte prefix.
    """
    if len(meta_payload) >= 4:
        parsed_fullbox = _try_parse_boxes_exact(meta_payload[4:])
        if parsed_fullbox is not None and (len(parsed_fullbox) > 0 or len(meta_payload) == 4):
            return meta_payload[:4], parsed_fullbox
    parsed_plain = _try_parse_boxes_exact(meta_payload)
    if parsed_plain is not None:
        return b"\x00\x00\x00\x00", parsed_plain
    raise AudioProcessingError("Corrupted MP4 'meta' box structure.")


def _patch_chunk_offsets_in_box(
    box: _Mp4Box,
    *,
    old_moov_end: int,
    delta: int,
) -> bytes:
    """Recursively adjust ``stco`` / ``co64`` chunk offsets for chunks after ``old_moov_end``."""
    if box.box_type in _CHUNK_CONTAINER_TYPES:
        children = _parse_boxes(box.payload)
        rebuilt = b"".join(
            _patch_chunk_offsets_in_box(child, old_moov_end=old_moov_end, delta=delta)
            for child in children
        )
        return _pack_box(box.box_type, rebuilt)

    if box.box_type == b"stco":
        payload = box.payload
        if len(payload) < 8:
            raise AudioProcessingError("Truncated 'stco' box.")
        version_flags = payload[:4]
        (entry_count,) = struct.unpack_from(">I", payload, 4)
        expected_len = 8 + 4 * entry_count
        if len(payload) < expected_len:
            raise AudioProcessingError(
                f"Truncated 'stco' entries: expected {expected_len} bytes, got {len(payload)}."
            )
        offsets = list(struct.unpack_from(f">{entry_count}I", payload, 8))
        new_offsets: list[int] = []
        needs_co64 = False
        for offset in offsets:
            updated = offset + delta if offset >= old_moov_end else offset
            if updated < 0:
                raise AudioProcessingError(
                    f"Chunk offset underflow while patching 'stco': {offset} + {delta} < 0."
                )
            if updated > _UINT32_MAX:
                needs_co64 = True
            new_offsets.append(updated)
        trailing = payload[expected_len:]
        if needs_co64:
            packed = (
                version_flags
                + struct.pack(">I", entry_count)
                + struct.pack(f">{entry_count}Q", *new_offsets)
                + trailing
            )
            return _pack_box(b"co64", packed)
        packed = (
            version_flags
            + struct.pack(">I", entry_count)
            + struct.pack(f">{entry_count}I", *new_offsets)
            + trailing
        )
        return _pack_box(b"stco", packed)

    if box.box_type == b"co64":
        payload = box.payload
        if len(payload) < 8:
            raise AudioProcessingError("Truncated 'co64' box.")
        version_flags = payload[:4]
        (entry_count,) = struct.unpack_from(">I", payload, 4)
        expected_len = 8 + 8 * entry_count
        if len(payload) < expected_len:
            raise AudioProcessingError(
                f"Truncated 'co64' entries: expected {expected_len} bytes, got {len(payload)}."
            )
        offsets = list(struct.unpack_from(f">{entry_count}Q", payload, 8))
        new_offsets = []
        for offset in offsets:
            updated = offset + delta if offset >= old_moov_end else offset
            if updated < 0:
                raise AudioProcessingError(
                    f"Chunk offset underflow while patching 'co64': {offset} + {delta} < 0."
                )
            new_offsets.append(updated)
        trailing = payload[expected_len:]
        packed = (
            version_flags
            + struct.pack(">I", entry_count)
            + struct.pack(f">{entry_count}Q", *new_offsets)
            + trailing
        )
        return _pack_box(b"co64", packed)

    return box.raw


def _build_updated_moov(
    moov_box: _Mp4Box,
    stem_json_bytes: bytes,
    *,
    old_moov_end: int,
    title: str | None = None,
    artist: str | None = None,
    bpm: float | None = None,
    key_text: str | None = None,
) -> bytes:
    """Inject/replace ``udta -> meta -> stem`` and Apple ``mdir`` ``ilst`` tags in ``moov``."""
    moov_children = _parse_boxes(moov_box.payload)
    stem_box_bytes = _pack_box(b"stem", stem_json_bytes)
    new_ilst_items, replaced_types, replaced_freeform = _build_apple_ilst_items(
        title=title,
        artist=artist,
        bpm=bpm,
        key_text=key_text,
    )
    has_apple_tags = bool(new_ilst_items)

    new_moov_children: list[bytes] = []
    udta_found = False

    for child in moov_children:
        if child.box_type != b"udta":
            new_moov_children.append(child.raw)
            continue

        udta_found = True
        udta_children = _parse_boxes(child.payload)
        new_udta_children: list[bytes] = []
        meta_found = False

        for uchild in udta_children:
            if uchild.box_type != b"meta":
                new_udta_children.append(uchild.raw)
                continue

            meta_found = True
            version_flags, meta_children = _split_meta_payload(uchild.payload)
            existing_hdlr = next((mc for mc in meta_children if mc.box_type == b"hdlr"), None)
            existing_ilst = next((mc for mc in meta_children if mc.box_type == b"ilst"), None)

            meta_parts: list[bytes] = []
            if existing_hdlr is not None and _is_mdir_hdlr(existing_hdlr):
                meta_parts.append(existing_hdlr.raw)
                keep_existing_ilst = True
            elif has_apple_tags or existing_hdlr is None:
                # Standard NI Traktor / Mixxx / Apple mdir handler inside moov/udta/meta
                meta_parts.append(_build_mdir_hdlr_box())
                keep_existing_ilst = existing_hdlr is None
            else:
                meta_parts.append(existing_hdlr.raw)
                keep_existing_ilst = True

            for mc in meta_children:
                if mc.box_type in (b"hdlr", b"stem", b"ilst"):
                    continue
                if has_apple_tags and mc.box_type == b"keys":
                    continue
                meta_parts.append(mc.raw)

            if has_apple_tags:
                meta_parts.append(
                    _merge_apple_ilst_box(
                        existing_ilst if keep_existing_ilst else None,
                        new_items=new_ilst_items,
                        replaced_types=replaced_types,
                        replaced_freeform=replaced_freeform,
                    )
                )
            elif existing_ilst is not None:
                meta_parts.append(existing_ilst.raw)

            meta_parts.append(stem_box_bytes)
            new_udta_children.append(_pack_box(b"meta", version_flags + b"".join(meta_parts)))

        if not meta_found:
            meta_parts = [_build_mdir_hdlr_box()]
            if has_apple_tags:
                meta_parts.append(_pack_box(b"ilst", b"".join(new_ilst_items)))
            meta_parts.append(stem_box_bytes)
            new_udta_children.append(_pack_box(b"meta", b"\x00\x00\x00\x00" + b"".join(meta_parts)))

        new_moov_children.append(_pack_box(b"udta", b"".join(new_udta_children)))

    if not udta_found:
        meta_parts = [_build_mdir_hdlr_box()]
        if has_apple_tags:
            meta_parts.append(_pack_box(b"ilst", b"".join(new_ilst_items)))
        meta_parts.append(stem_box_bytes)
        meta_box = _pack_box(b"meta", b"\x00\x00\x00\x00" + b"".join(meta_parts))
        udta_box = _pack_box(b"udta", meta_box)
        new_moov_children.append(udta_box)

    old_moov_size = moov_box.end - moov_box.start
    unpatched_moov = _pack_box(b"moov", b"".join(new_moov_children))
    delta = len(unpatched_moov) - old_moov_size
    if delta == 0:
        return unpatched_moov

    # Patch stco/co64 offsets to a fixed point (handles rare stco -> co64 promotion)
    base_children = _parse_boxes(_parse_boxes(unpatched_moov)[0].payload)
    patched_moov = unpatched_moov
    for _ in range(_MAX_OFFSET_FIXPOINT_ITERS):
        current_delta = len(patched_moov) - old_moov_size
        patched_children = [
            _patch_chunk_offsets_in_box(child, old_moov_end=old_moov_end, delta=current_delta)
            for child in base_children
        ]
        candidate = _pack_box(b"moov", b"".join(patched_children))
        if len(candidate) == len(patched_moov):
            return candidate
        patched_moov = candidate

    raise AudioProcessingError("Failed to converge ISO BMFF chunk offset table size.")


# ---------------------------------------------------------------------------
# Public Native Instruments Stem Metadata Helpers
# ---------------------------------------------------------------------------


def build_ni_stem_metadata_json(
    stem_specs: Sequence[StemTrackSpec] = DEFAULT_NI_STEM_SPECS,
    *,
    mastering_dsp: Mapping[str, object] | None = None,
) -> str:
    """Build the Native Instruments Stems v1 JSON metadata payload.

    Produces the exact ``version``, ``stems`` (4 ``{color, name}`` entries), and
    ``mastering_dsp`` (``compressor``, ``limiter``) structure consumed by
    Mixxx 2.6 and Traktor Pro 4.
    """
    specs = tuple(stem_specs)
    if len(specs) != 4:
        raise AudioProcessingError(
            f"Native Instruments stems require exactly 4 stem specs, got {len(specs)}."
        )
    for idx, spec in enumerate(specs):
        if not isinstance(spec, StemTrackSpec):
            raise AudioProcessingError(
                f"stem_specs[{idx}] must be a StemTrackSpec, got {type(spec).__name__}."
            )

    dsp_block: Mapping[str, object] = (
        _DEFAULT_NI_MASTERING_DSP if mastering_dsp is None else mastering_dsp
    )
    if (
        not isinstance(dsp_block, Mapping)
        or "compressor" not in dsp_block
        or "limiter" not in dsp_block
    ):
        raise AudioProcessingError(
            "mastering_dsp must be a mapping containing 'compressor' and 'limiter' entries."
        )

    payload: dict[str, object] = {
        "mastering_dsp": dict(dsp_block),
        "version": _NI_STEM_FORMAT_VERSION,
        "stems": [{"color": spec.color_hex, "name": spec.name} for spec in specs],
    }
    try:
        return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as err:
        raise AudioProcessingError(f"Failed to serialize NI stem metadata JSON: {err}") from err


def _normalize_stem_json_bytes(
    stem_metadata_json: str | bytes | Mapping[str, object],
) -> bytes:
    if isinstance(stem_metadata_json, bytes):
        raw_text = stem_metadata_json.decode("utf-8")
    elif isinstance(stem_metadata_json, str):
        raw_text = stem_metadata_json
    elif isinstance(stem_metadata_json, Mapping):
        try:
            raw_text = json.dumps(
                dict(stem_metadata_json),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as err:
            raise AudioProcessingError(f"Invalid stem metadata mapping: {err}") from err
    else:
        raise AudioProcessingError(
            "stem_metadata_json must be str, bytes, or Mapping, "
            f"got {type(stem_metadata_json).__name__}."
        )

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as err:
        raise AudioProcessingError(f"stem_metadata_json is not valid JSON: {err}") from err
    if not isinstance(parsed, dict):
        raise AudioProcessingError("stem_metadata_json must decode to a JSON object.")
    return raw_text.encode("utf-8")


def inject_ni_stem_atom(
    mp4_path: Path,
    stem_metadata_json: str | bytes | Mapping[str, object],
    *,
    title: str | None = None,
    artist: str | None = None,
    bpm: float | None = None,
    key_text: str | None = None,
) -> None:
    """Inject or update the Native Instruments ``stem`` atom inside an MP4/M4A file.

    Writes ``moov -> udta -> meta -> stem`` (and optional standard Apple ``mdir`` ``ilst``
    tags ``©nam``, ``©ART``, ``tmpo``, ``----:com.apple.iTunes:initialkey``) in pure Python
    with zero ``mutagen``, streams media bodies (``mdat``) in bounded chunks without copying
    entire multi-hundred-MB containers into RAM, adjusts ``stco``/``co64`` chunk offsets
    whenever ``moov`` precedes ``mdat``, and replaces ``mp4_path`` atomically.
    """
    validated_bpm = _validate_stem_bpm(bpm) if bpm is not None else None
    target = Path(mp4_path)
    json_bytes = _normalize_stem_json_bytes(stem_metadata_json)
    moov_box, file_size = _read_moov_box_from_file(target)

    patched_moov = _build_updated_moov(
        moov_box,
        json_bytes,
        old_moov_end=moov_box.end,
        title=title,
        artist=artist,
        bpm=validated_bpm,
        key_text=key_text,
    )

    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as dst_fh:
            tmp_fd = -1
            with target.open("rb") as src_fh:
                _stream_copy_range(src_fh, dst_fh, 0, moov_box.start)
                dst_fh.write(patched_moov)
                _stream_copy_range(src_fh, dst_fh, moov_box.end, file_size - moov_box.end)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(tmp_fd)
        tmp_path.unlink(missing_ok=True)
        raise


_APPLE_ILST_TAG_NAMES: Final[dict[bytes, str]] = {
    b"\xa9nam": "title",
    b"\xa9ART": "artist",
    b"\xa9alb": "album",
    b"\xa9cmt": "comment",
    b"\xa9too": "encoder",
    b"\xa9day": "date",
    b"\xa9gen": "genre",
    b"tmpo": "bpm",
}


def _format_bpm_tag(bpm: float) -> str:
    """Format BPM cleanly for container metadata tags (e.g. 128.0 -> '128', 126.5 -> '126.5')."""
    text = f"{float(bpm):.3f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _parse_mdta_keys_box(keys_payload: bytes) -> dict[int, str]:
    """Parse an MP4 ``keys`` FullBox into a 1-based ``{index: key_name}`` map."""
    if len(keys_payload) < 8:
        raise AudioProcessingError("Truncated MP4 'keys' box.")
    (entry_count,) = struct.unpack_from(">I", keys_payload, 4)
    pos = 8
    keys_map: dict[int, str] = {}
    for idx in range(1, entry_count + 1):
        if pos + 8 > len(keys_payload):
            raise AudioProcessingError("Truncated entry header inside MP4 'keys' box.")
        key_size, _namespace = struct.unpack_from(">I4s", keys_payload, pos)
        if key_size < 8 or pos + key_size > len(keys_payload):
            raise AudioProcessingError(f"Invalid key entry size {key_size} inside MP4 'keys' box.")
        key_name = keys_payload[pos + 8 : pos + key_size].decode("utf-8", errors="replace")
        keys_map[idx] = key_name
        pos += key_size
    return keys_map


def _decode_ilst_data_box(data_payload: bytes) -> str | None:
    """Decode an MP4 ``ilst`` child ``data`` box payload to string."""
    if len(data_payload) < 8:
        return None
    (data_type,) = struct.unpack_from(">I", data_payload, 0)
    value_bytes = data_payload[8:]
    if data_type == 1:  # UTF-8
        return value_bytes.decode("utf-8", errors="replace")
    if data_type == 2:  # UTF-16BE
        return value_bytes.decode("utf-16-be", errors="replace")
    if data_type in (0, 21, 22) and len(value_bytes) in (1, 2, 3, 4, 8):
        signed = data_type == 21
        return str(int.from_bytes(value_bytes, byteorder="big", signed=signed))
    if value_bytes:
        return value_bytes.decode("utf-8", errors="replace")
    return None


def _extract_tags_from_meta_box(meta_box: _Mp4Box) -> dict[str, str]:
    """Extract container metadata tags from an MP4 ``meta`` box (``mdta`` & Apple ``ilst``)."""
    _, meta_children = _split_meta_payload(meta_box.payload)
    keys_box = next((b for b in meta_children if b.box_type == b"keys"), None)
    ilst_box = next((b for b in meta_children if b.box_type == b"ilst"), None)
    if ilst_box is None:
        return {}

    mdta_keys = _parse_mdta_keys_box(keys_box.payload) if keys_box is not None else {}
    tags: dict[str, str] = {}

    for item in _parse_boxes(ilst_box.payload):
        if item.box_type in (b"free", b"skip"):
            continue
        sub_boxes = _parse_boxes(item.payload)
        data_box = next((b for b in sub_boxes if b.box_type == b"data"), None)
        if data_box is None:
            continue
        decoded_val = _decode_ilst_data_box(data_box.payload)
        if decoded_val is None:
            continue

        key_idx = struct.unpack(">I", item.box_type)[0]
        if key_idx in mdta_keys:
            tags[mdta_keys[key_idx].lower()] = decoded_val
            continue

        if item.box_type == b"----":
            name_box = next((b for b in sub_boxes if b.box_type == b"name"), None)
            if name_box is not None and len(name_box.payload) > 4:
                tag_name = name_box.payload[4:].decode("utf-8", errors="replace").strip().lower()
                if tag_name:
                    tags[tag_name] = decoded_val
                    if tag_name == "initialkey" and "initial_key" not in tags:
                        tags["initial_key"] = decoded_val
                    elif tag_name == "initial_key" and "initialkey" not in tags:
                        tags["initialkey"] = decoded_val
            continue

        mapped_name = _APPLE_ILST_TAG_NAMES.get(item.box_type)
        if mapped_name is not None:
            # Do not let integer Apple 'tmpo' overwrite an explicit fractional freeform 'bpm'
            if item.box_type == b"tmpo" and "bpm" in tags:
                continue
            tags[mapped_name] = decoded_val

    return tags


def read_stem_container_tags(mp4_path: Path) -> dict[str, str]:
    """Read container-level metadata tags from an MP4/M4A/``.stem`` file in pure Python.

    Inspects ISO BMFF ``moov -> meta`` and ``moov -> udta -> meta`` boxes (supporting
    both classic Apple ``mdir`` ``ilst`` atoms and ``mdta`` ``keys``/``ilst`` metadata)
    without loading ``mdat`` payloads and with ZERO ``mutagen`` dependency.
    """
    moov_box, _file_size = _read_moov_box_from_file(Path(mp4_path))

    tags: dict[str, str] = {}
    moov_children = _parse_boxes(moov_box.payload)
    for child in moov_children:
        if child.box_type == b"meta":
            tags.update(_extract_tags_from_meta_box(child))
        elif child.box_type == b"udta":
            for uchild in _parse_boxes(child.payload):
                if uchild.box_type == b"meta":
                    tags.update(_extract_tags_from_meta_box(uchild))
    return tags


def read_ni_stem_metadata(mp4_path: Path) -> dict[str, object]:
    """Read and parse the Native Instruments ``stem`` JSON atom from an MP4/M4A file."""
    target = Path(mp4_path)
    moov_box, _file_size = _read_moov_box_from_file(target)

    udta_box = next(
        (box for box in _parse_boxes(moov_box.payload) if box.box_type == b"udta"),
        None,
    )
    if udta_box is None:
        raise AudioProcessingError(f"MP4 container has no 'moov/udta' box: {target}")

    meta_box = next(
        (box for box in _parse_boxes(udta_box.payload) if box.box_type == b"meta"),
        None,
    )
    if meta_box is None:
        raise AudioProcessingError(f"MP4 container has no 'moov/udta/meta' box: {target}")

    _, meta_children = _split_meta_payload(meta_box.payload)
    stem_box = next((box for box in meta_children if box.box_type == b"stem"), None)
    if stem_box is None:
        raise AudioProcessingError(f"MP4 container has no 'moov/udta/meta/stem' atom: {target}")

    try:
        decoded = stem_box.payload.decode("utf-8")
        parsed = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise AudioProcessingError(f"Invalid JSON inside NI 'stem' atom: {err}") from err
    if not isinstance(parsed, dict):
        raise AudioProcessingError("NI 'stem' atom JSON payload must be an object.")
    return dict(parsed)


# ---------------------------------------------------------------------------
# Audio Preparation & FFmpeg 5-Stream Muxing
# ---------------------------------------------------------------------------


def _prepare_stereo_stream(
    audio: NDArray[np.float32],
    stream_name: str,
) -> NDArray[np.float32]:
    """Validate and convert a mono/stereo float array to contiguous stereo float32."""
    arr = np.asarray(audio)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(
            f"Stream {stream_name!r} must be floating-point audio, got dtype {arr.dtype!r}."
        )
    if arr.ndim == 1:
        stereo = np.column_stack((arr, arr))
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            stereo = np.concatenate((arr, arr), axis=1)
        elif arr.shape[1] == 2:
            stereo = arr
        else:
            raise AudioProcessingError(
                f"Stream {stream_name!r} must have 1 or 2 channels, got {arr.shape[1]}."
            )
    else:
        raise AudioProcessingError(
            f"Stream {stream_name!r} must be 1D or 2D audio, got {arr.ndim}D."
        )

    if stereo.shape[0] <= 0:
        raise AudioProcessingError(f"Stream {stream_name!r} must contain at least 1 sample frame.")
    stereo_f32 = np.ascontiguousarray(stereo, dtype=np.float32)
    if not np.all(np.isfinite(stereo_f32)):
        raise AudioProcessingError(f"Stream {stream_name!r} contains NaN or infinite samples.")
    return stereo_f32


def _resolve_ffmpeg(ffmpeg_path: str | Path | None = None) -> str:
    if ffmpeg_path is not None:
        resolved = Path(ffmpeg_path)
        if not resolved.is_file():
            raise AudioProcessingError(f"Specified ffmpeg executable not found: {resolved}")
        return str(resolved)
    found = find_bundled_executable("ffmpeg") or shutil.which("ffmpeg")
    if found is None:
        raise AudioProcessingError(
            "LGPL 'ffmpeg' executable was not found in app bundle or on PATH; "
            "cannot mux .stem container."
        )
    return str(found)


def mux_stems(
    *,
    master: NDArray[np.float32],
    drums: NDArray[np.float32],
    bass: NDArray[np.float32],
    other: NDArray[np.float32],
    vocals: NDArray[np.float32],
    request: StemMuxRequest,
    ffmpeg_path: str | Path | None = None,
) -> Path:
    """Mux 5 stereo streams into a Native Instruments ``.stem.mp4`` or ``.stem.m4a``.

    Stream layout:
    - Stream 0: Master mashup mix (``default`` disposition)
    - Stream 1: Drums (``0`` disposition)
    - Stream 2: Bass (``0`` disposition)
    - Stream 3: Melody / Other (``0`` disposition)
    - Stream 4: Vocals (``0`` disposition)

    Writes atomically via a temporary staging directory + ``os.replace``.
    """
    if not isinstance(request, StemMuxRequest):
        raise AudioProcessingError(
            f"request must be a StemMuxRequest, got {type(request).__name__}."
        )

    ffmpeg_bin = _resolve_ffmpeg(ffmpeg_path)

    stream_pairs: tuple[tuple[str, NDArray[np.float32]], ...] = (
        ("Master", _prepare_stereo_stream(master, "master")),
        (request.stem_specs[0].name, _prepare_stereo_stream(drums, "drums")),
        (request.stem_specs[1].name, _prepare_stereo_stream(bass, "bass")),
        (request.stem_specs[2].name, _prepare_stereo_stream(other, "other")),
        (request.stem_specs[3].name, _prepare_stereo_stream(vocals, "vocals")),
    )

    frame_count = stream_pairs[0][1].shape[0]
    for label, buf in stream_pairs[1:]:
        if buf.shape[0] != frame_count:
            raise AudioProcessingError(
                f"All 5 stem streams must have identical frame counts; Master has "
                f"{frame_count} frames, {label!r} has {buf.shape[0]} frames."
            )

    # Reject embedded NUL bytes in metadata strings before invoking ffmpeg subprocess
    for field_name, text_val in (
        ("title", request.title),
        ("artist", request.artist),
        ("key_text", request.key_text),
        *((f"stem_specs[{i}].name", label) for i, (label, _) in enumerate(stream_pairs)),
    ):
        if isinstance(text_val, str) and "\x00" in text_val:
            raise AudioProcessingError(f"Metadata field {field_name!r} must not contain NUL bytes.")

    output_path = Path(request.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = output_path.resolve()
    stem_json = build_ni_stem_metadata_json(request.stem_specs)

    with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=".stem_mux_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        wav_paths: list[Path] = []
        wav_subtype = "PCM_24" if request.codec is StemMuxCodec.ALAC else "FLOAT"

        for idx, (_, buf) in enumerate(stream_pairs):
            wav_path = tmp_dir / f"stream_{idx}.wav"
            # Clip strictly to [-1.0, 1.0] for 24-bit integer WAV input to ALAC
            to_write = np.clip(buf, -1.0, 1.0) if wav_subtype == "PCM_24" else buf
            soundfile.write(wav_path, to_write, request.sample_rate_hz, subtype=wav_subtype)
            wav_paths.append(wav_path)

        staged_output = tmp_dir / f"staged_{output_path.name}"
        cmd: list[str] = [ffmpeg_bin, "-y", "-nostdin", "-hide_banner", "-loglevel", "error"]
        for wav_path in wav_paths:
            cmd.extend(["-protocol_whitelist", "file", "-i", f"file:{wav_path.resolve()}"])

        for idx in range(5):
            cmd.extend(["-map", f"{idx}:a:0"])

        if request.codec is StemMuxCodec.ALAC:
            cmd.extend(["-c:a", "alac"])
        elif request.codec is StemMuxCodec.AAC:
            cmd.extend(["-c:a", "aac", "-b:a", f"{request.aac_bitrate_kbps}k"])
        else:
            raise AudioProcessingError(f"Unsupported stem codec: {request.codec!r}.")

        cmd.extend(["-ar", str(request.sample_rate_hz), "-ac", "2"])

        # Stream 0 = default backward-compatible master; streams 1..4 = non-default stems
        cmd.extend(["-disposition:a:0", "default"])
        for idx in range(1, 5):
            cmd.extend([f"-disposition:a:{idx}", "0"])

        # Per-stream handler names (avoid per-stream 'title', which triggers FFmpeg UDTA warnings)
        for idx, (stream_title, _) in enumerate(stream_pairs):
            cmd.extend([f"-metadata:s:a:{idx}", f"handler_name={stream_title}"])

        # Use standard +faststart (NOT +use_metadata_tags) so moov/udta/meta preserves Apple
        # 'mdir' handler; standard Apple ilst atoms + NI 'stem' box are injected cleanly below.
        cmd.extend(["-movflags", "+faststart", "-f", "mp4", f"file:{staged_output.resolve()}"])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=_FFMPEG_MUX_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as err:
            raise AudioProcessingError(
                f"ffmpeg timed out after {_FFMPEG_MUX_TIMEOUT_SECONDS:.0f}s while muxing "
                f"5-stream .stem container {output_path.name}."
            ) from err
        except (OSError, ValueError) as err:
            raise AudioProcessingError(
                f"Failed to invoke ffmpeg while muxing 5-stream .stem container: {err}"
            ) from err

        if proc.returncode != 0 or not staged_output.is_file():
            stderr = proc.stderr.strip() or "(no stderr output)"
            raise AudioProcessingError(
                f"ffmpeg failed while muxing 5-stream .stem container (exit {proc.returncode}): "
                f"{stderr}"
            )

        # Inject standard Apple mdir ilst atoms + NI 'stem' box and patch stco/co64 offsets
        inject_ni_stem_atom(
            staged_output,
            stem_json,
            title=request.title or None,
            artist=request.artist or None,
            bpm=request.bpm,
            key_text=request.key_text or None,
        )
        os.replace(staged_output, output_path)

    return output_path


# ---------------------------------------------------------------------------
# Concrete Protocol Implementation
# ---------------------------------------------------------------------------


class FfmpegStemMuxer:
    """Native Instruments Traktor 5-track ``.stem.mp4``/``.stem.m4a`` muxer.

    Implements :class:`mashup_studio.contracts.StemContainerMuxer`.
    """

    def __init__(self, *, ffmpeg_path: str | Path | None = None) -> None:
        self._ffmpeg_path = ffmpeg_path

    def mux_stems(
        self,
        *,
        master: NDArray[np.float32],
        drums: NDArray[np.float32],
        bass: NDArray[np.float32],
        other: NDArray[np.float32],
        vocals: NDArray[np.float32],
        request: StemMuxRequest,
    ) -> Path:
        """Mux 5 stereo streams and embed the NI ``stem`` metadata atom."""
        return mux_stems(
            master=master,
            drums=drums,
            bass=bass,
            other=other,
            vocals=vocals,
            request=request,
            ffmpeg_path=self._ffmpeg_path,
        )


__all__ = [
    "FfmpegStemMuxer",
    "build_ni_stem_metadata_json",
    "inject_ni_stem_atom",
    "mux_stems",
    "read_ni_stem_metadata",
    "read_stem_container_tags",
]
