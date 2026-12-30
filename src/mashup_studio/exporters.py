"""Licensing Track B audio exporters, pure-Python metadata taggers, and Rekordbox XML.

Strictly follows Licensing Track B (Permissive / LGPLv3) with ZERO ``mutagen`` or
GPL dependencies:

- Pure-Python ID3v2.3 (UTF-16LE with BOM ``\\x01\\xff\\xfe``, big-endian uint32 frame
  sizes for legacy Pioneer CDJs) and ID3v2.4 (UTF-8 ``\\x03``, 28-bit synchsafe frame
  sizes) encoder, decoder, and idempotent MP3 tagger.
- 24-bit WAV exporter via ``soundfile`` with word-aligned RIFF ``LIST/INFO`` and
  RIFF ``id3 `` metadata chunks.
- 24-bit FLAC exporter via ``soundfile`` with pure-Python ``METADATA_BLOCK_VORBIS_COMMENT``
  (block type 4) header-chain rewriting.
- 320 kbps CBR MP3 exporter invoking LGPL ``ffmpeg`` (``libmp3lame``, ``-write_xing 0``)
  followed by atomic pure-Python ID3v2.3/v2.4 tagging.
- Rekordbox XML beatgrid (``TEMPO``) and phrase/hot-cue (``POSITION_MARK``) sidecar
  exporter built on ``pyrekordbox.rbxml.RekordboxXml`` (MIT).
- High-level :func:`export_mashup` orchestrator dynamically resolving
  ``mashup_studio.mastering.PyloudnormMasterer`` and
  ``mashup_studio.stem_mux.FfmpegStemMuxer`` when callers omit explicit instances.
"""

from __future__ import annotations

import importlib
import os
import shutil
import struct
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import soundfile
from pyrekordbox.rbxml import RekordboxXml

from mashup_studio.app import find_bundled_executable
from mashup_studio.contracts import (
    SUPPORTED_PROJECT_SAMPLE_RATES,
    AudioProcessingError,
    BeatGrid,
    ContractValidationError,
    CueKind,
    CueMarker,
    ExportAudioFormat,
    ExportMetadata,
    ExportRequest,
    Id3Version,
    LoudnessMasterer,
    MashupProjectManifest,
    MasteringReport,
    PhraseLabel,
    PhraseSegment,
    StemContainerMuxer,
    StemKind,
    StemMuxRequest,
    TempoAutomationPoint,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ID3_MAGIC: Final[bytes] = b"ID3"
_ID3_HEADER_SIZE: Final[int] = 10
_ID3_FRAME_HEADER_SIZE: Final[int] = 10
_ID3_MAX_SYNCHSAFE: Final[int] = (1 << 28) - 1

_ID3_ENC_LATIN1: Final[int] = 0x00
_ID3_ENC_UTF16_BOM: Final[int] = 0x01
_ID3_ENC_UTF16_BE: Final[int] = 0x02
_ID3_ENC_UTF8: Final[int] = 0x03

_RIFF_MAGIC: Final[bytes] = b"RIFF"
_WAVE_MAGIC: Final[bytes] = b"WAVE"
_MAX_RIFF_UINT32: Final[int] = 0xFFFFFFFF

_FLAC_MAGIC: Final[bytes] = b"fLaC"
_FLAC_BLOCK_STREAMINFO: Final[int] = 0
_FLAC_BLOCK_VORBIS_COMMENT: Final[int] = 4
_FLAC_MAX_BLOCK_LEN: Final[int] = 0xFFFFFF
_VORBIS_VENDOR: Final[str] = "Mashup Studio Track-B"

_MAX_REKORDBOX_HOT_CUES: Final[int] = 8

_PHRASE_DISPLAY_DEFAULTS: Final[dict[PhraseLabel, tuple[str, str]]] = {
    PhraseLabel.INTRO: ("Intro", "#22C55E"),
    PhraseLabel.VERSE: ("Verse", "#38BDF8"),
    PhraseLabel.CHORUS: ("Chorus Drop", "#F97316"),
    PhraseLabel.DROP: ("Chorus Drop", "#EF4444"),
    PhraseLabel.BRIDGE: ("Bridge", "#A855F7"),
    PhraseLabel.BREAKDOWN: ("Breakdown", "#EAB308"),
    PhraseLabel.INST: ("Instrumental", "#14B8A6"),
    PhraseLabel.SOLO: ("Solo", "#F59E0B"),
    PhraseLabel.OUTRO: ("Outro", "#EC4899"),
    PhraseLabel.START: ("Start", "#22C55E"),
    PhraseLabel.END: ("End", "#EC4899"),
}

_FORMAT_REKORDBOX_KIND: Final[dict[str, str]] = {
    ".wav": "WAV File",
    ".flac": "FLAC File",
    ".mp3": "MP3 File",
    ".mp4": "MP4 File",
    ".m4a": "M4A File",
}


# ---------------------------------------------------------------------------
# Frozen Export Result & Parsed ID3 Metadata Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Immutable result summary returned by :func:`export_mashup`."""

    output_path: Path
    audio_format: ExportAudioFormat
    sample_rate_hz: int
    duration_seconds: float
    mastering_report: MasteringReport | None
    rekordbox_xml_path: Path | None
    tags_written: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.tags_written, MappingProxyType):
            object.__setattr__(
                self,
                "tags_written",
                MappingProxyType({str(k): str(v) for k, v in self.tags_written.items()}),
            )


@dataclass(frozen=True, slots=True)
class ParsedId3v2Tag:
    """Structured low-level view of a decoded ID3v2.3 or ID3v2.4 binary tag."""

    major_version: int
    revision: int
    flags: int
    tag_size: int
    frames: Mapping[str, str]
    frame_encodings: Mapping[str, int]
    frame_payload_sizes: Mapping[str, int]


# ---------------------------------------------------------------------------
# Shared Validation, Formatting, & Atomic File Helpers
# ---------------------------------------------------------------------------


def _format_exact_bpm(bpm: float) -> str:
    """Format BPM cleanly without trailing noise (e.g. 128.0 -> '128', 126.5 -> '126.5')."""
    text = f"{float(bpm):.3f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _validate_sample_rate(sample_rate_hz: int) -> None:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
        raise ContractValidationError(
            f"sample_rate_hz must be an integer, got {type(sample_rate_hz).__name__}."
        )
    if sample_rate_hz not in SUPPORTED_PROJECT_SAMPLE_RATES:
        raise ContractValidationError(
            f"sample_rate_hz must be one of {SUPPORTED_PROJECT_SAMPLE_RATES}, got {sample_rate_hz}."
        )


def _normalize_audio_array(
    audio: NDArray[np.float32],
    *,
    name: str = "audio",
    force_stereo: bool = False,
) -> NDArray[np.float32]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise AudioProcessingError(f"{name} must contain at least one audio frame.")
        arr = np.stack([arr, arr], axis=1) if force_stereo else arr[:, np.newaxis]
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] not in (1, 2):
            raise AudioProcessingError(
                f"{name} must have shape (frames, 1|2) with frames > 0, got {arr.shape}."
            )
        if force_stereo and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
    else:
        raise AudioProcessingError(f"{name} must be 1D or 2D audio, got shape {arr.shape}.")

    if not np.all(np.isfinite(arr)):
        raise AudioProcessingError(f"{name} contains non-finite (NaN or Inf) samples.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
    except OSError as err:
        tmp_path.unlink(missing_ok=True)
        raise AudioProcessingError(f"Failed to write {path}: {err}") from err


def _resolve_ffmpeg_binary(ffmpeg_bin: str | None = None) -> str:
    if ffmpeg_bin is not None:
        return ffmpeg_bin
    found = find_bundled_executable("ffmpeg") or shutil.which("ffmpeg")
    if found is None:
        raise AudioProcessingError(
            "LGPL ffmpeg binary not found in app bundle or on PATH; "
            "ensure the Pixi environment is active."
        )
    return str(found)


def _resolve_default_masterer() -> LoudnessMasterer:
    """Dynamically load PyloudnormMasterer without static cross-worktree imports."""
    try:
        module = importlib.import_module("mashup_studio.mastering")
    except ModuleNotFoundError as err:
        raise AudioProcessingError(
            "Default LoudnessMasterer ('mashup_studio.mastering.PyloudnormMasterer') "
            "is not available in this environment; pass an explicit masterer or merge "
            "the mastering module."
        ) from err
    cls = getattr(module, "PyloudnormMasterer", None)
    if cls is None:
        raise AudioProcessingError(
            "Module 'mashup_studio.mastering' does not export 'PyloudnormMasterer'."
        )
    instance: Any = cls()
    if not isinstance(instance, LoudnessMasterer):
        raise AudioProcessingError(
            "mashup_studio.mastering.PyloudnormMasterer does not satisfy LoudnessMasterer."
        )
    return instance


def _resolve_default_stem_muxer() -> StemContainerMuxer:
    """Dynamically load FfmpegStemMuxer without static cross-worktree imports."""
    try:
        module = importlib.import_module("mashup_studio.stem_mux")
    except ModuleNotFoundError as err:
        raise AudioProcessingError(
            "Default StemContainerMuxer ('mashup_studio.stem_mux.FfmpegStemMuxer') "
            "is not available in this environment; pass an explicit stem_muxer or merge "
            "the stem_mux module."
        ) from err
    cls = getattr(module, "FfmpegStemMuxer", None)
    if cls is None:
        raise AudioProcessingError(
            "Module 'mashup_studio.stem_mux' does not export 'FfmpegStemMuxer'."
        )
    instance: Any = cls()
    if not isinstance(instance, StemContainerMuxer):
        raise AudioProcessingError(
            "mashup_studio.stem_mux.FfmpegStemMuxer does not satisfy StemContainerMuxer."
        )
    return instance


# ---------------------------------------------------------------------------
# Pure-Python ID3v2.3 & ID3v2.4 Encoder / Decoder (Zero mutagen)
# ---------------------------------------------------------------------------


def _encode_synchsafe(value: int) -> bytes:
    if value < 0 or value > _ID3_MAX_SYNCHSAFE:
        raise AudioProcessingError(
            f"ID3v2 synchsafe size out of range [0, {_ID3_MAX_SYNCHSAFE}]: {value}."
        )
    return bytes(
        (
            (value >> 21) & 0x7F,
            (value >> 14) & 0x7F,
            (value >> 7) & 0x7F,
            value & 0x7F,
        )
    )


def _decode_synchsafe(raw: bytes) -> int:
    if len(raw) != 4:
        raise AudioProcessingError(f"Expected 4 bytes for synchsafe integer, got {len(raw)}.")
    if any(b & 0x80 for b in raw):
        raise AudioProcessingError(f"Invalid synchsafe integer bytes: {raw!r}.")
    return (raw[0] << 21) | (raw[1] << 14) | (raw[2] << 7) | raw[3]


def _encode_id3_text_payload(text: str, version: Id3Version) -> bytes:
    if version is Id3Version.ID3V2_3:
        return b"\x01\xff\xfe" + text.encode("utf-16-le")
    return b"\x03" + text.encode("utf-8")


def _encode_id3_txxx_payload(description: str, value: str, version: Id3Version) -> bytes:
    if version is Id3Version.ID3V2_3:
        return (
            b"\x01\xff\xfe"
            + description.encode("utf-16-le")
            + b"\x00\x00\xff\xfe"
            + value.encode("utf-16-le")
        )
    return b"\x03" + description.encode("utf-8") + b"\x00" + value.encode("utf-8")


def _encode_id3_comm_payload(
    comment: str,
    version: Id3Version,
    *,
    language: str = "eng",
    short_description: str = "",
) -> bytes:
    lang_bytes = language.encode("ascii")[:3].ljust(3, b" ")
    if version is Id3Version.ID3V2_3:
        return (
            b"\x01"
            + lang_bytes
            + b"\xff\xfe"
            + short_description.encode("utf-16-le")
            + b"\x00\x00\xff\xfe"
            + comment.encode("utf-16-le")
        )
    return (
        b"\x03" + lang_bytes + short_description.encode("utf-8") + b"\x00" + comment.encode("utf-8")
    )


def _pack_id3_frame(frame_id: str, payload: bytes, version: Id3Version) -> bytes:
    fid_bytes = frame_id.encode("ascii")
    if len(fid_bytes) != 4:
        raise AudioProcessingError(f"ID3v2 frame ID must be 4 ASCII chars, got {frame_id!r}.")
    if version is Id3Version.ID3V2_3:
        size_bytes = struct.pack(">I", len(payload))
    else:
        size_bytes = _encode_synchsafe(len(payload))
    return fid_bytes + size_bytes + b"\x00\x00" + payload


def build_id3v2_tag(metadata: ExportMetadata) -> bytes:
    """Build a complete ID3v2.3 or ID3v2.4 binary tag from ``metadata``.

    - ``Id3Version.ID3V2_3`` uses big-endian uint32 frame sizes and UTF-16LE with BOM
      (``\\x01\\xff\\xfe``) for legacy Pioneer CDJ compatibility.
    - ``Id3Version.ID3V2_4`` uses 28-bit synchsafe frame sizes and UTF-8 (``\\x03``).
    """
    version = metadata.id3_version
    frames: list[bytes] = []

    frames.append(
        _pack_id3_frame("TIT2", _encode_id3_text_payload(metadata.title, version), version)
    )
    if metadata.artist:
        frames.append(
            _pack_id3_frame("TPE1", _encode_id3_text_payload(metadata.artist, version), version)
        )
    if metadata.album:
        frames.append(
            _pack_id3_frame("TALB", _encode_id3_text_payload(metadata.album, version), version)
        )
    if metadata.bpm is not None:
        bpm_str = _format_exact_bpm(metadata.bpm)
        frames.append(_pack_id3_frame("TBPM", _encode_id3_text_payload(bpm_str, version), version))

    formatted_key = metadata.formatted_key()
    if formatted_key is not None and metadata.camelot_key is not None:
        frames.append(
            _pack_id3_frame("TKEY", _encode_id3_text_payload(formatted_key, version), version)
        )
        frames.append(
            _pack_id3_frame(
                "TXXX",
                _encode_id3_txxx_payload("CAMELOT_KEY", metadata.camelot_key.code, version),
                version,
            )
        )
        frames.append(
            _pack_id3_frame(
                "TXXX",
                _encode_id3_txxx_payload("OPEN_KEY", metadata.camelot_key.open_key, version),
                version,
            )
        )
        frames.append(
            _pack_id3_frame(
                "TXXX",
                _encode_id3_txxx_payload("KEY_NOTATION", metadata.key_notation.value, version),
                version,
            )
        )

    if metadata.comment:
        frames.append(
            _pack_id3_frame("COMM", _encode_id3_comm_payload(metadata.comment, version), version)
        )

    body = b"".join(frames)
    major = 3 if version is Id3Version.ID3V2_3 else 4
    header = _ID3_MAGIC + bytes((major, 0, 0)) + _encode_synchsafe(len(body))
    return header + body


def strip_id3v2_tag(data: bytes) -> bytes:
    """Strip any leading ID3v2 header(s) from raw MP3 bytes so re-tagging is idempotent."""
    offset = 0
    total = len(data)
    while offset + _ID3_HEADER_SIZE <= total and data[offset : offset + 3] == _ID3_MAGIC:
        major = data[offset + 3]
        flags = data[offset + 5]
        size_bytes = data[offset + 6 : offset + 10]
        if major not in (2, 3, 4) or any(b & 0x80 for b in size_bytes):
            break
        tag_size = _decode_synchsafe(size_bytes)
        footer_size = 10 if (major == 4 and (flags & 0x10)) else 0
        next_offset = offset + _ID3_HEADER_SIZE + tag_size + footer_size
        if next_offset > total:
            break
        offset = next_offset
    return data[offset:]


def _decode_utf16_with_bom(raw: bytes) -> str:
    # Strip aligned UTF-16 null terminators
    end = len(raw)
    while end >= 2 and raw[end - 2 : end] == b"\x00\x00":
        end -= 2
    trimmed = raw[:end]
    if not trimmed:
        return ""
    if trimmed.startswith(b"\xff\xfe"):
        return trimmed[2:].decode("utf-16-le")
    if trimmed.startswith(b"\xfe\xff"):
        return trimmed[2:].decode("utf-16-be")
    return trimmed.decode("utf-16-le")


def _split_utf16_null(raw: bytes) -> tuple[bytes, bytes]:
    for idx in range(0, len(raw) - 1, 2):
        if raw[idx : idx + 2] == b"\x00\x00":
            return raw[:idx], raw[idx + 2 :]
    return raw, b""


def _decode_encoded_text(encoding: int, raw: bytes) -> str:
    if encoding == _ID3_ENC_LATIN1:
        return raw.rstrip(b"\x00").decode("latin-1")
    if encoding == _ID3_ENC_UTF16_BOM:
        return _decode_utf16_with_bom(raw)
    if encoding == _ID3_ENC_UTF16_BE:
        end = len(raw)
        while end >= 2 and raw[end - 2 : end] == b"\x00\x00":
            end -= 2
        return raw[:end].decode("utf-16-be")
    if encoding == _ID3_ENC_UTF8:
        return raw.rstrip(b"\x00").decode("utf-8")
    raise AudioProcessingError(f"Unsupported ID3v2 text encoding byte: 0x{encoding:02x}.")


def _decode_encoded_pair(encoding: int, raw: bytes) -> tuple[str, str]:
    if encoding in (_ID3_ENC_UTF16_BOM, _ID3_ENC_UTF16_BE):
        left, right = _split_utf16_null(raw)
        return _decode_encoded_text(encoding, left), _decode_encoded_text(encoding, right)
    sep = raw.find(b"\x00")
    if sep < 0:
        return _decode_encoded_text(encoding, raw), ""
    return (
        _decode_encoded_text(encoding, raw[:sep]),
        _decode_encoded_text(encoding, raw[sep + 1 :]),
    )


def parse_id3v2_tag(source: Path | bytes) -> ParsedId3v2Tag:
    """Parse an ID3v2.3 or ID3v2.4 binary tag from raw bytes or a file path."""
    raw = source.read_bytes() if isinstance(source, Path) else bytes(source)
    if len(raw) < _ID3_HEADER_SIZE or raw[:3] != _ID3_MAGIC:
        raise AudioProcessingError("No valid ID3v2 header found.")

    major = raw[3]
    revision = raw[4]
    flags = raw[5]
    if major not in (3, 4):
        raise AudioProcessingError(f"Unsupported ID3v2 major version: 2.{major}.")

    tag_size = _decode_synchsafe(raw[6:10])
    body_end = _ID3_HEADER_SIZE + tag_size
    if body_end > len(raw):
        raise AudioProcessingError(
            f"Truncated ID3v2 tag: header declares {tag_size} bytes, only {len(raw) - 10} present."
        )

    pos = _ID3_HEADER_SIZE
    # Skip optional extended header if flag bit 6 (0x40) is set
    if flags & 0x40:
        if pos + 4 > body_end:
            raise AudioProcessingError("Truncated ID3v2 extended header.")
        if major == 3:
            ext_size = struct.unpack(">I", raw[pos : pos + 4])[0]
            pos += 4 + ext_size
        else:
            ext_size = _decode_synchsafe(raw[pos : pos + 4])
            pos += ext_size

    frames: dict[str, str] = {}
    frame_encodings: dict[str, int] = {}
    frame_payload_sizes: dict[str, int] = {}

    while pos + _ID3_FRAME_HEADER_SIZE <= body_end:
        fid_raw = raw[pos : pos + 4]
        if fid_raw == b"\x00\x00\x00\x00":
            break
        try:
            frame_id = fid_raw.decode("ascii")
        except UnicodeDecodeError as err:
            raise AudioProcessingError(f"Invalid non-ASCII ID3v2 frame ID: {fid_raw!r}.") from err

        size_slice = raw[pos + 4 : pos + 8]
        frame_size = (
            struct.unpack(">I", size_slice)[0] if major == 3 else _decode_synchsafe(size_slice)
        )
        pos += _ID3_FRAME_HEADER_SIZE
        if frame_size == 0 or pos + frame_size > body_end:
            break

        payload = raw[pos : pos + frame_size]
        pos += frame_size

        if frame_id == "TXXX":
            enc = payload[0]
            desc, val = _decode_encoded_pair(enc, payload[1:])
            key = f"TXXX:{desc}" if desc else "TXXX"
            frames[key] = val
            frame_encodings[key] = enc
            frame_payload_sizes[key] = frame_size
        elif frame_id == "COMM":
            if len(payload) < 4:
                continue
            enc = payload[0]
            # payload[1:4] is 3-byte ISO-639-2 language code
            _short_desc, text = _decode_encoded_pair(enc, payload[4:])
            frames["COMM"] = text
            frame_encodings["COMM"] = enc
            frame_payload_sizes["COMM"] = frame_size
        elif frame_id.startswith("T"):
            enc = payload[0]
            frames[frame_id] = _decode_encoded_text(enc, payload[1:])
            frame_encodings[frame_id] = enc
            frame_payload_sizes[frame_id] = frame_size

    return ParsedId3v2Tag(
        major_version=major,
        revision=revision,
        flags=flags,
        tag_size=tag_size,
        frames=MappingProxyType(frames),
        frame_encodings=MappingProxyType(frame_encodings),
        frame_payload_sizes=MappingProxyType(frame_payload_sizes),
    )


def read_id3v2_tags(source: Path | bytes) -> dict[str, str]:
    """Read ID3v2.3/v2.4 frames into a plain dict (``TIT2``, ``TBPM``, ``TKEY``, ``TXXX:*``)."""
    parsed = parse_id3v2_tag(source)
    return dict(parsed.frames)


def write_mp3_id3v2_tags(mp3_path: Path, metadata: ExportMetadata) -> dict[str, str]:
    """Strip any existing ID3v2 header, prepend a fresh ID3v2.3/v2.4 tag atomically."""
    if not mp3_path.is_file():
        raise AudioProcessingError(f"MP3 file not found: {mp3_path}")
    raw_mp3 = mp3_path.read_bytes()
    audio_frames = strip_id3v2_tag(raw_mp3)
    tag_bytes = build_id3v2_tag(metadata)
    _atomic_write_bytes(mp3_path, tag_bytes + audio_frames)
    return read_id3v2_tags(tag_bytes)


# ---------------------------------------------------------------------------
# 24-bit WAV Exporter & Pure-Python RIFF LIST/INFO + `id3 ` Chunk Tagger
# ---------------------------------------------------------------------------


def _pack_riff_chunk(chunk_id: bytes, payload: bytes) -> bytes:
    if len(chunk_id) != 4:
        raise AudioProcessingError(f"RIFF chunk ID must be 4 bytes, got {chunk_id!r}.")
    pad = b"\x00" if (len(payload) % 2 == 1) else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


def _build_wav_list_info_chunk(metadata: ExportMetadata) -> bytes:
    subchunks: list[bytes] = []
    entries: list[tuple[bytes, str]] = [(b"INAM", metadata.title)]
    if metadata.artist:
        entries.append((b"IART", metadata.artist))
    if metadata.album:
        entries.append((b"IPRD", metadata.album))
    if metadata.comment:
        entries.append((b"ICMT", metadata.comment))
    for sub_id, value in entries:
        encoded = value.encode("utf-8") + b"\x00"
        subchunks.append(_pack_riff_chunk(sub_id, encoded))
    return _pack_riff_chunk(b"LIST", b"INFO" + b"".join(subchunks))


def _iter_riff_wave_chunks(raw: bytes) -> list[tuple[bytes, bytes]]:
    if len(raw) < 12 or raw[:4] != _RIFF_MAGIC or raw[8:12] != _WAVE_MAGIC:
        raise AudioProcessingError("Invalid RIFF/WAVE file header.")
    declared_end = min(len(raw), 8 + struct.unpack("<I", raw[4:8])[0])
    chunks: list[tuple[bytes, bytes]] = []
    pos = 12
    while pos + 8 <= declared_end:
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        data_start = pos + 8
        data_end = data_start + chunk_size
        if data_end > len(raw):
            raise AudioProcessingError(
                f"Truncated RIFF chunk {chunk_id!r}: declared {chunk_size} bytes."
            )
        chunks.append((chunk_id, raw[data_start:data_end]))
        pos = data_end + (chunk_size % 2)
    return chunks


def write_wav_metadata(wav_path: Path, metadata: ExportMetadata) -> dict[str, str]:
    """Append/replace word-aligned RIFF ``LIST/INFO`` and ``id3 `` chunks in a WAV file."""
    if not wav_path.is_file():
        raise AudioProcessingError(f"WAV file not found: {wav_path}")

    raw = wav_path.read_bytes()
    existing_chunks = _iter_riff_wave_chunks(raw)

    preserved: list[bytes] = []
    for chunk_id, payload in existing_chunks:
        # Strip prior LIST/INFO and id3 chunks for idempotent re-tagging
        if chunk_id == b"LIST" and payload[:4] == b"INFO":
            continue
        if chunk_id.lower() == b"id3 ":
            continue
        preserved.append(_pack_riff_chunk(chunk_id, payload))

    list_info_chunk = _build_wav_list_info_chunk(metadata)
    id3_bytes = build_id3v2_tag(metadata)
    id3_chunk = _pack_riff_chunk(b"id3 ", id3_bytes)

    wave_body = _WAVE_MAGIC + b"".join(preserved) + list_info_chunk + id3_chunk
    if len(wave_body) > _MAX_RIFF_UINT32:
        raise AudioProcessingError("WAV file exceeds 4 GiB RIFF size limit.")

    full_riff = _RIFF_MAGIC + struct.pack("<I", len(wave_body)) + wave_body
    _atomic_write_bytes(wav_path, full_riff)
    return read_wav_metadata(wav_path)


def read_wav_metadata(wav_path: Path) -> dict[str, str]:
    """Read RIFF ``LIST/INFO`` (``INAM``/``IART``/``IPRD``/``ICMT``) and ``id3 `` tags from WAV."""
    if not wav_path.is_file():
        raise AudioProcessingError(f"WAV file not found: {wav_path}")

    raw = wav_path.read_bytes()
    chunks = _iter_riff_wave_chunks(raw)
    result: dict[str, str] = {}

    for chunk_id, payload in chunks:
        if chunk_id == b"LIST" and len(payload) >= 4 and payload[:4] == b"INFO":
            pos = 4
            while pos + 8 <= len(payload):
                sub_id = payload[pos : pos + 4].decode("ascii", errors="replace")
                sub_size = struct.unpack("<I", payload[pos + 4 : pos + 8])[0]
                sub_start = pos + 8
                sub_end = sub_start + sub_size
                if sub_end > len(payload):
                    break
                text = payload[sub_start:sub_end].rstrip(b"\x00").decode("utf-8", errors="replace")
                result[sub_id] = text
                pos = sub_end + (sub_size % 2)
        elif chunk_id.lower() == b"id3 ":
            result.update(read_id3v2_tags(payload))

    return result


def export_wav_24(
    audio: NDArray[np.float32],
    output_path: Path,
    sample_rate_hz: int,
    metadata: ExportMetadata,
) -> Path:
    """Encode 24-bit PCM WAV via ``soundfile`` and embed RIFF ``LIST/INFO`` + ``id3 `` tags."""
    _validate_sample_rate(sample_rate_hz)
    normalized = _normalize_audio_array(audio, name="audio", force_stereo=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_wav = output_path.with_name(f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.wav")
    try:
        soundfile.write(tmp_wav, normalized, sample_rate_hz, format="WAV", subtype="PCM_24")
        write_wav_metadata(tmp_wav, metadata)
        os.replace(tmp_wav, output_path)
    except Exception as err:
        tmp_wav.unlink(missing_ok=True)
        if isinstance(err, (AudioProcessingError, ContractValidationError)):
            raise
        raise AudioProcessingError(f"Failed to export 24-bit WAV to {output_path}: {err}") from err
    return output_path


# ---------------------------------------------------------------------------
# 24-bit FLAC Exporter & Pure-Python Vorbis Comment Block Tagger
# ---------------------------------------------------------------------------


def _build_vorbis_comment_payload(metadata: ExportMetadata) -> bytes:
    comments: list[tuple[str, str]] = [("TITLE", metadata.title)]
    if metadata.artist:
        comments.append(("ARTIST", metadata.artist))
    if metadata.album:
        comments.append(("ALBUM", metadata.album))
    if metadata.bpm is not None:
        comments.append(("BPM", _format_exact_bpm(metadata.bpm)))
    formatted_key = metadata.formatted_key()
    if formatted_key is not None and metadata.camelot_key is not None:
        comments.append(("INITIALKEY", formatted_key))
        comments.append(("KEY", formatted_key))
        comments.append(("CAMELOT_KEY", metadata.camelot_key.code))
        comments.append(("OPEN_KEY", metadata.camelot_key.open_key))
    if metadata.comment:
        comments.append(("COMMENT", metadata.comment))

    vendor_bytes = _VORBIS_VENDOR.encode("utf-8")
    parts: list[bytes] = [
        struct.pack("<I", len(vendor_bytes)),
        vendor_bytes,
        struct.pack("<I", len(comments)),
    ]
    for key, val in comments:
        entry = f"{key.upper()}={val}".encode()
        parts.append(struct.pack("<I", len(entry)))
        parts.append(entry)
    payload = b"".join(parts)
    if len(payload) > _FLAC_MAX_BLOCK_LEN:
        raise AudioProcessingError("Vorbis comment block exceeds 16 MiB FLAC block size limit.")
    return payload


def _parse_flac_metadata_blocks(raw: bytes) -> tuple[list[tuple[int, bytes]], int]:
    if len(raw) < 4 or raw[:4] != _FLAC_MAGIC:
        raise AudioProcessingError("Invalid FLAC file: missing 'fLaC' magic header.")

    blocks: list[tuple[int, bytes]] = []
    pos = 4
    seen_last = False
    while pos + 4 <= len(raw):
        header_byte = raw[pos]
        is_last = bool(header_byte & 0x80)
        block_type = header_byte & 0x7F
        block_len = int.from_bytes(raw[pos + 1 : pos + 4], "big")
        pos += 4
        if pos + block_len > len(raw):
            raise AudioProcessingError(
                f"Truncated FLAC metadata block (type={block_type}, declared={block_len})."
            )
        blocks.append((block_type, raw[pos : pos + block_len]))
        pos += block_len
        if is_last:
            seen_last = True
            break

    if not seen_last or not blocks or blocks[0][0] != _FLAC_BLOCK_STREAMINFO:
        raise AudioProcessingError("Invalid FLAC header chain: missing STREAMINFO or last-block.")
    return blocks, pos


def write_flac_vorbis_comments(flac_path: Path, metadata: ExportMetadata) -> dict[str, str]:
    """Insert or replace ``METADATA_BLOCK_VORBIS_COMMENT`` (type 4) in a FLAC file."""
    if not flac_path.is_file():
        raise AudioProcessingError(f"FLAC file not found: {flac_path}")

    raw = flac_path.read_bytes()
    blocks, audio_offset = _parse_flac_metadata_blocks(raw)
    new_vc_payload = _build_vorbis_comment_payload(metadata)

    updated_blocks: list[tuple[int, bytes]] = []
    inserted = False
    for block_type, payload in blocks:
        if block_type == _FLAC_BLOCK_VORBIS_COMMENT:
            if not inserted:
                updated_blocks.append((_FLAC_BLOCK_VORBIS_COMMENT, new_vc_payload))
                inserted = True
            continue
        updated_blocks.append((block_type, payload))
        if block_type == _FLAC_BLOCK_STREAMINFO and not inserted:
            # Delay insertion only if an existing VORBIS_COMMENT appears later
            pass

    if not inserted:
        # Insert immediately after STREAMINFO (index 0)
        updated_blocks.insert(1, (_FLAC_BLOCK_VORBIS_COMMENT, new_vc_payload))

    out_parts: list[bytes] = [_FLAC_MAGIC]
    last_idx = len(updated_blocks) - 1
    for idx, (block_type, payload) in enumerate(updated_blocks):
        header_byte = (block_type & 0x7F) | (0x80 if idx == last_idx else 0x00)
        out_parts.append(bytes((header_byte,)) + len(payload).to_bytes(3, "big") + payload)

    out_parts.append(raw[audio_offset:])
    _atomic_write_bytes(flac_path, b"".join(out_parts))
    return read_flac_vorbis_comments(flac_path)


def read_flac_vorbis_comments(flac_path: Path) -> dict[str, str]:
    """Read ``METADATA_BLOCK_VORBIS_COMMENT`` key/value pairs from a FLAC file."""
    if not flac_path.is_file():
        raise AudioProcessingError(f"FLAC file not found: {flac_path}")

    raw = flac_path.read_bytes()
    blocks, _audio_offset = _parse_flac_metadata_blocks(raw)
    comments: dict[str, str] = {}

    for block_type, payload in blocks:
        if block_type != _FLAC_BLOCK_VORBIS_COMMENT:
            continue
        if len(payload) < 8:
            raise AudioProcessingError("Truncated FLAC VORBIS_COMMENT block.")
        pos = 0
        vendor_len = struct.unpack("<I", payload[pos : pos + 4])[0]
        pos += 4 + vendor_len
        if pos + 4 > len(payload):
            raise AudioProcessingError("Truncated FLAC VORBIS_COMMENT count field.")
        count = struct.unpack("<I", payload[pos : pos + 4])[0]
        pos += 4
        for _ in range(count):
            if pos + 4 > len(payload):
                raise AudioProcessingError("Truncated FLAC VORBIS_COMMENT entry header.")
            entry_len = struct.unpack("<I", payload[pos : pos + 4])[0]
            pos += 4
            if pos + entry_len > len(payload):
                raise AudioProcessingError("Truncated FLAC VORBIS_COMMENT entry body.")
            entry_text = payload[pos : pos + entry_len].decode("utf-8")
            pos += entry_len
            if "=" in entry_text:
                k, v = entry_text.split("=", 1)
                comments[k.upper()] = v
        break

    return comments


def export_flac_24(
    audio: NDArray[np.float32],
    output_path: Path,
    sample_rate_hz: int,
    metadata: ExportMetadata,
) -> Path:
    """Encode 24-bit lossless FLAC via ``soundfile`` and write Vorbis comment metadata."""
    _validate_sample_rate(sample_rate_hz)
    normalized = _normalize_audio_array(audio, name="audio", force_stereo=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_flac = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.flac"
    )
    try:
        soundfile.write(tmp_flac, normalized, sample_rate_hz, format="FLAC", subtype="PCM_24")
        write_flac_vorbis_comments(tmp_flac, metadata)
        os.replace(tmp_flac, output_path)
    except Exception as err:
        tmp_flac.unlink(missing_ok=True)
        if isinstance(err, (AudioProcessingError, ContractValidationError)):
            raise
        raise AudioProcessingError(f"Failed to export 24-bit FLAC to {output_path}: {err}") from err
    return output_path


# ---------------------------------------------------------------------------
# 320 kbps CBR MP3 Exporter (LGPL FFmpeg + Pure-Python ID3v2.3/v2.4)
# ---------------------------------------------------------------------------


def export_mp3_320_cbr(
    audio: NDArray[np.float32],
    output_path: Path,
    sample_rate_hz: int,
    metadata: ExportMetadata,
    *,
    ffmpeg_bin: str | None = None,
) -> Path:
    """Encode 320 kbps strict CBR MP3 via LGPL ``ffmpeg`` and write pure-Python ID3v2 tags."""
    _validate_sample_rate(sample_rate_hz)
    normalized = _normalize_audio_array(audio, name="audio", force_stereo=False)
    resolved_ffmpeg = _resolve_ffmpeg_binary(ffmpeg_bin)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_mp3 = output_path.with_name(f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.mp3")
    with tempfile.TemporaryDirectory(prefix="mashup_mp3_export_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "input.wav"
        try:
            soundfile.write(tmp_wav, normalized, sample_rate_hz, format="WAV", subtype="FLOAT")
            cmd = [
                resolved_ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_wav),
                "-vn",
                "-map_metadata",
                "-1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                "-minrate",
                "320k",
                "-maxrate",
                "320k",
                "-bufsize",
                "320k",
                "-write_xing",
                "0",
                "-write_id3v1",
                "0",
                "-id3v2_version",
                "0",
                str(tmp_mp3),
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                stderr = completed.stderr.strip() or f"exit code {completed.returncode}"
                raise AudioProcessingError(f"ffmpeg 320k CBR MP3 encoding failed: {stderr}")
            write_mp3_id3v2_tags(tmp_mp3, metadata)
            os.replace(tmp_mp3, output_path)
        except Exception as err:
            tmp_mp3.unlink(missing_ok=True)
            if isinstance(err, (AudioProcessingError, ContractValidationError)):
                raise
            raise AudioProcessingError(
                f"Failed to export 320 kbps CBR MP3 to {output_path}: {err}"
            ) from err
    return output_path


# ---------------------------------------------------------------------------
# Rekordbox XML Beatgrid & Phrase Hot-Cue Sidecar (pyrekordbox MIT)
# ---------------------------------------------------------------------------


def _parse_hex_rgb(color_hex: str) -> tuple[int, int, int]:
    cleaned = color_hex.strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 255, 255)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (255, 255, 255)


def _beats_to_seconds(
    position_beats: float,
    *,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint] = (),
    origin_seconds: float = 0.0,
) -> float:
    """Convert master beat coordinates into timeline seconds respecting tempo automation."""
    target_beat = max(0.0, float(position_beats))
    if not tempo_automation:
        return origin_seconds + (target_beat * 60.0 / float(master_bpm))

    elapsed = origin_seconds
    current_beat = 0.0
    current_bpm = float(master_bpm)

    for point in tempo_automation:
        pt_beat = float(point.position_beats)
        if pt_beat <= 0.0:
            current_bpm = float(point.bpm)
            continue
        if target_beat <= pt_beat:
            elapsed += (target_beat - current_beat) * (60.0 / current_bpm)
            return elapsed
        elapsed += (pt_beat - current_beat) * (60.0 / current_bpm)
        current_beat = pt_beat
        current_bpm = float(point.bpm)

    elapsed += (target_beat - current_beat) * (60.0 / current_bpm)
    return elapsed


def _first_downbeat_bar_index(beat_grid: BeatGrid | None) -> int:
    """Return the bar_index of Bar 1 (first downbeat), handling pickup beats cleanly."""
    if beat_grid is None:
        return 0
    for beat in beat_grid.beats:
        if beat.is_downbeat:
            return int(beat.bar_index)
    return 0


def _resolve_track_clip_shift_frames(
    manifest: MashupProjectManifest | None,
    track_id: str | None,
) -> int:
    """Return net timeline frame shift (timeline_offset - source_in) for a track's first clip."""
    if manifest is None or not track_id:
        return 0
    track_clips = [c for c in manifest.clips if c.track_id == track_id]
    if not track_clips:
        return 0
    active_clips = [c for c in track_clips if not c.muted]
    candidates = active_clips if active_clips else track_clips
    ref_clip = min(candidates, key=lambda c: (c.timeline_offset_frames, c.source_in_frame))
    return int(ref_clip.timeline_offset_frames) - int(ref_clip.source_in_frame)


def _build_tempo_entries(
    *,
    master_bpm: float,
    tempo_automation: Sequence[TempoAutomationPoint],
    beat_grid: BeatGrid | None,
    clip_shift_frames: int = 0,
) -> list[tuple[float, float, str, int]]:
    """Return Rekordbox ``TEMPO`` tuples ``(Inizio, Bpm, Metro, Battito)``."""
    beats_per_bar = beat_grid.beats_per_bar if beat_grid is not None else 4
    metro = f"{beats_per_bar}/4"

    origin_sec = 0.0
    if beat_grid is not None:
        shifted_frame = max(
            0, beat_grid.first_downbeat_frame + beat_grid.slip_offset_frames + clip_shift_frames
        )
        origin_sec = shifted_frame / float(beat_grid.sample_rate_hz)

    # 1. Explicit master tempo automation points take precedence
    if tempo_automation:
        entries: list[tuple[float, float, str, int]] = []
        first_pt = tempo_automation[0]
        if first_pt.position_beats > 1e-6:
            entries.append((round(origin_sec, 3) or 0.0, round(float(master_bpm), 2), metro, 1))
        for pt in tempo_automation:
            sec = _beats_to_seconds(
                pt.position_beats,
                master_bpm=master_bpm,
                tempo_automation=tempo_automation,
                origin_seconds=origin_sec,
            )
            battito = (round(pt.position_beats) % beats_per_bar) + 1
            rounded_sec = round(sec, 3) or 0.0
            entry = (rounded_sec, round(float(pt.bpm), 2), metro, battito)
            if entries and entries[-1][0] == rounded_sec:
                entries[-1] = entry
            else:
                entries.append(entry)
        return entries

    # 2. Variable-tempo BeatGrid emits tempo changes across downbeats/beats
    if beat_grid is not None and beat_grid.is_variable_tempo and len(beat_grid.beats) >= 2:
        last_at_or_before_zero: tuple[float, float, str, int] | None = None
        positive_entries: list[tuple[float, float, str, int]] = []
        shift_sec = (beat_grid.slip_offset_frames + clip_shift_frames) / float(
            beat_grid.sample_rate_hz
        )
        last_bpm: float | None = None
        beats = beat_grid.beats
        for idx in range(len(beats) - 1):
            b0 = beats[idx]
            b1 = beats[idx + 1]
            dt = b1.time_seconds - b0.time_seconds
            if dt <= 1e-6:
                continue
            inst_bpm = round(60.0 / dt, 2)
            if last_bpm is None or abs(inst_bpm - last_bpm) >= 0.05:
                shifted_sec = round(b0.time_seconds + shift_sec, 3)
                if shifted_sec <= 0.0:
                    last_at_or_before_zero = (0.0, inst_bpm, metro, b0.beat_in_bar)
                else:
                    pos_entry = (shifted_sec, inst_bpm, metro, b0.beat_in_bar)
                    if positive_entries and positive_entries[-1][0] == shifted_sec:
                        positive_entries[-1] = pos_entry
                    else:
                        positive_entries.append(pos_entry)
                last_bpm = inst_bpm
        entries = (
            [last_at_or_before_zero, *positive_entries]
            if last_at_or_before_zero is not None
            else positive_entries
        )
        if entries:
            return entries

    # 3. Standard constant-tempo mashup master grid
    return [(round(origin_sec, 3), round(float(master_bpm), 2), metro, 1)]


def _set_mark_rgb(mark: object, color_hex: str) -> None:
    element = getattr(mark, "_element", None)
    if element is None:
        return
    r, g, b = _parse_hex_rgb(color_hex)
    element.set("Red", str(r))
    element.set("Green", str(g))
    element.set("Blue", str(b))


def export_rekordbox_xml(
    xml_path: Path,
    *,
    audio_path: Path,
    metadata: ExportMetadata,
    duration_seconds: float,
    sample_rate_hz: int,
    manifest: MashupProjectManifest | None = None,
    beat_grid: BeatGrid | None = None,
    phrases: Sequence[PhraseSegment] | None = None,
    cue_markers: Sequence[CueMarker] | None = None,
) -> Path:
    """Export a Pioneer Rekordbox XML sidecar using real ``pyrekordbox.rbxml.RekordboxXml``.

    Writes track metadata, exact ``TEMPO`` beatgrid entries, and ``POSITION_MARK``
    hot cues (``Num="0".."7"``) + memory cues (``Num="-1"``) with RGB colors from
    ``manifest.cue_markers`` and/or ``PhraseSegment``s.
    """
    _validate_sample_rate(sample_rate_hz)
    if duration_seconds <= 0.0:
        raise ContractValidationError(f"duration_seconds must be > 0, got {duration_seconds}.")

    resolved_grid = beat_grid
    grid_track_id: str | None = None
    if resolved_grid is None and manifest is not None:
        for track in manifest.tracks:
            if track.beat_grid is not None:
                resolved_grid = track.beat_grid
                grid_track_id = track.track_id
                break
    elif resolved_grid is not None and manifest is not None:
        for track in manifest.tracks:
            if track.beat_grid == resolved_grid:
                grid_track_id = track.track_id
                break

    resolved_phrases: tuple[PhraseSegment, ...]
    phrase_grid = resolved_grid
    phrase_beats_per_bar = resolved_grid.beats_per_bar if resolved_grid is not None else 4
    if phrases is not None:
        resolved_phrases = tuple(phrases)
    elif manifest is not None:
        found_phrases: tuple[PhraseSegment, ...] = ()
        for track in manifest.tracks:
            if track.phrases:
                found_phrases = track.phrases
                if track.beat_grid is not None:
                    phrase_grid = track.beat_grid
                    phrase_beats_per_bar = track.beat_grid.beats_per_bar
                break
        resolved_phrases = found_phrases
    else:
        resolved_phrases = ()

    bar1_index = _first_downbeat_bar_index(phrase_grid)
    ref_clip_shift_frames = _resolve_track_clip_shift_frames(manifest, grid_track_id)

    resolved_cues: tuple[CueMarker, ...] = (
        tuple(cue_markers)
        if cue_markers is not None
        else (manifest.cue_markers if manifest is not None else ())
    )

    tempo_automation: tuple[TempoAutomationPoint, ...] = (
        manifest.tempo_automation if manifest is not None else ()
    )
    average_bpm = (
        float(metadata.bpm)
        if metadata.bpm is not None
        else (
            float(manifest.master_bpm)
            if manifest is not None
            else (float(resolved_grid.nominal_bpm) if resolved_grid is not None else 128.0)
        )
    )

    rb_xml = RekordboxXml(name="Mashup Studio", version="0.1.0", company="Mashup Studio")

    suffix = audio_path.suffix.lower()
    kind = _FORMAT_REKORDBOX_KIND.get(suffix, "Audio File")
    file_size = audio_path.stat().st_size if audio_path.is_file() else 0

    track_kwargs: dict[str, Any] = {
        "Name": metadata.title,
        "Artist": metadata.artist,
        "Album": metadata.album,
        "Kind": kind,
        "Size": file_size,
        "TotalTime": max(1, round(duration_seconds)),
        "AverageBpm": round(average_bpm, 2),
        "SampleRate": sample_rate_hz,
        "Comments": metadata.comment,
    }
    formatted_key = metadata.formatted_key()
    if formatted_key is not None:
        track_kwargs["Tonality"] = formatted_key
    if suffix == ".mp3":
        track_kwargs["BitRate"] = 320

    rb_track = rb_xml.add_track(audio_path.resolve(), **track_kwargs)

    # 1. Exact TEMPO beatgrid markers
    tempo_entries = _build_tempo_entries(
        master_bpm=average_bpm,
        tempo_automation=tempo_automation,
        beat_grid=resolved_grid,
        clip_shift_frames=ref_clip_shift_frames,
    )
    origin_sec = tempo_entries[0][0] if tempo_entries else 0.0
    for inizio, bpm_val, metro, battito in tempo_entries:
        rb_track.add_tempo(Inizio=inizio, Bpm=bpm_val, Metro=metro, Battito=battito)

    # 2. POSITION_MARK entries from CueMarkers (hot cues Num=0..7, loops Type="4", memory Num=-1)
    next_hot_cue = 0
    recorded_cue_times: list[tuple[float, str]] = []

    for cue in sorted(resolved_cues, key=lambda c: c.position_beats):
        start_sec = round(
            _beats_to_seconds(
                cue.position_beats,
                master_bpm=average_bpm,
                tempo_automation=tempo_automation,
                origin_seconds=origin_sec,
            ),
            3,
        )
        is_loop = cue.kind is CueKind.LOOP or cue.loop_length_beats is not None
        if is_loop and cue.loop_length_beats is not None:
            mark_type = "loop"
            end_sec: float | None = round(
                _beats_to_seconds(
                    cue.position_beats + cue.loop_length_beats,
                    master_bpm=average_bpm,
                    tempo_automation=tempo_automation,
                    origin_seconds=origin_sec,
                ),
                3,
            )
        else:
            mark_type = "cue"
            end_sec = None

        if cue.kind is CueKind.PHRASE:
            num = -1
        elif next_hot_cue < _MAX_REKORDBOX_HOT_CUES:
            num = next_hot_cue
            next_hot_cue += 1
        else:
            num = -1

        if end_sec is not None:
            mark = rb_track.add_mark(
                Name=cue.label,
                Type=mark_type,
                Start=start_sec,
                End=end_sec,
                Num=num,
            )
        else:
            mark = rb_track.add_mark(
                Name=cue.label,
                Type=mark_type,
                Start=start_sec,
                Num=num,
            )
        _set_mark_rgb(mark, cue.color_hex)
        recorded_cue_times.append((start_sec, cue.label.strip().lower()))

    # 3. POSITION_MARK entries from PhraseSegments (memory cues Num=-1 + hot cues Num=0..7)
    for phrase in resolved_phrases:
        display_name, color_hex = _PHRASE_DISPLAY_DEFAULTS.get(
            phrase.label,
            (phrase.label.value.replace("_", " ").title(), "#38BDF8"),
        )
        rel_bars = phrase.start_bar - bar1_index
        if rel_bars >= 0:
            start_beats = float(rel_bars * phrase_beats_per_bar)
            start_sec = round(
                _beats_to_seconds(
                    start_beats,
                    master_bpm=average_bpm,
                    tempo_automation=tempo_automation,
                    origin_seconds=origin_sec,
                ),
                3,
            )
        else:
            pickup_shift_sec = float(-rel_bars * phrase_beats_per_bar) * (60.0 / average_bpm)
            start_sec = round(max(0.0, origin_sec - pickup_shift_sec), 3)
        norm_name = display_name.lower()

        already_present = any(
            abs(ts - start_sec) <= 0.05 and lbl == norm_name for ts, lbl in recorded_cue_times
        )
        if already_present:
            continue

        # Always add a Rekordbox memory cue (Num=-1) for structural phrase navigation
        mem_mark = rb_track.add_mark(
            Name=display_name,
            Type="cue",
            Start=start_sec,
            Num=-1,
        )
        _set_mark_rgb(mem_mark, color_hex)

        # Also assign a performance hot cue pad (Num=0..7) if slots remain
        if next_hot_cue < _MAX_REKORDBOX_HOT_CUES:
            hot_mark = rb_track.add_mark(
                Name=display_name,
                Type="cue",
                Start=start_sec,
                Num=next_hot_cue,
            )
            _set_mark_rgb(hot_mark, color_hex)
            next_hot_cue += 1

        recorded_cue_times.append((start_sec, norm_name))

    xml_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_xml = xml_path.with_name(f".{xml_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.xml")
    try:
        rb_xml.save(tmp_xml)
        os.replace(tmp_xml, xml_path)
    except Exception as err:
        tmp_xml.unlink(missing_ok=True)
        raise AudioProcessingError(f"Failed to save Rekordbox XML to {xml_path}: {err}") from err

    return xml_path


# ---------------------------------------------------------------------------
# High-Level Offline Mashup Export Orchestrator
# ---------------------------------------------------------------------------


def _default_rekordbox_xml_path(output_path: Path) -> Path:
    """Resolve default Rekordbox XML sidecar path, stripping ``.stem.mp4``/``.stem.m4a``."""
    name = output_path.name
    lower_name = name.lower()
    for compound_suffix in (".stem.mp4", ".stem.m4a"):
        if lower_name.endswith(compound_suffix) and len(name) > len(compound_suffix):
            return output_path.with_name(f"{name[: -len(compound_suffix)]}.xml")
    return output_path.with_suffix(".xml")


def _scale_stem_for_mastering(
    stem: NDArray[np.float32],
    *,
    sample_rate_hz: int,
    applied_linear_gain_db: float,
    ceiling_dbtp: float,
    lookahead_ms: float = 5.0,
    release_ms: float = 80.0,
    oversample_factor: int = 4,
) -> NDArray[np.float32]:
    """Apply matching constant linear mastering gain + smooth true-peak limiting to a stem."""
    linear_gain = float(10.0 ** (applied_linear_gain_db / 20.0))
    scaled = np.ascontiguousarray(stem.astype(np.float64) * linear_gain, dtype=np.float32)
    try:
        mastering_mod = importlib.import_module("mashup_studio.mastering")
        limiter_fn = getattr(mastering_mod, "apply_true_peak_limiter", None)
    except ModuleNotFoundError:
        limiter_fn = None

    if callable(limiter_fn):
        limited, _reduction_db = limiter_fn(
            scaled,
            sample_rate_hz,
            ceiling_dbtp=ceiling_dbtp,
            lookahead_ms=lookahead_ms,
            release_ms=release_ms,
            oversample_factor=oversample_factor,
        )
        return np.ascontiguousarray(limited, dtype=np.float32)

    ceiling_linear = float(10.0 ** (ceiling_dbtp / 20.0))
    peak = float(np.max(np.abs(scaled))) if scaled.size > 0 else 0.0
    if peak > ceiling_linear and peak > 0.0:
        scaled = np.ascontiguousarray(
            scaled.astype(np.float64) * (ceiling_linear / peak),
            dtype=np.float32,
        )
    return scaled


def _read_verified_stem_tags(
    output_path: Path,
    *,
    require_valid_container: bool,
) -> dict[str, str]:
    """Read actual metadata tags from a written ``.stem`` MP4/M4A container (never fabricated)."""
    try:
        module = importlib.import_module("mashup_studio.stem_mux")
    except ModuleNotFoundError as err:
        if require_valid_container:
            raise AudioProcessingError(
                "Module 'mashup_studio.stem_mux' is required to verify .stem container tags."
            ) from err
        return {}
    reader = getattr(module, "read_stem_container_tags", None)
    if reader is None:
        if require_valid_container:
            raise AudioProcessingError(
                "Module 'mashup_studio.stem_mux' does not export 'read_stem_container_tags'."
            )
        return {}
    try:
        parsed = reader(output_path)
    except AudioProcessingError:
        if require_valid_container:
            raise
        return {}
    return {str(k): str(v) for k, v in parsed.items()}


def _extract_four_stems(
    stems: Mapping[StemKind, NDArray[np.float32]] | None,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    if stems is None:
        raise AudioProcessingError(
            "Exporting .stem.mp4 / .stem.m4a requires a 4-stem mapping "
            "(StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS)."
        )
    drums_raw = stems.get(StemKind.DRUMS)
    bass_raw = stems.get(StemKind.BASS)
    other_raw = stems.get(StemKind.OTHER)
    vocals_raw = stems.get(StemKind.VOCALS)
    if vocals_raw is None:
        vocals_raw = stems.get(StemKind.LEAD_VOCALS)

    missing = [
        label
        for label, arr in (
            ("DRUMS", drums_raw),
            ("BASS", bass_raw),
            ("OTHER", other_raw),
            ("VOCALS", vocals_raw),
        )
        if arr is None
    ]
    if missing:
        raise AudioProcessingError(
            f"Missing required stems for Native Instruments .stem muxing: {', '.join(missing)}."
        )
    assert drums_raw is not None
    assert bass_raw is not None
    assert other_raw is not None
    assert vocals_raw is not None
    return (
        _normalize_audio_array(drums_raw, name="drums", force_stereo=True),
        _normalize_audio_array(bass_raw, name="bass", force_stereo=True),
        _normalize_audio_array(other_raw, name="other", force_stereo=True),
        _normalize_audio_array(vocals_raw, name="vocals", force_stereo=True),
    )


def export_mashup(
    audio: NDArray[np.float32],
    request: ExportRequest,
    *,
    manifest: MashupProjectManifest | None = None,
    stems: Mapping[StemKind, NDArray[np.float32]] | None = None,
    phrases: Sequence[PhraseSegment] | None = None,
    beat_grid: BeatGrid | None = None,
    masterer: LoudnessMasterer | None = None,
    stem_muxer: StemContainerMuxer | None = None,
    ffmpeg_bin: str | None = None,
) -> ExportResult:
    """Orchestrate mastering, multi-format audio encoding, tagging, and Rekordbox XML.

    Resolves default :class:`LoudnessMasterer` (``mashup_studio.mastering.PyloudnormMasterer``)
    and :class:`StemContainerMuxer` (``mashup_studio.stem_mux.FfmpegStemMuxer``) dynamically
    when callers omit explicit instances.
    """
    audio_stereo = _normalize_audio_array(audio, name="audio", force_stereo=True)
    sr = request.sample_rate_hz
    _validate_sample_rate(sr)

    mastering_report: MasteringReport | None = None
    output_audio = audio_stereo
    if request.mastering is not None:
        resolved_masterer = masterer if masterer is not None else _resolve_default_masterer()
        output_audio, mastering_report = resolved_masterer.master_two_pass(
            audio_stereo,
            sr,
            config=request.mastering,
        )
        output_audio = _normalize_audio_array(
            output_audio,
            name="mastered_audio",
            force_stereo=True,
        )

    duration_seconds = float(output_audio.shape[0]) / float(sr)

    fmt = request.audio_format
    tags_written: dict[str, str]
    if fmt is ExportAudioFormat.WAV_24:
        export_wav_24(output_audio, request.output_path, sr, request.metadata)
        tags_written = read_wav_metadata(request.output_path)
    elif fmt is ExportAudioFormat.FLAC_24:
        export_flac_24(output_audio, request.output_path, sr, request.metadata)
        tags_written = read_flac_vorbis_comments(request.output_path)
    elif fmt is ExportAudioFormat.MP3_320_CBR:
        export_mp3_320_cbr(
            output_audio,
            request.output_path,
            sr,
            request.metadata,
            ffmpeg_bin=ffmpeg_bin,
        )
        tags_written = read_id3v2_tags(request.output_path)
    elif fmt in (ExportAudioFormat.STEM_MP4, ExportAudioFormat.STEM_M4A):
        drums, bass, other, vocals = _extract_four_stems(stems)
        if (
            request.mastering is not None
            and mastering_report is not None
            and not mastering_report.gate_floor_bypassed
        ):
            gain_db = mastering_report.applied_linear_gain_db
            ceiling_dbtp = request.mastering.true_peak_ceiling_dbtp
            lookahead_ms = request.mastering.lookahead_ms
            release_ms = request.mastering.release_ms
            oversample_factor = request.mastering.oversample_factor
            drums = _scale_stem_for_mastering(
                drums,
                sample_rate_hz=sr,
                applied_linear_gain_db=gain_db,
                ceiling_dbtp=ceiling_dbtp,
                lookahead_ms=lookahead_ms,
                release_ms=release_ms,
                oversample_factor=oversample_factor,
            )
            bass = _scale_stem_for_mastering(
                bass,
                sample_rate_hz=sr,
                applied_linear_gain_db=gain_db,
                ceiling_dbtp=ceiling_dbtp,
                lookahead_ms=lookahead_ms,
                release_ms=release_ms,
                oversample_factor=oversample_factor,
            )
            other = _scale_stem_for_mastering(
                other,
                sample_rate_hz=sr,
                applied_linear_gain_db=gain_db,
                ceiling_dbtp=ceiling_dbtp,
                lookahead_ms=lookahead_ms,
                release_ms=release_ms,
                oversample_factor=oversample_factor,
            )
            vocals = _scale_stem_for_mastering(
                vocals,
                sample_rate_hz=sr,
                applied_linear_gain_db=gain_db,
                ceiling_dbtp=ceiling_dbtp,
                lookahead_ms=lookahead_ms,
                release_ms=release_ms,
                oversample_factor=oversample_factor,
            )
        resolved_muxer = stem_muxer if stem_muxer is not None else _resolve_default_stem_muxer()
        stem_req = StemMuxRequest(
            output_path=request.output_path,
            sample_rate_hz=sr,
            codec=request.stem_codec,
            aac_bitrate_kbps=request.aac_bitrate_kbps,
            title=request.metadata.title,
            artist=request.metadata.artist,
            bpm=request.metadata.bpm,
            key_text=request.metadata.formatted_key() or "",
        )
        resolved_muxer.mux_stems(
            master=output_audio,
            drums=drums,
            bass=bass,
            other=other,
            vocals=vocals,
            request=stem_req,
        )
        tags_written = _read_verified_stem_tags(
            request.output_path,
            require_valid_container=(stem_muxer is None),
        )
    else:
        raise AudioProcessingError(f"Unsupported export format: {fmt!r}")

    rekordbox_xml_path: Path | None = None
    if request.export_rekordbox_xml:
        xml_target = (
            request.rekordbox_xml_path
            if request.rekordbox_xml_path is not None
            else _default_rekordbox_xml_path(request.output_path)
        )
        rekordbox_xml_path = export_rekordbox_xml(
            xml_target,
            audio_path=request.output_path,
            metadata=request.metadata,
            duration_seconds=duration_seconds,
            sample_rate_hz=sr,
            manifest=manifest,
            beat_grid=beat_grid,
            phrases=phrases,
        )

    return ExportResult(
        output_path=request.output_path,
        audio_format=fmt,
        sample_rate_hz=sr,
        duration_seconds=duration_seconds,
        mastering_report=mastering_report,
        rekordbox_xml_path=rekordbox_xml_path,
        tags_written=MappingProxyType(tags_written),
    )


__all__ = [
    "ExportResult",
    "ParsedId3v2Tag",
    "build_id3v2_tag",
    "export_flac_24",
    "export_mashup",
    "export_mp3_320_cbr",
    "export_rekordbox_xml",
    "export_wav_24",
    "parse_id3v2_tag",
    "read_flac_vorbis_comments",
    "read_id3v2_tags",
    "read_wav_metadata",
    "strip_id3v2_tag",
    "write_flac_vorbis_comments",
    "write_mp3_id3v2_tags",
    "write_wav_metadata",
]
