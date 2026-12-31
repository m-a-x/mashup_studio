"""Zero-mock end-to-end tests for Track-B exporters, metadata taggers, Rekordbox XML, & Export UI.

Verifies:
- Pure-Python ID3v2.3 (UTF-16LE + BOM, big-endian uint32 sizes) vs ID3v2.4 (UTF-8,
  28-bit synchsafe sizes) binary differences, round-trip parsing, & idempotent re-tagging
  with ZERO ``mutagen`` dependency.
- 24-bit WAV (``PCM_24`` + RIFF ``LIST/INFO`` + RIFF ``id3 ``) sample & metadata round-trip
  verified by both pure-Python readers and real ``ffprobe``.
- 24-bit FLAC (``PCM_24`` + ``METADATA_BLOCK_VORBIS_COMMENT``) sample & metadata round-trip
  verified by both pure-Python readers and real ``ffprobe``.
- 320 kbps strict CBR MP3 (LGPL ``ffmpeg`` + ``libmp3lame`` ``-write_xing 0``) for BOTH
  ID3v2.3 and ID3v2.4 verified by pure-Python readers and real ``ffprobe``.
- Real ``pyrekordbox.rbxml.RekordboxXml`` round-trip verifying track attributes, ``TEMPO``
  beatgrid entries (constant, automated, and variable-tempo), and ``POSITION_MARK`` hot cues,
  memory cues, loop cues, and RGB colors.
- High-level :func:`export_mashup` orchestration and headless PySide6 ``ExportMashupDialog`` /
  ``MashupMainWindow.create_export_dialog()`` integration.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile
from pyrekordbox.rbxml import RekordboxXml
from PySide6 import QtGui, QtWidgets

from mashup_studio.contracts import (
    DEFAULT_SAMPLE_RATE_HZ,
    AppDirectoryLayout,
    AudioProcessingError,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CamelotKey,
    ContractValidationError,
    CueKind,
    CueMarker,
    ExportAudioFormat,
    ExportMetadata,
    ExportRequest,
    Id3Version,
    KeyTagNotation,
    LoudnessMeasurement,
    MashupProjectManifest,
    MasteringConfig,
    MasteringPreset,
    MasteringReport,
    PhraseLabel,
    PhraseSegment,
    SourceTrackRef,
    StemClip,
    StemKind,
    StemMuxCodec,
    StemMuxRequest,
    TempoAutomationPoint,
)
from mashup_studio.exporters import (
    ExportResult,
    build_id3v2_tag,
    export_flac_24,
    export_mashup,
    export_mp3_320_cbr,
    export_rekordbox_xml,
    export_wav_24,
    parse_id3v2_tag,
    read_flac_vorbis_comments,
    read_id3v2_tags,
    read_wav_metadata,
    write_flac_vorbis_comments,
    write_mp3_id3v2_tags,
    write_wav_metadata,
)
from mashup_studio.gui_main import ExportMashupDialog, MashupMainWindow
from mashup_studio.mixer import MashupMixer
from mashup_studio.stem_mux import read_ni_stem_metadata
from mashup_studio.timeline_wgpu import create_wgpu_device

if TYPE_CHECKING:
    from collections.abc import Generator

    import wgpu
    from numpy.typing import NDArray

SR = DEFAULT_SAMPLE_RATE_HZ


# ---------------------------------------------------------------------------
# Helpers & Real Protocol Implementations (Zero Mocks)
# ---------------------------------------------------------------------------


def _synth_stereo_audio(
    duration_seconds: float = 1.5,
    sample_rate_hz: int = SR,
    *,
    amplitude: float = 0.45,
) -> NDArray[np.float32]:
    frames = round(duration_seconds * sample_rate_hz)
    t = np.arange(frames, dtype=np.float64) / float(sample_rate_hz)
    left = amplitude * (
        0.65 * np.sin(2.0 * math.pi * 440.0 * t) + 0.35 * np.sin(2.0 * math.pi * 880.0 * t)
    )
    right = amplitude * (
        0.65 * np.sin(2.0 * math.pi * 554.37 * t) + 0.35 * np.sin(2.0 * math.pi * 1108.73 * t)
    )
    return np.ascontiguousarray(np.stack([left, right], axis=1), dtype=np.float32)


def _ffprobe_json(path: Path) -> dict[str, object]:
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None, "ffprobe must be available in the Pixi environment"
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert isinstance(data, dict)
    return data


def _extract_tags_ci(ffprobe_data: dict[str, object]) -> dict[str, str]:
    fmt = ffprobe_data.get("format")
    assert isinstance(fmt, dict)
    raw_tags = fmt.get("tags", {})
    assert isinstance(raw_tags, dict)
    return {str(k).lower(): str(v) for k, v in raw_tags.items()}


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_manifest_with_cues_and_phrases() -> MashupProjectManifest:
    total_frames = SR * 32
    beat_frames = (60.0 / 128.0) * float(SR)
    beats: list[BeatMarker] = []
    idx = 0
    while True:
        frame = round(idx * beat_frames)
        if frame >= total_frames:
            break
        beats.append(
            BeatMarker(
                time_seconds=frame / float(SR),
                sample_frame=frame,
                beat_in_bar=(idx % 4) + 1,
                bar_index=idx // 4,
                is_downbeat=(idx % 4) == 0,
                confidence=0.97,
            )
        )
        idx += 1

    grid = BeatGrid(
        sample_rate_hz=SR,
        total_frames=total_frames,
        nominal_bpm=128.0,
        beats=tuple(beats),
        beats_per_bar=4,
        first_downbeat_frame=0,
        range_preset=BpmRangePreset.BPM_70_140,
    )
    phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.0,
            end_seconds=7.5,
            start_frame=0,
            end_frame=round(7.5 * SR),
            start_bar=0,
            end_bar=4,
        ),
        PhraseSegment(
            label=PhraseLabel.VERSE,
            start_seconds=7.5,
            end_seconds=15.0,
            start_frame=round(7.5 * SR),
            end_frame=round(15.0 * SR),
            start_bar=4,
            end_bar=8,
        ),
        PhraseSegment(
            label=PhraseLabel.CHORUS,
            start_seconds=15.0,
            end_seconds=22.5,
            start_frame=round(15.0 * SR),
            end_frame=round(22.5 * SR),
            start_bar=8,
            end_bar=12,
        ),
        PhraseSegment(
            label=PhraseLabel.OUTRO,
            start_seconds=22.5,
            end_seconds=32.0,
            start_frame=round(22.5 * SR),
            end_frame=total_frames,
            start_bar=12,
            end_bar=16,
        ),
    )
    track = SourceTrackRef(
        track_id="trk-main",
        audio_sha256=_sha("trk-main-audio"),
        original_filename="Midnight_Drop_128.wav",
        duration_frames=total_frames,
        sample_rate_hz=SR,
        channels=2,
        beat_grid=grid,
        phrases=phrases,
    )
    clip = StemClip(
        clip_id="clip-main",
        track_id="trk-main",
        stem_kind=StemKind.FULL_MIX,
        source_out_frame=total_frames,
    )
    cues = (
        CueMarker(
            cue_id="cue-intro",
            label="Intro",
            position_beats=0.0,
            kind=CueKind.HOT_CUE,
            color_hex="#22C55E",
        ),
        CueMarker(
            cue_id="cue-vocal",
            label="Vocal In",
            position_beats=16.0,
            kind=CueKind.VOCAL_IN,
            color_hex="#38BDF8",
        ),
        CueMarker(
            cue_id="cue-drop",
            label="Chorus Drop",
            position_beats=32.0,
            kind=CueKind.CHORUS_DROP,
            color_hex="#F97316",
        ),
        CueMarker(
            cue_id="cue-loop",
            label="Breakdown Loop",
            position_beats=48.0,
            kind=CueKind.LOOP,
            color_hex="#A855F7",
            loop_length_beats=16.0,
        ),
        CueMarker(
            cue_id="cue-outro",
            label="Outro",
            position_beats=64.0,
            kind=CueKind.PHRASE,
            color_hex="#EC4899",
        ),
    )
    return MashupProjectManifest(
        project_id="proj-export-test",
        title="Midnight Skyline Mashup",
        sample_rate_hz=SR,
        master_bpm=128.0,
        master_key=CamelotKey.parse("8A"),
        tempo_automation=(
            TempoAutomationPoint(position_beats=0.0, bpm=128.0),
            TempoAutomationPoint(position_beats=16.0, bpm=132.0),
        ),
        tracks=(track,),
        clips=(clip,),
        cue_markers=cues,
    )


class _SimpleGainMasterer:
    """Deterministic LoudnessMasterer implementation for cross-worktree orchestrator tests."""

    def measure_loudness(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
    ) -> LoudnessMeasurement:
        del sample_rate_hz
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        peak_db = 20.0 * math.log10(peak) if peak > 1e-12 else -math.inf
        lufs = max(-69.0, 20.0 * math.log10(rms)) if rms > 1e-12 else -math.inf
        return LoudnessMeasurement(
            integrated_lufs=lufs,
            loudness_range_lu=2.0,
            sample_peak_dbfs=peak_db,
            true_peak_dbtp=peak_db,
            is_below_gate_floor=(lufs == -math.inf),
        )

    def match_import_gain(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        target_lufs: float = -16.0,
    ) -> tuple[NDArray[np.float32], float, LoudnessMeasurement]:
        in_m = self.measure_loudness(audio, sample_rate_hz)
        gain_db = target_lufs - in_m.integrated_lufs
        scaled = np.clip(audio * (10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)
        return scaled, gain_db, self.measure_loudness(scaled, sample_rate_hz)

    def master_two_pass(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        config: MasteringConfig | None = None,
    ) -> tuple[NDArray[np.float32], MasteringReport]:
        cfg = config if config is not None else MasteringConfig()
        in_m = self.measure_loudness(audio, sample_rate_hz)
        gain_db = cfg.target_lufs - in_m.integrated_lufs
        linear_gain = 10.0 ** (gain_db / 20.0)
        ceiling = 10.0 ** (cfg.true_peak_ceiling_dbtp / 20.0)
        gained = audio.astype(np.float64) * linear_gain
        peak_after_gain = float(np.max(np.abs(gained)))
        reduction_db = 0.0
        if peak_after_gain > ceiling:
            reduction_db = 20.0 * math.log10(peak_after_gain / ceiling)
            gained = np.clip(gained, -ceiling, ceiling)
        out_audio = np.ascontiguousarray(gained, dtype=np.float32)
        out_m = self.measure_loudness(out_audio, sample_rate_hz)
        return out_audio, MasteringReport(
            input_measurement=in_m,
            output_measurement=out_m,
            applied_linear_gain_db=gain_db,
            max_limiter_reduction_db=reduction_db,
            gate_floor_bypassed=False,
        )


class _RecordingStemMuxer:
    """Protocol-conforming StemContainerMuxer writing a marker payload for orchestrator tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[StemMuxRequest, tuple[int, ...]]] = []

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
        shapes = (
            master.shape[0],
            drums.shape[0],
            bass.shape[0],
            other.shape[0],
            vocals.shape[0],
        )
        self.calls.append((request, shapes))
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        request.output_path.write_bytes(b"ftypmp42stem-container-placeholder")
        return request.output_path


class _TmpDirectoryProvider:
    def __init__(self, root: Path) -> None:
        self._root = root

    def resolve(self) -> AppDirectoryLayout:
        return AppDirectoryLayout(
            data_dir=self._root / "data",
            cache_dir=self._root / "cache",
            config_dir=self._root / "config",
        )


@pytest.fixture(scope="module")
def qt_app() -> QtWidgets.QApplication:
    existing = QtWidgets.QApplication.instance()
    if isinstance(existing, QtWidgets.QApplication):
        return existing
    return QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def wgpu_device() -> tuple[wgpu.GPUAdapter, wgpu.GPUDevice]:
    return create_wgpu_device()


@pytest.fixture
def main_window(
    qt_app: QtWidgets.QApplication,
    wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
    tmp_path: Path,
) -> Generator[MashupMainWindow]:
    adapter, device = wgpu_device
    provider = _TmpDirectoryProvider(tmp_path)
    manifest = _make_manifest_with_cues_and_phrases()
    win = MashupMainWindow(
        manifest=manifest,
        directory_provider=provider,
        no_audio=True,
        device=device,
        adapter=adapter,
    )
    win.show()
    qt_app.processEvents()
    try:
        yield win
    finally:
        win.dispose()
        win.close()
        qt_app.processEvents()


# ---------------------------------------------------------------------------
# 1. Pure-Python ID3v2.3 vs ID3v2.4 Binary Format & Zero-Mutagen Tests
# ---------------------------------------------------------------------------


class TestPurePythonId3v2:
    def test_zero_mutagen_imported(self) -> None:
        assert "mutagen" not in sys.modules

    def test_id3v2_3_vs_id3v2_4_binary_encoding_and_frame_size_differences(self) -> None:
        long_comment = "Club ready phrase-locked master — " + ("A" * 160)
        base_kwargs = {
            "title": "Nuit Électrique (Mashup)",
            "artist": "DJ Track-B",
            "album": "Midnight Sessions",
            "bpm": 126.5,
            "camelot_key": CamelotKey.parse("11A"),
            "key_notation": KeyTagNotation.CAMELOT,
            "comment": long_comment,
        }
        meta_23 = ExportMetadata(
            title=str(base_kwargs["title"]),
            artist=str(base_kwargs["artist"]),
            album=str(base_kwargs["album"]),
            bpm=126.5,
            camelot_key=CamelotKey.parse("11A"),
            key_notation=KeyTagNotation.CAMELOT,
            comment=long_comment,
            id3_version=Id3Version.ID3V2_3,
        )
        meta_24 = ExportMetadata(
            title=str(base_kwargs["title"]),
            artist=str(base_kwargs["artist"]),
            album=str(base_kwargs["album"]),
            bpm=126.5,
            camelot_key=CamelotKey.parse("11A"),
            key_notation=KeyTagNotation.CAMELOT,
            comment=long_comment,
            id3_version=Id3Version.ID3V2_4,
        )

        tag_23 = build_id3v2_tag(meta_23)
        tag_24 = build_id3v2_tag(meta_24)

        # Header major version bytes MUST differ (\x03 vs \x04)
        assert tag_23[:6] == b"ID3\x03\x00\x00"
        assert tag_24[:6] == b"ID3\x04\x00\x00"

        # Inspect raw COMM frame header in both tags (payload > 128 B proves uint32 vs synchsafe!)
        comm_idx_23 = tag_23.index(b"COMM")
        comm_size_raw_23 = tag_23[comm_idx_23 + 4 : comm_idx_23 + 8]
        comm_payload_len_23 = struct.unpack(">I", comm_size_raw_23)[0]
        assert comm_payload_len_23 > 256
        # Verify raw bytes match big-endian uint32 and UTF-16LE BOM encoding byte (\x01)
        assert comm_size_raw_23 == struct.pack(">I", comm_payload_len_23)
        assert tag_23[comm_idx_23 + 10] == 0x01
        assert tag_23[comm_idx_23 + 11 : comm_idx_23 + 16] == b"eng\xff\xfe"

        comm_idx_24 = tag_24.index(b"COMM")
        comm_size_raw_24 = tag_24[comm_idx_24 + 4 : comm_idx_24 + 8]
        # Synchsafe bytes MUST all have MSB == 0 and differ from plain uint32 for size >= 128
        assert all((b & 0x80) == 0 for b in comm_size_raw_24)
        comm_payload_len_24 = (
            (comm_size_raw_24[0] << 21)
            | (comm_size_raw_24[1] << 14)
            | (comm_size_raw_24[2] << 7)
            | comm_size_raw_24[3]
        )
        assert comm_payload_len_24 > 128
        assert comm_size_raw_24 != struct.pack(">I", comm_payload_len_24)
        assert tag_24[comm_idx_24 + 10] == 0x03

        # Parse both tags back cleanly
        parsed_23 = parse_id3v2_tag(tag_23)
        parsed_24 = parse_id3v2_tag(tag_24)
        assert parsed_23.major_version == 3
        assert parsed_24.major_version == 4
        assert parsed_23.frame_encodings["TIT2"] == 0x01
        assert parsed_24.frame_encodings["TIT2"] == 0x03

        for parsed in (parsed_23, parsed_24):
            assert parsed.frames["TIT2"] == "Nuit Électrique (Mashup)"
            assert parsed.frames["TPE1"] == "DJ Track-B"
            assert parsed.frames["TALB"] == "Midnight Sessions"
            assert parsed.frames["TBPM"] == "126.5"
            assert parsed.frames["TKEY"] == "11A"
            assert parsed.frames["COMM"] == long_comment
            assert parsed.frames["TXXX:CAMELOT_KEY"] == "11A"
            assert parsed.frames["TXXX:OPEN_KEY"] == "4m"
            assert parsed.frames["TXXX:KEY_NOTATION"] == "camelot"

    def test_key_notations_and_idempotent_mp3_retagging(self, tmp_path: Path) -> None:
        fake_mpeg = b"\xff\xfb\xe0\x00" + (b"\x55" * 2048)
        mp3_file = tmp_path / "retag.mp3"
        mp3_file.write_bytes(fake_mpeg)

        m1 = ExportMetadata(
            title="Pass One",
            artist="DJ A",
            bpm=128.0,
            camelot_key=CamelotKey.parse("11A"),
            key_notation=KeyTagNotation.STANDARD,
            id3_version=Id3Version.ID3V2_3,
        )
        t1 = write_mp3_id3v2_tags(mp3_file, m1)
        assert t1["TKEY"] == "F#m"
        assert t1["TBPM"] == "128"

        # Retag with ID3v2.4 and Open Key -> must strip prior tag cleanly!
        m2 = ExportMetadata(
            title="Pass Two",
            artist="DJ B",
            bpm=130.25,
            camelot_key=CamelotKey.parse("11A"),
            key_notation=KeyTagNotation.OPEN_KEY,
            id3_version=Id3Version.ID3V2_4,
        )
        t2 = write_mp3_id3v2_tags(mp3_file, m2)
        bytes_after_m2 = mp3_file.read_bytes()
        # Writing the exact same tag a second time must be byte-for-byte identical
        write_mp3_id3v2_tags(mp3_file, m2)
        assert mp3_file.read_bytes() == bytes_after_m2
        assert bytes_after_m2.endswith(fake_mpeg)
        assert bytes_after_m2.count(b"ID3") == 1
        assert t2["TIT2"] == "Pass Two"
        assert t2["TBPM"] == "130.25"
        assert t2["TKEY"] == "4m"
        assert t2["TXXX:CAMELOT_KEY"] == "11A"


# ---------------------------------------------------------------------------
# 2. 24-bit WAV, 24-bit FLAC, & 320 kbps CBR MP3 Real Round-Trip Tests
# ---------------------------------------------------------------------------


class TestAudioExportersRoundTrip:
    @pytest.mark.parametrize("id3_ver", [Id3Version.ID3V2_3, Id3Version.ID3V2_4])
    def test_wav_24_round_trip_samples_riff_info_id3_and_ffprobe(
        self,
        tmp_path: Path,
        id3_ver: Id3Version,
    ) -> None:
        audio = _synth_stereo_audio(duration_seconds=1.2, sample_rate_hz=SR)
        wav_path = tmp_path / f"master_{id3_ver.value}.wav"
        # Odd-length strings intentionally exercise RIFF even-byte word alignment
        meta = ExportMetadata(
            title="Club Drop One",
            artist="DJ Nova",
            album="Set A",
            bpm=128.0,
            camelot_key=CamelotKey.parse("8A"),
            key_notation=KeyTagNotation.CAMELOT,
            comment="Odd len!",
            id3_version=id3_ver,
        )

        out = export_wav_24(audio, wav_path, SR, meta)
        assert out == wav_path
        assert wav_path.is_file()

        # Verify exact RIFF outer size header
        raw = wav_path.read_bytes()
        assert raw[:4] == b"RIFF"
        assert raw[8:12] == b"WAVE"
        declared_riff_size = struct.unpack("<I", raw[4:8])[0]
        assert declared_riff_size == len(raw) - 8

        # Verify 24-bit PCM samples via soundfile
        info = soundfile.info(wav_path)
        assert info.format == "WAV"
        assert info.subtype == "PCM_24"
        assert info.samplerate == SR
        assert info.channels == 2
        decoded, decoded_sr = soundfile.read(wav_path, dtype="float32")
        assert decoded_sr == SR
        assert decoded.shape == audio.shape
        assert float(np.max(np.abs(decoded - audio))) < 1e-6

        # Verify pure-Python RIFF LIST/INFO + id3 chunk reader
        tags = read_wav_metadata(wav_path)
        assert tags["INAM"] == "Club Drop One"
        assert tags["IART"] == "DJ Nova"
        assert tags["IPRD"] == "Set A"
        assert tags["ICMT"] == "Odd len!"
        assert tags["TIT2"] == "Club Drop One"
        assert tags["TPE1"] == "DJ Nova"
        assert tags["TBPM"] == "128"
        assert tags["TKEY"] == "8A"
        assert tags["TXXX:CAMELOT_KEY"] == "8A"
        assert tags["TXXX:OPEN_KEY"] == "1m"

        # Verify real ffprobe sees 24-bit PCM and embedded metadata
        probe = _ffprobe_json(wav_path)
        streams = probe["streams"]
        assert isinstance(streams, list)
        assert len(streams) == 1
        assert streams[0]["codec_name"] == "pcm_s24le"
        assert int(streams[0]["sample_rate"]) == SR
        probe_tags = _extract_tags_ci(probe)
        assert probe_tags.get("title") == "Club Drop One"
        assert probe_tags.get("artist") == "DJ Nova"
        assert probe_tags.get("tbpm") == "128"
        assert probe_tags.get("tkey") == "8A"

        # Idempotent re-tagging must preserve samples and avoid duplicating chunks
        meta_updated = ExportMetadata(
            title="Club Drop Revised",
            artist="DJ Nova",
            bpm=130.0,
            camelot_key=CamelotKey.parse("9A"),
            id3_version=id3_ver,
        )
        updated_tags = write_wav_metadata(wav_path, meta_updated)
        assert updated_tags["INAM"] == "Club Drop Revised"
        assert updated_tags["TBPM"] == "130"
        assert updated_tags["TKEY"] == "9A"
        decoded_again, _ = soundfile.read(wav_path, dtype="float32")
        assert np.array_equal(decoded_again, decoded)

    def test_flac_24_round_trip_samples_vorbis_comments_and_ffprobe(self, tmp_path: Path) -> None:
        audio = _synth_stereo_audio(duration_seconds=1.2, sample_rate_hz=SR)
        flac_path = tmp_path / "master_24bit.flac"
        meta = ExportMetadata(
            title="Lossless Club Anthem",
            artist="Mashup Crew",
            album="Warehouse Vol. 2",
            bpm=124.75,
            camelot_key=CamelotKey.parse("11A"),
            key_notation=KeyTagNotation.STANDARD,
            comment="BS.1770-4 Mastered",
        )

        out = export_flac_24(audio, flac_path, SR, meta)
        assert out == flac_path
        assert flac_path.is_file()
        assert flac_path.read_bytes()[:4] == b"fLaC"

        # Verify 24-bit lossless audio samples via soundfile
        info = soundfile.info(flac_path)
        assert info.format == "FLAC"
        assert info.subtype == "PCM_24"
        assert info.samplerate == SR
        assert info.channels == 2
        decoded, decoded_sr = soundfile.read(flac_path, dtype="float32")
        assert decoded_sr == SR
        assert decoded.shape == audio.shape
        assert float(np.max(np.abs(decoded - audio))) < 1e-6

        # Pure-Python Vorbis comment reader
        comments = read_flac_vorbis_comments(flac_path)
        assert comments["TITLE"] == "Lossless Club Anthem"
        assert comments["ARTIST"] == "Mashup Crew"
        assert comments["ALBUM"] == "Warehouse Vol. 2"
        assert comments["BPM"] == "124.75"
        assert comments["INITIALKEY"] == "F#m"
        assert comments["KEY"] == "F#m"
        assert comments["CAMELOT_KEY"] == "11A"
        assert comments["OPEN_KEY"] == "4m"
        assert comments["COMMENT"] == "BS.1770-4 Mastered"

        # Real ffprobe verifies FLAC 24-bit & Vorbis comments
        probe = _ffprobe_json(flac_path)
        streams = probe["streams"]
        assert isinstance(streams, list)
        assert len(streams) == 1
        assert streams[0]["codec_name"] == "flac"
        assert int(streams[0]["bits_per_raw_sample"]) == 24
        probe_tags = _extract_tags_ci(probe)
        assert probe_tags.get("title") == "Lossless Club Anthem"
        assert probe_tags.get("artist") == "Mashup Crew"
        assert probe_tags.get("album") == "Warehouse Vol. 2"
        assert probe_tags.get("bpm") == "124.75"
        assert probe_tags.get("initialkey") == "F#m"
        assert probe_tags.get("key") == "F#m"
        assert probe_tags.get("comment") == "BS.1770-4 Mastered"

        # Re-writing Vorbis comments is idempotent and preserves lossless audio identically
        meta2 = ExportMetadata(
            title="Updated Lossless",
            artist="Mashup Crew",
            bpm=128.0,
            camelot_key=CamelotKey.parse("8A"),
        )
        updated = write_flac_vorbis_comments(flac_path, meta2)
        assert updated["TITLE"] == "Updated Lossless"
        assert updated["BPM"] == "128"
        decoded_again, _ = soundfile.read(flac_path, dtype="float32")
        assert np.array_equal(decoded_again, decoded)

    @pytest.mark.parametrize("id3_ver", [Id3Version.ID3V2_3, Id3Version.ID3V2_4])
    def test_mp3_320_cbr_round_trip_both_id3_versions_and_ffprobe(
        self,
        tmp_path: Path,
        id3_ver: Id3Version,
    ) -> None:
        audio = _synth_stereo_audio(duration_seconds=2.0, sample_rate_hz=SR)
        mp3_path = tmp_path / f"club_320k_{id3_ver.value}.mp3"
        long_note = "Pioneer CDJ-3000 CBR master — " + ("X" * 140)
        meta = ExportMetadata(
            title="Neon Horizon Mashup",
            artist="DJ Track-B",
            album="Club Edits 2026",
            bpm=128.0,
            camelot_key=CamelotKey.parse("8A"),
            key_notation=KeyTagNotation.CAMELOT,
            comment=long_note,
            id3_version=id3_ver,
        )

        out = export_mp3_320_cbr(audio, mp3_path, SR, meta)
        assert out == mp3_path
        assert mp3_path.is_file()

        # Verify exact binary ID3v2 version & encoding on disk
        parsed = parse_id3v2_tag(mp3_path)
        expected_major = 3 if id3_ver is Id3Version.ID3V2_3 else 4
        expected_enc = 0x01 if id3_ver is Id3Version.ID3V2_3 else 0x03
        assert parsed.major_version == expected_major
        assert parsed.frame_encodings["TIT2"] == expected_enc
        assert parsed.frame_encodings["TBPM"] == expected_enc
        assert parsed.frame_encodings["TKEY"] == expected_enc

        tags = read_id3v2_tags(mp3_path)
        assert tags["TIT2"] == "Neon Horizon Mashup"
        assert tags["TPE1"] == "DJ Track-B"
        assert tags["TALB"] == "Club Edits 2026"
        assert tags["TBPM"] == "128"
        assert tags["TKEY"] == "8A"
        assert tags["COMM"] == long_note
        assert tags["TXXX:CAMELOT_KEY"] == "8A"
        assert tags["TXXX:OPEN_KEY"] == "1m"

        # Verify real ffprobe confirms strict 320 kbps CBR MP3 and reads all ID3 tags
        probe = _ffprobe_json(mp3_path)
        streams = probe["streams"]
        assert isinstance(streams, list)
        assert len(streams) == 1
        stream0 = streams[0]
        assert stream0["codec_name"] == "mp3"
        assert int(stream0["sample_rate"]) == SR
        assert int(stream0["bit_rate"]) == 320_000

        # Confirm NO Xing VBR header was written (-write_xing 0)
        raw_mp3 = mp3_path.read_bytes()
        assert b"Xing" not in raw_mp3[:4096]
        assert b"Info" not in raw_mp3[parsed.tag_size + 10 : parsed.tag_size + 256]

        probe_tags = _extract_tags_ci(probe)
        assert probe_tags.get("title") == "Neon Horizon Mashup"
        assert probe_tags.get("artist") == "DJ Track-B"
        assert probe_tags.get("album") == "Club Edits 2026"
        assert probe_tags.get("tbpm") == "128"
        assert probe_tags.get("tkey") == "8A"
        assert probe_tags.get("camelot_key") == "8A"
        assert probe_tags.get("open_key") == "1m"

        # Verify decoded MP3 audio contains real signal energy
        decoded, decoded_sr = soundfile.read(mp3_path, dtype="float32")
        assert decoded_sr == SR
        assert decoded.shape[1] == 2
        assert float(np.sqrt(np.mean(decoded**2))) > 0.15


# ---------------------------------------------------------------------------
# 3. Real pyrekordbox.rbxml.RekordboxXml Round-Trip Tests
# ---------------------------------------------------------------------------


class TestRekordboxXmlExport:
    def test_rekordbox_xml_round_trip_beatgrid_cues_loops_and_rgb_colors(
        self,
        tmp_path: Path,
    ) -> None:
        manifest = _make_manifest_with_cues_and_phrases()
        wav_path = tmp_path / "midnight_skyline.wav"
        audio = _synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=SR)
        meta = ExportMetadata(
            title=manifest.title,
            artist="DJ Skyline",
            album="Club Mashups Vol. 1",
            bpm=128.0,
            camelot_key=CamelotKey.parse("8A"),
            key_notation=KeyTagNotation.CAMELOT,
            comment="Phrase-locked 128->132 BPM mashup",
        )
        export_wav_24(audio, wav_path, SR, meta)

        xml_path = tmp_path / "midnight_skyline.xml"
        written = export_rekordbox_xml(
            xml_path,
            audio_path=wav_path,
            metadata=meta,
            duration_seconds=32.0,
            sample_rate_hz=SR,
            manifest=manifest,
        )
        assert written == xml_path
        assert xml_path.is_file()

        # Reload with REAL pyrekordbox.rbxml.RekordboxXml
        reloaded = RekordboxXml(xml_path)
        tracks = reloaded.get_tracks()
        assert len(tracks) == 1
        trk = tracks[0]

        assert trk.Name == "Midnight Skyline Mashup"
        assert trk.Artist == "DJ Skyline"
        assert trk.Album == "Club Mashups Vol. 1"
        assert trk.TotalTime == 32
        assert trk.AverageBpm == pytest.approx(128.0)
        assert trk.Tonality == "8A"
        assert trk.SampleRate == pytest.approx(float(SR))
        assert trk.Comments == "Phrase-locked 128->132 BPM mashup"
        assert str(wav_path.resolve()) == str(trk.Location)

        # Verify TEMPO beatgrid entries match tempo_automation (128 BPM @ 0.0s, 132 BPM @ 7.5s)
        assert len(trk.tempos) == 2
        assert trk.tempos[0].Inizio == pytest.approx(0.0, abs=1e-3)
        assert trk.tempos[0].Bpm == pytest.approx(128.0)
        assert trk.tempos[0].Metro == "4/4"
        assert trk.tempos[0].Battito == 1

        assert trk.tempos[1].Inizio == pytest.approx(7.5, abs=1e-3)
        assert trk.tempos[1].Bpm == pytest.approx(132.0)
        assert trk.tempos[1].Metro == "4/4"
        assert trk.tempos[1].Battito == 1

        # Verify POSITION_MARK hot cues (0..7), memory cues (-1), loop (Type="4"), & RGB colors
        marks = trk.marks
        names = {m.Name for m in marks}
        assert {"Intro", "Vocal In", "Chorus Drop", "Breakdown Loop", "Outro"} <= names

        hot_cues = [m for m in marks if m.Num >= 0]
        mem_cues = [m for m in marks if m.Num == -1]
        assert len(hot_cues) >= 4
        assert all(0 <= m.Num <= 7 for m in hot_cues)
        assert len(mem_cues) >= 1

        loop_marks = [m for m in marks if m.Name == "Breakdown Loop"]
        assert len(loop_marks) == 1
        loop_m = loop_marks[0]
        assert loop_m.Type == "loop"
        assert loop_m.End is not None
        assert loop_m.End > loop_m.Start

        # Verify raw XML attributes (Type="0" / Type="4" and exact RGB colors from color_hex)
        tree = ET.parse(xml_path)
        pos_elements = tree.findall(".//POSITION_MARK")
        by_name_all: dict[str, list[dict[str, str]]] = {}
        for el in pos_elements:
            by_name_all.setdefault(el.attrib["Name"], []).append(dict(el.attrib))

        intro_el = by_name_all["Intro"][0]
        assert intro_el["Type"] == "0"
        assert (intro_el["Red"], intro_el["Green"], intro_el["Blue"]) == ("34", "197", "94")

        assert by_name_all["Vocal In"][0]["Type"] == "0"
        assert by_name_all["Chorus Drop"][0]["Type"] == "0"

        loop_el = by_name_all["Breakdown Loop"][0]
        assert loop_el["Type"] == "4"
        assert "End" in loop_el
        assert (loop_el["Red"], loop_el["Green"], loop_el["Blue"]) == ("168", "85", "247")

        # Outro cue marker is emitted as a Rekordbox memory cue (Num="-1") with exact RGB color
        outro_mem = [attrs for attrs in by_name_all["Outro"] if attrs["Num"] == "-1"]
        assert len(outro_mem) >= 1
        assert (outro_mem[0]["Red"], outro_mem[0]["Green"], outro_mem[0]["Blue"]) == (
            "236",
            "72",
            "153",
        )

    def test_rekordbox_xml_no_duplicate_chorus_drop_under_tempo_automation(
        self,
        tmp_path: Path,
    ) -> None:
        """Under 128->132 BPM tempo_automation, CueMarker & PhraseSegment deduplicate cleanly."""
        manifest = _make_manifest_with_cues_and_phrases()
        wav_path = tmp_path / "tempo_warped.wav"
        audio = _synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=SR)
        meta = ExportMetadata(
            title=manifest.title,
            artist="DJ Tempo",
            bpm=128.0,
            camelot_key=CamelotKey.parse("8A"),
        )
        export_wav_24(audio, wav_path, SR, meta)

        xml_path = tmp_path / "tempo_warped.xml"
        export_rekordbox_xml(
            xml_path,
            audio_path=wav_path,
            metadata=meta,
            duration_seconds=32.0,
            sample_rate_hz=SR,
            manifest=manifest,
        )

        reloaded = RekordboxXml(xml_path)
        tracks = reloaded.get_tracks()
        assert len(tracks) == 1
        marks = tracks[0].marks

        # Beat 0..16 @ 128 BPM = 7.5s; beat 16..32 @ 132 BPM = 7.2727...s => 14.773s
        expected_chorus_sec = round(16.0 * (60.0 / 128.0) + 16.0 * (60.0 / 132.0), 3)
        chorus_marks = [m for m in marks if m.Name == "Chorus Drop"]
        chorus_hot_cues = [m for m in chorus_marks if m.Num >= 0]

        assert len(chorus_hot_cues) == 1
        assert len(chorus_marks) == 1
        assert chorus_marks[0].Start == pytest.approx(expected_chorus_sec, abs=1e-3)


# ---------------------------------------------------------------------------
# 4. High-Level Orchestrator (`export_mashup`) Tests
# ---------------------------------------------------------------------------


class TestExportMashupOrchestrator:
    def test_orchestrator_wav_with_mastering_and_rekordbox_xml(self, tmp_path: Path) -> None:
        audio = _synth_stereo_audio(duration_seconds=1.5, sample_rate_hz=SR, amplitude=0.25)
        manifest = _make_manifest_with_cues_and_phrases()
        wav_path = tmp_path / "orchestrated.wav"
        req = ExportRequest(
            output_path=wav_path,
            audio_format=ExportAudioFormat.WAV_24,
            metadata=ExportMetadata(
                title="Orchestrated Master",
                artist="DJ Studio",
                bpm=128.0,
                camelot_key=CamelotKey.parse("8A"),
            ),
            sample_rate_hz=SR,
            mastering=MasteringConfig(
                target_lufs=-11.0,
                true_peak_ceiling_dbtp=-1.0,
                preset=MasteringPreset.CLUB_DJ_11_LUFS,
            ),
            export_rekordbox_xml=True,
        )

        result = export_mashup(
            audio,
            req,
            manifest=manifest,
            masterer=_SimpleGainMasterer(),
        )
        assert isinstance(result, ExportResult)
        assert result.output_path == wav_path
        assert result.audio_format is ExportAudioFormat.WAV_24
        assert result.sample_rate_hz == SR
        assert result.duration_seconds == pytest.approx(1.5)
        assert result.mastering_report is not None
        assert result.mastering_report.output_measurement.true_peak_dbtp <= -0.99
        assert result.rekordbox_xml_path == wav_path.with_suffix(".xml")
        assert result.rekordbox_xml_path is not None
        assert result.rekordbox_xml_path.is_file()
        assert result.tags_written["TBPM"] == "128"
        assert result.tags_written["TKEY"] == "8A"

        # tags_written must be genuinely immutable
        with pytest.raises(TypeError):
            cast("dict[str, str]", result.tags_written)["TBPM"] = "999"

    def test_orchestrator_stem_dispatch_and_missing_stems_guard(self, tmp_path: Path) -> None:
        audio = _synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=SR)
        stem_path = tmp_path / "club_mix.stem.mp4"
        req = ExportRequest(
            output_path=stem_path,
            audio_format=ExportAudioFormat.STEM_MP4,
            metadata=ExportMetadata(
                title="Stem Export",
                artist="DJ Stems",
                bpm=128.0,
                camelot_key=CamelotKey.parse("8A"),
            ),
            sample_rate_hz=SR,
            mastering=None,
            stem_codec=StemMuxCodec.ALAC,
        )

        muxer = _RecordingStemMuxer()
        with pytest.raises(AudioProcessingError, match="4-stem mapping"):
            export_mashup(audio, req, stem_muxer=muxer)

        stems = {
            StemKind.DRUMS: audio,
            StemKind.BASS: audio,
            StemKind.OTHER: audio,
            StemKind.VOCALS: audio,
        }
        res = export_mashup(audio, req, stems=stems, stem_muxer=muxer)
        assert res.output_path == stem_path
        assert res.mastering_report is None
        # Custom non-MP4 stub wrote no container tags; ExportResult must NOT fabricate them!
        assert dict(res.tags_written) == {}
        assert len(muxer.calls) == 1
        recorded_req, recorded_shapes = muxer.calls[0]
        assert recorded_req.codec is StemMuxCodec.ALAC
        assert recorded_req.key_text == "8A"
        assert recorded_shapes == (SR, SR, SR, SR, SR)

    def test_orchestrator_zero_stub_default_masterer_mp3_and_xml(self, tmp_path: Path) -> None:
        """Zero-stub export_mashup(..., masterer=None) exercises real PyloudnormMasterer."""
        audio = _synth_stereo_audio(duration_seconds=2.0, sample_rate_hz=SR, amplitude=0.12)
        manifest = _make_manifest_with_cues_and_phrases()
        mp3_path = tmp_path / "zero_stub_master.mp3"
        req = ExportRequest(
            output_path=mp3_path,
            audio_format=ExportAudioFormat.MP3_320_CBR,
            metadata=ExportMetadata(
                title="Zero Stub MP3",
                artist="DJ Real",
                bpm=128.0,
                camelot_key=CamelotKey.parse("8A"),
                id3_version=Id3Version.ID3V2_3,
            ),
            sample_rate_hz=SR,
            mastering=MasteringConfig(
                target_lufs=-14.0,
                true_peak_ceiling_dbtp=-1.0,
                preset=MasteringPreset.STREAMING_14_LUFS,
            ),
            export_rekordbox_xml=True,
        )

        result = export_mashup(
            audio,
            req,
            manifest=manifest,
            masterer=None,
            stem_muxer=None,
        )
        assert result.output_path == mp3_path
        assert mp3_path.is_file()
        assert result.mastering_report is not None
        assert not result.mastering_report.gate_floor_bypassed
        assert result.mastering_report.output_measurement.integrated_lufs == pytest.approx(
            -14.0, abs=0.15
        )
        assert result.mastering_report.output_measurement.true_peak_dbtp <= -1.0 + 1e-5
        assert result.rekordbox_xml_path == tmp_path / "zero_stub_master.xml"
        assert result.rekordbox_xml_path.is_file()
        assert result.tags_written["TIT2"] == "Zero Stub MP3"
        assert result.tags_written["TBPM"] == "128"
        assert result.tags_written["TKEY"] == "8A"

        probe = _ffprobe_json(mp3_path)
        streams = probe["streams"]
        assert isinstance(streams, list)
        assert streams[0]["codec_name"] == "mp3"
        assert int(streams[0]["bit_rate"]) == 320_000

    @pytest.mark.parametrize(
        ("audio_format", "filename", "expected_xml_name"),
        [
            (ExportAudioFormat.STEM_MP4, "mix.stem.mp4", "mix.xml"),
            (ExportAudioFormat.STEM_M4A, "club.stem.m4a", "club.xml"),
        ],
    )
    def test_orchestrator_zero_stub_default_stem_muxer_mastering_tags_and_xml_path(
        self,
        tmp_path: Path,
        audio_format: ExportAudioFormat,
        filename: str,
        expected_xml_name: str,
    ) -> None:
        """Zero-stub .stem export verifies PyloudnormMasterer, FfmpegStemMuxer, tags, & gain."""
        n_frames = SR * 2
        t = np.arange(n_frames, dtype=np.float64) / float(SR)

        def _tone(freq_hz: float, amp: float) -> NDArray[np.float32]:
            s = amp * np.sin(2.0 * math.pi * freq_hz * t)
            return np.ascontiguousarray(np.stack((s, s), axis=1), dtype=np.float32)

        drums = _tone(110.0, 0.04)
        bass = _tone(220.0, 0.04)
        other = _tone(440.0, 0.04)
        vocals = _tone(880.0, 0.04)
        master = np.ascontiguousarray(drums + bass + other + vocals, dtype=np.float32)

        stem_path = tmp_path / filename
        req = ExportRequest(
            output_path=stem_path,
            audio_format=audio_format,
            metadata=ExportMetadata(
                title="Zero Stub Stems",
                artist="DJ Coherence",
                bpm=126.5,
                camelot_key=CamelotKey.parse("11A"),
            ),
            sample_rate_hz=SR,
            mastering=MasteringConfig(
                target_lufs=-14.0,
                true_peak_ceiling_dbtp=-1.0,
                preset=MasteringPreset.STREAMING_14_LUFS,
            ),
            stem_codec=StemMuxCodec.ALAC,
            export_rekordbox_xml=True,
        )

        result = export_mashup(
            master,
            req,
            manifest=_make_manifest_with_cues_and_phrases(),
            stems={
                StemKind.DRUMS: drums,
                StemKind.BASS: bass,
                StemKind.OTHER: other,
                StemKind.VOCALS: vocals,
            },
            masterer=None,
            stem_muxer=None,
        )

        # Compound .stem.mp4/.stem.m4a strips cleanly to <stem>.xml (never .stem.xml)
        assert result.rekordbox_xml_path == tmp_path / expected_xml_name
        assert result.rekordbox_xml_path.is_file()
        assert result.mastering_report is not None
        assert result.mastering_report.applied_linear_gain_db > 1.0
        assert result.mastering_report.output_measurement.integrated_lufs == pytest.approx(
            -14.0, abs=0.15
        )

        # Verified container tags (real MP4 mdta tags, NOT fabricated)
        assert result.tags_written.get("title") == "Zero Stub Stems"
        assert result.tags_written.get("artist") == "DJ Coherence"
        assert result.tags_written.get("bpm") == "126.5"
        assert result.tags_written.get("initial_key") == "11A"

        probe = _ffprobe_json(stem_path)
        streams = probe["streams"]
        assert isinstance(streams, list)
        assert len(streams) == 5
        probe_tags = _extract_tags_ci(probe)
        assert probe_tags.get("title") == "Zero Stub Stems"
        assert probe_tags.get("artist") == "DJ Coherence"
        assert probe_tags.get("bpm") == "126.5"
        assert probe_tags.get("initial_key") == "11A"

        # NI 'stem' atom present & zero warnings from ffmpeg decode
        ni_meta = read_ni_stem_metadata(stem_path)
        assert ni_meta["version"] == 1
        ffmpeg_bin = shutil.which("ffmpeg")
        assert ffmpeg_bin is not None
        warn_proc = subprocess.run(
            [ffmpeg_bin, "-v", "warning", "-i", str(stem_path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert warn_proc.returncode == 0
        assert warn_proc.stderr.strip() == ""

        # Verify constant linear mastering gain was applied to Streams 1-4 (drums..vocals)
        expected_gain = 10.0 ** (result.mastering_report.applied_linear_gain_db / 20.0)
        for stream_idx, raw_stem in enumerate((drums, bass, other, vocals), start=1):
            dec_proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(stem_path),
                    "-map",
                    f"0:a:{stream_idx}",
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ar",
                    str(SR),
                    "-ac",
                    "2",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
            )
            decoded_stem = np.frombuffer(dec_proc.stdout, dtype=np.float32).reshape(-1, 2)
            raw_rms = float(np.sqrt(np.mean(np.square(raw_stem, dtype=np.float64))))
            dec_rms = float(np.sqrt(np.mean(np.square(decoded_stem, dtype=np.float64))))
            assert dec_rms / raw_rms == pytest.approx(expected_gain, rel=0.02)


# ---------------------------------------------------------------------------
# 5. Headless PySide6 ExportMashupDialog & MashupMainWindow Integration Tests
# ---------------------------------------------------------------------------


class TestExportMashupDialogAndGuiWiring:
    def test_file_menu_toolbar_action_and_dialog_controls_and_real_wav_xml_export(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        # 1. Verify File -> Export Mashup... (Ctrl+E) is wired in menu AND main toolbar
        act = main_window.export_action
        assert act.text() == "&Export Mashup..."
        assert act.shortcut() == QtGui.QKeySequence("Ctrl+E")

        file_actions: list[QtGui.QAction] = []
        for menu_act in main_window.menuBar().actions():
            menu = menu_act.menu()
            if isinstance(menu, QtWidgets.QMenu):
                file_actions.extend(menu.actions())
        assert act in file_actions

        toolbar = main_window.findChild(QtWidgets.QToolBar, "MainStudioToolbar")
        assert toolbar is not None
        assert act in toolbar.actions()

        # 2. Construct ExportMashupDialog via MashupMainWindow.create_export_dialog()
        audio = _synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=SR)
        dlg = main_window.create_export_dialog(
            default_output_dir=tmp_path,
            audio_provider=lambda _m: audio,
            masterer=_SimpleGainMasterer(),
        )
        assert isinstance(dlg, ExportMashupDialog)
        try:
            dlg.show()
            qt_app.processEvents()

            # Pre-populated from MashupProjectManifest
            assert dlg.title_edit.text() == "Midnight Skyline Mashup"
            assert dlg.bpm_spin.value() == pytest.approx(128.0)
            assert "8A" in dlg.key_readout_label.text()

            # Key notation switching updates key readout live
            dlg.key_notation_combo.setCurrentIndex(1)  # Standard
            assert dlg.key_readout_label.text().startswith("Am")
            dlg.key_notation_combo.setCurrentIndex(2)  # Open Key
            assert dlg.key_readout_label.text().startswith("1m")
            dlg.key_notation_combo.setCurrentIndex(0)  # Camelot
            assert dlg.key_readout_label.text().startswith("8A")

            # Format switching auto-adjusts extension (including compound .stem.mp4 / .stem.m4a)
            assert dlg.output_path_edit.text().endswith(".wav")
            assert dlg.id3_version_combo.isEnabled() is True
            assert dlg.stem_codec_combo.isEnabled() is False

            dlg.set_selected_format(ExportAudioFormat.FLAC_24)
            assert dlg.output_path_edit.text().endswith(".flac")
            assert dlg.id3_version_combo.isEnabled() is False
            assert dlg.stem_codec_combo.isEnabled() is False

            dlg.set_selected_format(ExportAudioFormat.MP3_320_CBR)
            assert dlg.output_path_edit.text().endswith(".mp3")
            assert dlg.id3_version_combo.isEnabled() is True
            assert dlg.stem_codec_combo.isEnabled() is False

            dlg.set_selected_format(ExportAudioFormat.STEM_MP4)
            assert dlg.output_path_edit.text().endswith(".stem.mp4")
            assert dlg.stem_codec_combo.isEnabled() is True
            assert dlg.aac_bitrate_spin.isEnabled() is False  # ALAC selected by default
            assert dlg.id3_version_combo.isEnabled() is False

            # Switching stem codec to AAC enables bitrate spinbox
            dlg.stem_codec_combo.setCurrentIndex(1)  # AAC
            assert dlg.aac_bitrate_spin.isEnabled() is True

            dlg.set_selected_format(ExportAudioFormat.STEM_M4A)
            assert dlg.output_path_edit.text().endswith(".stem.m4a")

            # Switching back from compound .stem.m4a -> .wav MUST NOT leave '.stem.wav'!
            dlg.set_selected_format(ExportAudioFormat.WAV_24)
            assert dlg.output_path_edit.text().endswith(".wav")
            assert not dlg.output_path_edit.text().endswith(".stem.wav")

            # ID3v2.3 <-> ID3v2.4 toggle
            dlg.set_selected_id3_version(Id3Version.ID3V2_4)
            assert dlg.selected_id3_version() is Id3Version.ID3V2_4
            dlg.set_selected_id3_version(Id3Version.ID3V2_3)
            assert dlg.selected_id3_version() is Id3Version.ID3V2_3

            # Loudness presets & Custom auto-switch
            dlg.set_selected_mastering_preset(MasteringPreset.CLUB_DJ_11_LUFS)
            assert dlg.target_lufs_spin.value() == pytest.approx(-11.0)
            dlg.set_selected_mastering_preset(MasteringPreset.LOUD_CLUB_9_LUFS)
            assert dlg.target_lufs_spin.value() == pytest.approx(-9.0)
            dlg.target_lufs_spin.setValue(-12.5)
            assert dlg.selected_mastering_preset() is MasteringPreset.CUSTOM

            # Disabling mastering yields mastering=None in build_export_request()
            dlg.mastering_enabled_check.setChecked(False)
            assert dlg.build_export_request().mastering is None
            dlg.mastering_enabled_check.setChecked(True)
            dlg.set_selected_mastering_preset(MasteringPreset.STREAMING_14_LUFS)

            # Configure artist, album, & Rekordbox XML sidecar and verify build_export_request()
            dlg.artist_edit.setText("DJ Headless")
            dlg.album_edit.setText("GUI Export Suite")
            dlg.rekordbox_xml_check.setChecked(True)

            req = dlg.build_export_request()
            assert req.audio_format is ExportAudioFormat.WAV_24
            assert req.metadata.title == "Midnight Skyline Mashup"
            assert req.metadata.artist == "DJ Headless"
            assert req.metadata.album == "GUI Export Suite"
            assert req.metadata.bpm == pytest.approx(128.0)
            assert req.metadata.camelot_key == CamelotKey.parse("8A")
            assert req.metadata.id3_version is Id3Version.ID3V2_3
            assert req.mastering is not None
            assert req.mastering.target_lufs == pytest.approx(-14.0)
            assert req.mastering.true_peak_ceiling_dbtp == pytest.approx(-1.0)
            assert req.export_rekordbox_xml is True

            # Trigger real WAV + Rekordbox XML export via Export button click
            completed_results: list[ExportResult] = []
            dlg.export_completed.connect(lambda res: completed_results.append(res))
            dlg.export_button.click()
            qt_app.processEvents()

            assert len(completed_results) == 1
            result = completed_results[0]
            assert dlg.last_result == result
            assert result.output_path.is_file()
            assert result.rekordbox_xml_path is not None
            assert result.rekordbox_xml_path.is_file()
            assert "Exported" in dlg.status_label.text()
            assert "LUFS" in dlg.status_label.text()

            # Verify exported WAV tags & Rekordbox XML reload cleanly from disk
            wav_tags = read_wav_metadata(result.output_path)
            assert wav_tags["INAM"] == "Midnight Skyline Mashup"
            assert wav_tags["IART"] == "DJ Headless"
            assert wav_tags["TBPM"] == "128"
            assert wav_tags["TKEY"] == "8A"

            reloaded_xml = RekordboxXml(result.rekordbox_xml_path)
            xml_tracks = reloaded_xml.get_tracks()
            assert len(xml_tracks) == 1
            assert xml_tracks[0].Name == "Midnight Skyline Mashup"
            assert xml_tracks[0].Artist == "DJ Headless"
            assert len(xml_tracks[0].tempos) == 2
            assert len(xml_tracks[0].marks) >= 4
        finally:
            dlg.close()
            dlg.deleteLater()
            qt_app.processEvents()

    def test_main_window_live_export_demo_showcase_without_injected_providers(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        """File -> Export Mashup works end-to-end with NO audio_provider, masterer, or muxer."""
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "appdata")
        win = MashupMainWindow(
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            win.show()
            qt_app.processEvents()

            # 1. Empty timeline surfaces clear AudioProcessingError in status banner
            empty_dir = tmp_path / "empty_exports"
            empty_dlg = win.create_export_dialog(default_output_dir=empty_dir)
            try:
                assert empty_dlg.run_export() is None
                assert "No audio clips loaded on the timeline to export." in (
                    empty_dlg.status_label.text()
                )
            finally:
                empty_dlg.close()
                empty_dlg.deleteLater()
                qt_app.processEvents()

            # 2. Load real demo showcase (real clips + real audio buffers) and shorten clips to 2s
            #    in a second check? No: test the REAL unmodified demo showcase end-to-end!
            win.load_demo_showcase(tmp_path / "demo_mipmaps")
            qt_app.processEvents()

            export_dir = tmp_path / "demo_exports"
            dlg = win.create_export_dialog(default_output_dir=export_dir)
            try:
                # Export 1: Mastered 320 kbps CBR MP3 + Rekordbox XML (zero injected providers!)
                dlg.set_selected_format(ExportAudioFormat.MP3_320_CBR)
                dlg.artist_edit.setText("Demo DJ")
                dlg.rekordbox_xml_check.setChecked(True)
                mp3_result = dlg.run_export()
                qt_app.processEvents()

                assert mp3_result is not None
                assert mp3_result.output_path.is_file()
                assert mp3_result.output_path.suffix == ".mp3"
                assert mp3_result.mastering_report is not None
                assert not mp3_result.mastering_report.gate_floor_bypassed
                assert mp3_result.mastering_report.output_measurement.integrated_lufs == (
                    pytest.approx(-14.0, abs=0.2)
                )
                assert mp3_result.mastering_report.output_measurement.true_peak_dbtp <= -1.0 + 1e-5
                assert mp3_result.rekordbox_xml_path is not None
                assert mp3_result.rekordbox_xml_path.is_file()

                mp3_probe = _ffprobe_json(mp3_result.output_path)
                mp3_streams = mp3_probe["streams"]
                assert isinstance(mp3_streams, list)
                assert mp3_streams[0]["codec_name"] == "mp3"
                assert int(mp3_streams[0]["bit_rate"]) == 320_000
                mp3_xml = RekordboxXml(mp3_result.rekordbox_xml_path)
                assert len(mp3_xml.get_tracks()) == 1

                # Export 2: Mastered 5-stream ALAC .stem.mp4 + Rekordbox XML (zero stubs!)
                dlg.set_selected_format(ExportAudioFormat.STEM_MP4)
                stem_result = dlg.run_export()
                qt_app.processEvents()

                assert stem_result is not None
                assert stem_result.output_path.is_file()
                assert stem_result.output_path.name.endswith(".stem.mp4")
                assert stem_result.rekordbox_xml_path is not None
                assert stem_result.rekordbox_xml_path.is_file()
                assert not stem_result.rekordbox_xml_path.name.endswith(".stem.xml")
                assert stem_result.tags_written.get("title") == "Midnight Neon Club Mashup"
                assert stem_result.tags_written.get("artist") == "Demo DJ"
                assert stem_result.tags_written.get("bpm") == "128"
                assert stem_result.tags_written.get("initial_key") == "8A"

                stem_probe = _ffprobe_json(stem_result.output_path)
                stem_streams = stem_probe["streams"]
                assert isinstance(stem_streams, list)
                assert len(stem_streams) == 5
                ni_meta = read_ni_stem_metadata(stem_result.output_path)
                assert ni_meta["version"] == 1
            finally:
                dlg.close()
                dlg.deleteLater()
                qt_app.processEvents()
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_main_window_render_project_honors_mute_solo_gain_offset_and_mixer(
        self,
        qt_app: QtWidgets.QApplication,
        wgpu_device: tuple[wgpu.GPUAdapter, wgpu.GPUDevice],
        tmp_path: Path,
    ) -> None:
        """Default bounce provider honors mute, solo, gain_db, timeline offset, & MashupMixer."""
        adapter, device = wgpu_device
        provider = _TmpDirectoryProvider(tmp_path / "appdata")
        frames = SR // 4  # 0.25s

        t = np.arange(frames, dtype=np.float64) / float(SR)
        drums_audio = np.ascontiguousarray(
            np.stack([0.2 * np.sin(2.0 * math.pi * 100.0 * t)] * 2, axis=1), dtype=np.float32
        )
        vox_audio = np.ascontiguousarray(
            np.stack([0.2 * np.sin(2.0 * math.pi * 800.0 * t)] * 2, axis=1), dtype=np.float32
        )

        trk = SourceTrackRef(
            track_id="trk-bounce",
            audio_sha256=_sha("trk-bounce"),
            original_filename="bounce.wav",
            duration_frames=frames,
            sample_rate_hz=SR,
            channels=2,
        )
        clip_drums = StemClip(
            clip_id="clip-drums",
            track_id="trk-bounce",
            stem_kind=StemKind.DRUMS,
            source_out_frame=frames,
            timeline_offset_frames=0,
            gain_db=-6.0,
            muted=False,
            solo=False,
        )
        clip_vox = StemClip(
            clip_id="clip-vox",
            track_id="trk-bounce",
            stem_kind=StemKind.LEAD_VOCALS,
            source_out_frame=frames,
            timeline_offset_frames=frames,
            gain_db=0.0,
            muted=False,
            solo=True,
        )
        manifest = MashupProjectManifest(
            project_id="proj-bounce",
            title="Bounce Test",
            sample_rate_hz=SR,
            master_bpm=128.0,
            tracks=(trk,),
            clips=(clip_drums, clip_vox),
        )

        mixer = MashupMixer(sample_rate_hz=SR)
        mixer.add_clip(clip_drums, drums_audio)
        mixer.add_clip(clip_vox, vox_audio)

        win = MashupMainWindow(
            manifest=manifest,
            mixer=mixer,
            owns_mixer=True,
            directory_provider=provider,
            no_audio=True,
            device=device,
            adapter=adapter,
        )
        try:
            # With clip_vox soloed, drums must be silent and vocals placed at offset `frames`
            master, stems = win.render_project_for_export()
            assert master.shape == (frames * 2, 2)
            assert float(np.max(np.abs(stems[StemKind.DRUMS]))) == 0.0
            assert float(np.max(np.abs(stems[StemKind.VOCALS][:frames]))) == 0.0
            assert np.allclose(stems[StemKind.VOCALS][frames:], vox_audio, atol=1e-6)
            assert np.allclose(master, stems[StemKind.VOCALS], atol=1e-6)
        finally:
            win.dispose()
            win.close()
            qt_app.processEvents()

    def test_export_dialog_invalid_combo_data_raises_contract_validation_error(
        self,
        main_window: MashupMainWindow,
        qt_app: QtWidgets.QApplication,
        tmp_path: Path,
    ) -> None:
        """Unexpected or invalid QComboBox itemData raises ContractValidationError explicitly."""
        dlg = main_window.create_export_dialog(default_output_dir=tmp_path)
        try:
            checks = (
                (dlg.format_combo, dlg.selected_format),
                (dlg.stem_codec_combo, dlg.selected_stem_codec),
                (dlg.id3_version_combo, dlg.selected_id3_version),
                (dlg.key_notation_combo, dlg.selected_key_notation),
                (dlg.mastering_preset_combo, dlg.selected_mastering_preset),
            )
            for combo, getter in checks:
                combo.blockSignals(True)
                try:
                    combo.addItem("Corrupted Value", "definitely-invalid-enum")
                    combo.setCurrentIndex(combo.count() - 1)
                finally:
                    combo.blockSignals(False)
                with pytest.raises(ContractValidationError):
                    getter()
        finally:
            dlg.close()
            dlg.deleteLater()
            qt_app.processEvents()


def test_rekordbox_xml_pickup_intro_bar_offset_and_clip_shift(tmp_path: Path) -> None:
    """P1-3: Pickup-intro BeatGrid does NOT shift phrase POSITION_MARKs +1 bar late."""
    sr = 48_000
    bpm = 120.0
    beat_frames = round(sr * (60.0 / bpm))  # 24_000 frames (0.5 s) per beat, 2.0 s per bar
    # 2 pickup beats (bar_index=0, is_downbeat=False) then Bar 1 downbeat at frame 48_000 (1.0 s)
    beats = [
        BeatMarker(sample_frame=0, time_seconds=0.0, bar_index=0, beat_in_bar=3, is_downbeat=False),
        BeatMarker(
            sample_frame=beat_frames,
            time_seconds=beat_frames / float(sr),
            bar_index=0,
            beat_in_bar=4,
            is_downbeat=False,
        ),
    ]
    for bar_idx in range(1, 5):
        for beat_in_bar in range(1, 5):
            idx = 2 + (bar_idx - 1) * 4 + (beat_in_bar - 1)
            frame_i = idx * beat_frames
            beats.append(
                BeatMarker(
                    sample_frame=frame_i,
                    time_seconds=frame_i / float(sr),
                    bar_index=bar_idx,
                    beat_in_bar=beat_in_bar,
                    is_downbeat=(beat_in_bar == 1),
                )
            )
    total_frames = 20 * beat_frames
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=bpm,
        beats=tuple(beats),
        first_downbeat_frame=48_000,
    )
    # Bar 1 starts at bar_index=1 (frame 48_000 = 1.0 s); Bar 3 starts at bar_index=3 (5.0 s)
    phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=1.0,
            end_seconds=5.0,
            start_frame=48_000,
            end_frame=240_000,
            start_bar=1,
            end_bar=3,
        ),
        PhraseSegment(
            label=PhraseLabel.CHORUS,
            start_seconds=5.0,
            end_seconds=9.0,
            start_frame=240_000,
            end_frame=432_000,
            start_bar=3,
            end_bar=5,
        ),
    )
    track = SourceTrackRef(
        track_id="trk-pickup",
        audio_sha256="a" * 64,
        original_filename="pickup.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        beat_grid=grid,
        phrases=phrases,
    )
    # Clip shifted right on timeline by +0.5 s (24_000 frames) and trimmed in by 0 frames
    clip = StemClip(
        clip_id="clip-pickup",
        track_id="trk-pickup",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=0,
        source_out_frame=total_frames,
        timeline_offset_frames=beat_frames,
    )
    manifest = MashupProjectManifest(
        project_id="proj-pickup",
        title="Pickup Intro Test",
        sample_rate_hz=sr,
        master_bpm=bpm,
        tracks=(track,),
        clips=(clip,),
    )
    wav_path = tmp_path / "pickup_out.wav"
    audio = _synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=sr)
    meta = ExportMetadata(title="Pickup Intro Test", bpm=bpm)
    export_wav_24(audio, wav_path, sr, meta)

    xml_path = tmp_path / "pickup_out.xml"
    export_rekordbox_xml(
        xml_path,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=10.0,
        sample_rate_hz=sr,
        manifest=manifest,
    )
    reloaded = RekordboxXml(xml_path)
    marks_by_name = {m.Name: m for m in reloaded.get_tracks()[0].marks}
    # Bar 1 downbeat is at 1.0 s + clip shift 0.5 s = 1.5 s (NOT +1 bar = 3.5 s!)
    assert marks_by_name["Intro"].Start == pytest.approx(1.5, abs=1e-2)
    # Bar 3 downbeat is at 5.0 s + clip shift 0.5 s = 5.5 s
    assert marks_by_name["Chorus Drop"].Start == pytest.approx(5.5, abs=1e-2)


def test_stem_scaling_applies_smooth_true_peak_limiter_and_ffmpeg_prefers_bundled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-10 & P0-6: Stem scaling uses smooth limiter (no hard clip); ffmpeg prefers bundled."""
    import mashup_studio.exporters as exp_mod
    import mashup_studio.stem_mux as mux_mod

    sr = 48_000
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    # Hot +6 dB sine stem (peak 2.0) — old np.clip produced flat-top square-wave distortion!
    hot = (2.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    hot_stereo = np.ascontiguousarray(np.column_stack([hot, hot]), dtype=np.float32)
    limited = exp_mod._scale_stem_for_mastering(
        hot_stereo,
        sample_rate_hz=sr,
        applied_linear_gain_db=0.0,
        ceiling_dbtp=-1.0,
    )
    ceiling_lin = float(10.0 ** (-1.0 / 20.0))
    assert float(np.max(np.abs(limited))) <= ceiling_lin + 1e-3
    # Smooth gain reduction should NOT create flat-clipped constant plateaus
    steady = np.abs(limited[4096:-4096, 0])
    near_ceiling = steady >= (ceiling_lin - 1e-4)
    # Hard clipping a 2.0x sine hits the flat ceiling >60% of the time; smooth limiter stays low
    assert float(np.mean(near_ceiling)) < 0.15

    # P0-6: Bundled executable is preferred over PATH shutil.which("ffmpeg")
    fake_bundled = tmp_path / "bundled_ffmpeg"
    fake_bundled.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(exp_mod, "find_bundled_executable", lambda _name: fake_bundled)
    monkeypatch.setattr(mux_mod, "find_bundled_executable", lambda _name: fake_bundled)
    assert exp_mod._resolve_ffmpeg_binary() == str(fake_bundled)
    assert mux_mod._resolve_ffmpeg() == str(fake_bundled)


def test_rekordbox_xml_variable_tempo_negative_clip_shift_no_duplicate_zero_inizio(
    tmp_path: Path,
) -> None:
    """Negative clip_shift_frames keeps only the last <=0.0 TEMPO entry clamped to 0.000."""
    sr = 48_000
    # Variable-tempo grid with 4 distinct tempo segments:
    #   beats 0..1: 120 BPM (dt = 0.500 s) -> t = 0.000, 0.500
    #   beats 2..3: 128 BPM (dt = 0.46875 s) -> t = 1.000, 1.46875
    #   beats 4..7: 136 BPM (dt = 60/136 s) -> t = 1.9375, 2.37868, 2.81985, 3.26103
    #   beats 8..11: 144 BPM (dt = 60/144 s) -> t = 3.70221, ...
    beat_times = [0.0]
    for bpm_seg, count in ((120.0, 2), (128.0, 2), (136.0, 4), (144.0, 4)):
        dt = 60.0 / bpm_seg
        for _ in range(count):
            beat_times.append(beat_times[-1] + dt)

    beats = tuple(
        BeatMarker(
            sample_frame=round(t_sec * sr),
            time_seconds=t_sec,
            bar_index=i // 4,
            beat_in_bar=(i % 4) + 1,
            is_downbeat=(i % 4 == 0),
        )
        for i, t_sec in enumerate(beat_times)
    )
    total_frames = round((beat_times[-1] + 0.5) * sr)
    var_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=136.0,
        beats=beats,
        first_downbeat_frame=0,
        is_variable_tempo=True,
    )
    track = SourceTrackRef(
        track_id="trk-var-trim",
        audio_sha256="b" * 64,
        original_filename="var_trim.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        beat_grid=var_grid,
    )
    # Trim past first two tempo segments (source_in=2.1 s, timeline_offset=0 -> shift=-2.1 s)
    # So 120 BPM (-2.1 s), 128 BPM (-1.1 s), and 136 BPM (-0.1625 s) are ALL <= 0.0 s!
    trimmed_in = round(2.1 * sr)
    clip = StemClip(
        clip_id="clip-var-trim",
        track_id="trk-var-trim",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=trimmed_in,
        source_out_frame=total_frames,
        timeline_offset_frames=0,
    )
    manifest = MashupProjectManifest(
        project_id="proj-var-trim",
        title="Var Tempo Trim Test",
        sample_rate_hz=sr,
        master_bpm=136.0,
        tracks=(track,),
        clips=(clip,),
    )

    wav_path = tmp_path / "var_trim.wav"
    meta = ExportMetadata(title="Var Tempo Trim Test", bpm=136.0)
    export_wav_24(_synth_stereo_audio(duration_seconds=1.0, sample_rate_hz=sr), wav_path, sr, meta)

    xml_path = tmp_path / "var_trim.xml"
    export_rekordbox_xml(
        xml_path,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=6.0,
        sample_rate_hz=sr,
        manifest=manifest,
    )

    root = ET.parse(xml_path).getroot()
    tempo_nodes = root.findall(".//TRACK/TEMPO")
    inizios = [float(node.attrib["Inizio"]) for node in tempo_nodes]
    bpms = [float(node.attrib["Bpm"]) for node in tempo_nodes]

    # Pre-zero beats (<= -1e-9) are skipped rather than clamped to 0.000, so the first visible
    # beat (beat_times[5] at 136.0 BPM, Battito=2) lands at its true shifted position (~0.279 s),
    # followed strictly by the 144.0 BPM transition at beat_times[8] - 2.1 (~1.602 s, Battito=1).
    assert inizios == sorted(inizios)
    assert len(set(inizios)) == len(inizios)
    assert all(not node.attrib["Inizio"].startswith("-") for node in tempo_nodes)
    assert bpms == [pytest.approx(136.0, abs=0.05), pytest.approx(144.0, abs=0.05)]
    assert inizios[0] == pytest.approx(beat_times[5] - 2.1, abs=0.002)
    assert tempo_nodes[0].attrib["Battito"] == "2"
    assert inizios[1] == pytest.approx(beat_times[8] - 2.1, abs=0.002)
    assert tempo_nodes[1].attrib["Battito"] == "1"

    # Boundary case: a transition shifted to +0.0002 s rounds to 0.000 and must NOT duplicate 0.000
    near_zero_in = round((beat_times[4] - 0.0002) * sr)
    clip_near = StemClip(
        clip_id="clip-var-near",
        track_id="trk-var-trim",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=near_zero_in,
        source_out_frame=total_frames,
        timeline_offset_frames=0,
    )
    manifest_near = MashupProjectManifest(
        project_id="proj-var-near",
        title="Var Tempo Near Zero",
        sample_rate_hz=sr,
        master_bpm=136.0,
        tracks=(track,),
        clips=(clip_near,),
    )
    xml_near = tmp_path / "var_near.xml"
    export_rekordbox_xml(
        xml_near,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=6.0,
        sample_rate_hz=sr,
        manifest=manifest_near,
    )
    near_nodes = ET.parse(xml_near).getroot().findall(".//TRACK/TEMPO")
    near_inizios = [float(node.attrib["Inizio"]) for node in near_nodes]
    assert near_inizios.count(0.0) == 1
    assert len(set(near_inizios)) == len(near_inizios)
    assert all(not node.attrib["Inizio"].startswith("-") for node in near_nodes)

    # Boundary case: all beats shifted < 0.0 advances forward by whole beats at the final tempo
    # (144.0 BPM) to emit the first beat >= 0.0 with its true Battito instead of clamping to 0.0.
    all_neg_in = round((beat_times[-2] + 0.1) * sr)
    clip_all_neg = StemClip(
        clip_id="clip-var-all-neg",
        track_id="trk-var-trim",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=all_neg_in,
        source_out_frame=total_frames,
        timeline_offset_frames=0,
    )
    manifest_all_neg = MashupProjectManifest(
        project_id="proj-var-all-neg",
        title="Var Tempo All Neg",
        sample_rate_hz=sr,
        master_bpm=136.0,
        tracks=(track,),
        clips=(clip_all_neg,),
    )
    xml_all_neg = tmp_path / "var_all_neg.xml"
    export_rekordbox_xml(
        xml_all_neg,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=6.0,
        sample_rate_hz=sr,
        manifest=manifest_all_neg,
    )
    all_neg_nodes = ET.parse(xml_all_neg).getroot().findall(".//TRACK/TEMPO")
    assert len(all_neg_nodes) == 1
    assert float(all_neg_nodes[0].attrib["Inizio"]) == pytest.approx(
        (60.0 / 144.0) - 0.1, abs=0.002
    )
    assert all_neg_nodes[0].attrib["Battito"] == "1"
    assert not all_neg_nodes[0].attrib["Inizio"].startswith("-")
    assert float(all_neg_nodes[0].attrib["Bpm"]) == pytest.approx(144.0, abs=0.05)

    # Boundary case: tempo_automation point within 0.0005 beats (~0.2 ms) of 0.0 does not
    # emit duplicate Inizio="0.000" entries
    manifest_ta = MashupProjectManifest(
        project_id="proj-ta-near-zero",
        title="TA Near Zero",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tempo_automation=(
            TempoAutomationPoint(position_beats=0.0005, bpm=128.0),
            TempoAutomationPoint(position_beats=4.0, bpm=132.0),
        ),
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-ta",
                track_id="trk-var-trim",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=0,
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
    )
    xml_ta = tmp_path / "ta_near_zero.xml"
    export_rekordbox_xml(
        xml_ta,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=6.0,
        sample_rate_hz=sr,
        manifest=manifest_ta,
    )
    ta_inizios = [
        float(node.attrib["Inizio"])
        for node in ET.parse(xml_ta).getroot().findall(".//TRACK/TEMPO")
    ]
    assert ta_inizios.count(0.0) == 1
    assert len(set(ta_inizios)) == len(ta_inizios)


def test_h11_trimmed_clip_emits_true_battito_and_inizio_not_clamped_to_beat_1(
    tmp_path: Path,
) -> None:
    """H-11: Trimming mid-bar emits true (Inizio, Battito) instead of clamping to (0.000, 1)."""
    sr = 48_000
    total_frames = sr * 10
    wav_path = tmp_path / "h11.wav"
    soundfile.write(str(wav_path), np.zeros((sr * 8, 2), dtype=np.float32), sr)
    # 120 BPM constant grid: 0.5 s/beat, Beat 1 at 0.0, Beat 2 at 0.5, Beat 3 at 1.0, Beat 4 at 1.5
    beats = tuple(
        BeatMarker(
            time_seconds=0.5 * i,
            sample_frame=round(0.5 * i * sr),
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95,
        )
        for i in range(20)
    )
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    track = SourceTrackRef(
        track_id="trk-h11",
        audio_sha256="1" * 64,
        original_filename="h11.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=grid,
    )
    meta = ExportMetadata(title="H11 Trim", artist="Tester", bpm=120.0)

    # Trim starting at 0.25 s (halfway between Beat 1 and Beat 2) -> first visible beat at 0.250 s,
    # which is Beat 2 (Battito="2")!
    clip_mid = StemClip(
        clip_id="clip-mid",
        track_id="trk-h11",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=round(0.25 * sr),
        source_out_frame=total_frames,
        timeline_offset_frames=0,
    )
    manifest_mid = MashupProjectManifest(
        project_id="proj-h11-mid",
        title="H11 Mid",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track,),
        clips=(clip_mid,),
    )
    xml_mid = tmp_path / "h11_mid.xml"
    export_rekordbox_xml(
        xml_mid,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=8.0,
        sample_rate_hz=sr,
        manifest=manifest_mid,
    )
    tempo_mid = ET.parse(xml_mid).getroot().findall(".//TRACK/TEMPO")
    assert len(tempo_mid) == 1
    assert float(tempo_mid[0].attrib["Inizio"]) == pytest.approx(0.25, abs=1e-3)
    assert tempo_mid[0].attrib["Battito"] == "2"

    # Trim starting exactly on Beat 3 (1.0 s) -> Inizio="0.000", Battito="3"
    clip_b3 = StemClip(
        clip_id="clip-b3",
        track_id="trk-h11",
        stem_kind=StemKind.FULL_MIX,
        source_in_frame=round(1.0 * sr),
        source_out_frame=total_frames,
        timeline_offset_frames=0,
    )
    manifest_b3 = MashupProjectManifest(
        project_id="proj-h11-b3",
        title="H11 Beat3",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track,),
        clips=(clip_b3,),
    )
    xml_b3 = tmp_path / "h11_b3.xml"
    export_rekordbox_xml(
        xml_b3,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=8.0,
        sample_rate_hz=sr,
        manifest=manifest_b3,
    )
    tempo_b3 = ET.parse(xml_b3).getroot().findall(".//TRACK/TEMPO")
    assert len(tempo_b3) == 1
    assert float(tempo_b3[0].attrib["Inizio"]) == pytest.approx(0.0, abs=1e-3)
    assert tempo_b3[0].attrib["Battito"] == "3"


def test_h12_variable_tempo_and_pickup_grid_syncs_cues_and_phrases(tmp_path: Path) -> None:
    """H-12: Pickup Bar-1 origin, variable-tempo CueMarkers, and pickup/variable Phrases align."""
    sr = 48_000
    # 2 pickup beats (0.0, 0.5 -> Bar 0 beats 3,4); Bar 1 at 1.0 s (120 BPM, 0.5s/beat -> Bar 2 at
    # 3.0 s); then accelerates to 150 BPM (0.4s/beat -> Bar 3 at 4.6 s, Bar 4 at 6.2 s).
    beat_specs = [
        (0.0, 3, 0, False),
        (0.5, 4, 0, False),
        (1.0, 1, 1, True),
        (1.5, 2, 1, False),
        (2.0, 3, 1, False),
        (2.5, 4, 1, False),
        (3.0, 1, 2, True),
        (3.4, 2, 2, False),
        (3.8, 3, 2, False),
        (4.2, 4, 2, False),
        (4.6, 1, 3, True),
        (5.0, 2, 3, False),
        (5.4, 3, 3, False),
        (5.8, 4, 3, False),
        (6.2, 1, 4, True),
    ]
    total_frames = round(8.0 * sr)
    beats = tuple(
        BeatMarker(
            time_seconds=t,
            sample_frame=round(t * sr),
            beat_in_bar=bib,
            bar_index=bar,
            is_downbeat=is_db,
            confidence=0.95,
        )
        for t, bib, bar, is_db in beat_specs
    )
    var_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=round(1.0 * sr),
        is_variable_tempo=True,
    )
    phrases = (
        # Partial pickup after 0.30 s silence before Bar 1 (rel_bars == -1)
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.30,
            end_seconds=1.00,
            start_frame=round(0.30 * sr),
            end_frame=round(1.00 * sr),
            start_bar=0,
            end_bar=1,
            confidence=0.9,
            snapped_to_downbeat=False,
        ),
        PhraseSegment(
            label=PhraseLabel.DROP,
            start_seconds=4.60,
            end_seconds=6.20,
            start_frame=round(4.60 * sr),
            end_frame=round(6.20 * sr),
            start_bar=3,
            end_bar=4,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
    )
    cues = (
        CueMarker(cue_id="c1", label="Bar1Cue", position_beats=0.0, kind=CueKind.HOT_CUE),
        CueMarker(cue_id="c2", label="Bar3Cue", position_beats=8.0, kind=CueKind.HOT_CUE),
    )
    track = SourceTrackRef(
        track_id="trk-h12",
        audio_sha256="2" * 64,
        original_filename="h12.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=var_grid,
        phrases=phrases,
    )
    wav_path = tmp_path / "h12.wav"
    soundfile.write(str(wav_path), np.zeros((total_frames, 2), dtype=np.float32), sr)
    manifest = MashupProjectManifest(
        project_id="proj-h12",
        title="H12 VarGrid",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track,),
        cue_markers=cues,
    )
    xml_out = tmp_path / "h12.xml"
    export_rekordbox_xml(
        xml_out,
        audio_path=wav_path,
        metadata=ExportMetadata(title="H12", artist="DJ", bpm=120.0),
        duration_seconds=8.0,
        sample_rate_hz=sr,
        manifest=manifest,
    )
    marks = {
        node.attrib["Name"]: float(node.attrib["Start"])
        for node in ET.parse(xml_out).getroot().findall(".//TRACK/POSITION_MARK")
    }
    # Bar 1 cue lands at 1.000 s (NOT pickup 0.000 s!)
    assert marks["Bar1Cue"] == pytest.approx(1.0, abs=1e-3)
    # Bar 3 cue lands at variable-tempo 4.600 s (NOT constant-BPM 5.000 s!)
    assert marks["Bar3Cue"] == pytest.approx(4.6, abs=1e-3)
    # Pickup intro phrase preserves 0.300 s (NOT clamped to 0.000 s by subtracting full bar!)
    assert marks["Intro"] == pytest.approx(0.3, abs=1e-3)
    # Bar 3 Drop phrase lands at variable-tempo 4.600 s (displayed as "Chorus Drop")
    assert marks["Chorus Drop"] == pytest.approx(4.6, abs=1e-3)


def test_m11_id3_unsync_dli_corrupt_frames_multiple_comm_and_riff_flac_hardening(
    tmp_path: Path,
) -> None:
    """M-11: ID3 unsync/DLI/malformed frames, multi-COMM preservation, RIFF & FLAC hardening."""
    from mashup_studio.exporters import _encode_synchsafe

    # 1. ID3v2.3 tag-level unsynchronisation (flags=0x80) with 0xFF 0x00 inside UTF-16LE BOM
    raw_v23 = build_id3v2_tag(
        ExportMetadata(
            title="Unsync Title",
            artist="Artist",
            comment="User Note",
            id3_version=Id3Version.ID3V2_3,
        ),
    )
    body_v23 = raw_v23[10:]
    # Apply ID3v2.3 unsynchronisation (insert 0x00 after every 0xFF)
    unsync_body = bytearray()
    for byte in body_v23:
        unsync_body.append(byte)
        if byte == 0xFF:
            unsync_body.append(0x00)
    v23_unsync = b"ID3\x03\x00\x80" + _encode_synchsafe(len(unsync_body)) + bytes(unsync_body)
    parsed_v23 = parse_id3v2_tag(v23_unsync)
    assert parsed_v23.frames["TIT2"] == "Unsync Title"
    assert parsed_v23.frames["COMM"] == "User Note"

    # 2. ID3v2.4 frame-level Data Length Indicator (flags2=0x01) + multiple COMM frames
    payload_tit2 = b"\x03DLI Track"
    dli_body = _encode_synchsafe(len(payload_tit2)) + payload_tit2
    frame_tit2 = b"TIT2" + _encode_synchsafe(len(dli_body)) + b"\x00\x01" + dli_body
    comm_user = b"\x03eng\x00Main Comment"
    comm_itunes = b"\x03engiTunNORM\x00 00000100"
    frame_comm1 = b"COMM" + _encode_synchsafe(len(comm_user)) + b"\x00\x00" + comm_user
    frame_comm2 = b"COMM" + _encode_synchsafe(len(comm_itunes)) + b"\x00\x00" + comm_itunes
    v24_body = frame_tit2 + frame_comm1 + frame_comm2
    v24_tag = b"ID3\x04\x00\x00" + _encode_synchsafe(len(v24_body)) + v24_body
    parsed_v24 = parse_id3v2_tag(v24_tag)
    assert parsed_v24.frames["TIT2"] == "DLI Track"
    assert parsed_v24.frames["COMM"] == "Main Comment"
    assert parsed_v24.frames["COMM:iTunNORM"] == " 00000100"

    # 3. Corrupt ID3v2.4 extended header (ext_size=4 < 6) raises AudioProcessingError
    bad_ext = b"ID3\x04\x00\x40" + _encode_synchsafe(6) + _encode_synchsafe(4) + b"\x00\x00"
    with pytest.raises(AudioProcessingError, match="extended header"):
        parse_id3v2_tag(bad_ext)

    # 4. Truncated ID3 frame payload raises AudioProcessingError
    trunc_frame = b"TIT2" + _encode_synchsafe(50) + b"\x00\x00" + b"\x03short"
    trunc_tag = b"ID3\x04\x00\x00" + _encode_synchsafe(len(trunc_frame)) + trunc_frame
    with pytest.raises(AudioProcessingError, match="Truncated ID3v2 frame"):
        parse_id3v2_tag(trunc_tag)

    # 5. Malformed UTF-8 in ID3v2.4 text frame raises AudioProcessingError (not UnicodeDecodeError)
    bad_utf8_frame = b"TIT2" + _encode_synchsafe(3) + b"\x00\x00" + b"\x03\xff\xfe"
    bad_utf8_tag = b"ID3\x04\x00\x00" + _encode_synchsafe(len(bad_utf8_frame)) + bad_utf8_frame
    with pytest.raises(AudioProcessingError, match=r"(?i)utf-8"):
        parse_id3v2_tag(bad_utf8_tag)

    # 6. RIFF WAV chunk whose size exceeds RIFF declared_end raises AudioProcessingError
    bad_wav = tmp_path / "bad_riff.wav"
    # Declared RIFF size = 20 (ends at byte 28), inner junk chunk claims 100 bytes
    bad_wav.write_bytes(
        b"RIFF" + struct.pack("<I", 20) + b"WAVE" + b"JUNK" + struct.pack("<I", 100) + b"\x00" * 8
    )
    with pytest.raises(AudioProcessingError, match="exceeds"):
        read_wav_metadata(bad_wav)

    # 7. FLAC Vorbis comment with malformed UTF-8 raises AudioProcessingError
    bad_flac = tmp_path / "bad_vorbis.flac"
    vendor = b"test"
    bad_comment = b"TITLE=\xff\xfe"
    vc_payload = (
        struct.pack("<I", len(vendor))
        + vendor
        + struct.pack("<I", 1)
        + struct.pack("<I", len(bad_comment))
        + bad_comment
    )
    # Minimal STREAMINFO (34 bytes) + last VORBIS_COMMENT block (type 4 | 0x80)
    streaminfo_hdr = bytes([0, 0, 0, 34]) + (b"\x00" * 34)
    vc_hdr = bytes([0x84]) + len(vc_payload).to_bytes(3, "big") + vc_payload
    bad_flac.write_bytes(b"fLaC" + streaminfo_hdr + vc_hdr)
    with pytest.raises(AudioProcessingError, match=r"(?i)utf-8"):
        read_flac_vorbis_comments(bad_flac)


def test_m12_multitrack_phrase_shift_loop_validation_and_duration_clamping(tmp_path: Path) -> None:
    """M-12: Multi-track phrase shift, missing loop_length_beats rejection, & duration clamping."""
    sr = 48_000
    total_frames = sr * 10
    wav_path = tmp_path / "m12.wav"
    soundfile.write(str(wav_path), np.zeros((sr * 8, 2), dtype=np.float32), sr)

    beats = tuple(
        BeatMarker(
            time_seconds=0.5 * i,
            sample_frame=round(0.5 * i * sr),
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95,
        )
        for i in range(20)
    )
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    # Track 1 has the beat grid (no phrases), placed at timeline_offset +0.5 s
    trk1 = SourceTrackRef(
        track_id="trk-grid",
        audio_sha256="3" * 64,
        original_filename="grid.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=grid,
    )
    # Track 2 has phrases (starting at Bar 1 = 2.0 s), placed at timeline_offset +2.0 s
    trk2 = SourceTrackRef(
        track_id="trk-phrases",
        audio_sha256="4" * 64,
        original_filename="phrases.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=grid,
        phrases=(
            PhraseSegment(
                label=PhraseLabel.CHORUS,
                start_seconds=2.0,
                end_seconds=4.0,
                start_frame=2 * sr,
                end_frame=4 * sr,
                start_bar=1,
                end_bar=2,
                confidence=0.95,
                snapped_to_downbeat=True,
            ),
        ),
    )
    clip1 = StemClip(
        clip_id="c-grid",
        track_id="trk-grid",
        stem_kind=StemKind.INSTRUMENTAL,
        source_in_frame=0,
        source_out_frame=total_frames,
        timeline_offset_frames=round(0.5 * sr),
    )
    clip2 = StemClip(
        clip_id="c-phrases",
        track_id="trk-phrases",
        stem_kind=StemKind.VOCALS,
        source_in_frame=0,
        source_out_frame=total_frames,
        timeline_offset_frames=round(2.0 * sr),
    )
    # Include a loop cue beyond duration_seconds to verify clamping & End > Start
    late_loop = CueMarker(
        cue_id="loop-late",
        label="LateLoop",
        position_beats=20.0,  # 10.5 s > duration_seconds=8.0 s -> clamped inside [0, 8.0]
        kind=CueKind.LOOP,
        loop_length_beats=4.0,
    )
    manifest = MashupProjectManifest(
        project_id="proj-m12",
        title="M12 MultiTrack",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(trk1, trk2),
        clips=(clip1, clip2),
        cue_markers=(late_loop,),
    )
    xml_out = tmp_path / "m12.xml"
    export_rekordbox_xml(
        xml_out,
        audio_path=wav_path,
        metadata=ExportMetadata(title="M12", artist="DJ", bpm=120.0),
        duration_seconds=8.0,
        sample_rate_hz=sr,
        manifest=manifest,
    )
    nodes = ET.parse(xml_out).getroot().findall(".//TRACK/POSITION_MARK")
    by_name = {n.attrib["Name"]: n for n in nodes}
    # Chorus phrase from Track 2 uses Track 2's +2.0 s shift (2.0 + 2.0 == 4.0 s, NOT 2.5 s!)
    assert float(by_name["Chorus Drop"].attrib["Start"]) == pytest.approx(4.0, abs=1e-3)
    # LateLoop is clamped to <= duration_seconds (8.0) and strictly satisfies End > Start
    loop_node = by_name["LateLoop"]
    loop_start = float(loop_node.attrib["Start"])
    loop_end = float(loop_node.attrib["End"])
    assert 0.0 <= loop_start < loop_end <= 8.0

    # CueKind.LOOP without loop_length_beats raises ContractValidationError
    bad_loop_manifest = MashupProjectManifest(
        project_id="proj-m12-bad-loop",
        title="M12 Bad Loop",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(trk1,),
        cue_markers=(
            CueMarker(
                cue_id="bad-loop",
                label="NoLenLoop",
                position_beats=4.0,
                kind=CueKind.LOOP,
                loop_length_beats=None,
            ),
        ),
    )
    with pytest.raises(ContractValidationError, match="loop_length_beats"):
        export_rekordbox_xml(
            tmp_path / "m12_bad.xml",
            audio_path=wav_path,
            metadata=ExportMetadata(title="M12 Bad", artist="DJ", bpm=120.0),
            duration_seconds=8.0,
            sample_rate_hz=sr,
            manifest=bad_loop_manifest,
        )


def test_pass2_trimmed_clip_aligns_cues_and_phrases_to_shifted_tempo_grid(
    tmp_path: Path,
) -> None:
    """Pass-2 #1: 0.25s and 8.0s trimmed clips align CueMarkers & PhraseSegments to TEMPO grid."""
    sr = 48_000
    total_frames = sr * 30
    wav_path = tmp_path / "trim_sync.wav"
    soundfile.write(str(wav_path), np.zeros((sr * 24, 2), dtype=np.float32), sr)

    # 120 BPM constant grid: 0.5 s/beat, 2.0 s/bar (60 beats = 30.0 s)
    beats = tuple(
        BeatMarker(
            time_seconds=0.5 * i,
            sample_frame=round(0.5 * i * sr),
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95,
        )
        for i in range(60)
    )
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    phrases = (
        PhraseSegment(
            label=PhraseLabel.INTRO,
            start_seconds=0.0,
            end_seconds=8.0,
            start_frame=0,
            end_frame=round(8.0 * sr),
            start_bar=0,
            end_bar=4,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.DROP,
            start_seconds=8.0,
            end_seconds=16.0,
            start_frame=round(8.0 * sr),
            end_frame=round(16.0 * sr),
            start_bar=4,
            end_bar=8,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.BREAKDOWN,
            start_seconds=16.0,
            end_seconds=24.0,
            start_frame=round(16.0 * sr),
            end_frame=round(24.0 * sr),
            start_bar=8,
            end_bar=12,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
    )
    track = SourceTrackRef(
        track_id="trk-trim-sync",
        audio_sha256="5" * 64,
        original_filename="trim_sync.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=grid,
        phrases=phrases,
    )
    meta = ExportMetadata(title="Trim Sync", artist="DJ", bpm=120.0)

    # --- Case A: 0.25 s trim (mid-beat 1 -> TEMPO Inizio=0.250, Battito=2) ---
    cues_a = (
        CueMarker(cue_id="c-bar1", label="Bar1Pre", position_beats=0.0, kind=CueKind.HOT_CUE),
        CueMarker(cue_id="c-bar2", label="Bar2Cue", position_beats=4.0, kind=CueKind.HOT_CUE),
        CueMarker(cue_id="c-bar3", label="Bar3Cue", position_beats=8.0, kind=CueKind.HOT_CUE),
    )
    manifest_025 = MashupProjectManifest(
        project_id="proj-trim-025",
        title="Trim 0.25s",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-025",
                track_id="trk-trim-sync",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(0.25 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
        cue_markers=cues_a,
    )
    xml_025 = tmp_path / "trim_025.xml"
    export_rekordbox_xml(
        xml_025,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=24.0,
        sample_rate_hz=sr,
        manifest=manifest_025,
    )
    root_025 = ET.parse(xml_025).getroot()
    tempos_025 = root_025.findall(".//TRACK/TEMPO")
    assert len(tempos_025) == 1
    inizio_025 = float(tempos_025[0].attrib["Inizio"])
    assert inizio_025 == pytest.approx(0.25, abs=1e-3)
    assert tempos_025[0].attrib["Battito"] == "2"

    marks_025 = {
        n.attrib["Name"]: float(n.attrib["Start"])
        for n in root_025.findall(".//TRACK/POSITION_MARK")
    }
    # Pre-trim Bar1 cue & active Intro phrase clamp to 0.000
    assert marks_025["Bar1Pre"] == pytest.approx(0.0, abs=1e-3)
    assert marks_025["Intro"] == pytest.approx(0.0, abs=1e-3)
    # Post-trim cues & phrases align to exact shifted grid (0.25 + k*0.5), NOT unshifted!
    assert marks_025["Bar2Cue"] == pytest.approx(1.75, abs=1e-3)
    assert marks_025["Bar3Cue"] == pytest.approx(3.75, abs=1e-3)
    assert marks_025["Chorus Drop"] == pytest.approx(7.75, abs=1e-3)
    assert marks_025["Breakdown"] == pytest.approx(15.75, abs=1e-3)
    for name in ("Bar2Cue", "Bar3Cue", "Chorus Drop", "Breakdown"):
        beats_from_grid = (marks_025[name] - inizio_025) / 0.5
        assert beats_from_grid == pytest.approx(round(beats_from_grid), abs=1e-3)

    # --- Case B: 8.0 s intro trim (4 full bars trimmed -> TEMPO Inizio=0.000, Battito=1) ---
    cues_b = (
        CueMarker(cue_id="c-bar5", label="Bar5DropCue", position_beats=16.0, kind=CueKind.HOT_CUE),
        CueMarker(cue_id="c-bar6", label="Bar6Cue", position_beats=20.0, kind=CueKind.HOT_CUE),
    )
    manifest_8s = MashupProjectManifest(
        project_id="proj-trim-8s",
        title="Trim 8.0s",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-8s",
                track_id="trk-trim-sync",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(8.0 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
        cue_markers=cues_b,
    )
    xml_8s = tmp_path / "trim_8s.xml"
    export_rekordbox_xml(
        xml_8s,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=22.0,
        sample_rate_hz=sr,
        manifest=manifest_8s,
    )
    root_8s = ET.parse(xml_8s).getroot()
    tempos_8s = root_8s.findall(".//TRACK/TEMPO")
    assert len(tempos_8s) == 1
    assert float(tempos_8s[0].attrib["Inizio"]) == pytest.approx(0.0, abs=1e-3)
    assert tempos_8s[0].attrib["Battito"] == "1"

    marks_8s = {
        n.attrib["Name"]: float(n.attrib["Start"])
        for n in root_8s.findall(".//TRACK/POSITION_MARK")
    }
    # Fully pre-trim Intro (0.0..8.0 s -> shifted end == 0.0) must be skipped cleanly!
    assert "Intro" not in marks_8s
    assert marks_8s["Bar5DropCue"] == pytest.approx(0.0, abs=1e-3)
    assert marks_8s["Bar6Cue"] == pytest.approx(2.0, abs=1e-3)
    assert marks_8s["Chorus Drop"] == pytest.approx(0.0, abs=1e-3)
    assert marks_8s["Breakdown"] == pytest.approx(8.0, abs=1e-3)


def test_pass2_tempo_automation_on_trimmed_clip_aligns_tempo_cues_and_phrases(
    tmp_path: Path,
) -> None:
    """Pass-2 #2: Trimmed tempo_automation avoids beats_to_advance shift and syncs marks."""
    sr = 48_000
    total_frames = sr * 20
    wav_path = tmp_path / "ta_trim.wav"
    soundfile.write(str(wav_path), np.zeros((sr * 15, 2), dtype=np.float32), sr)

    beats = tuple(
        BeatMarker(
            time_seconds=0.5 * i,
            sample_frame=round(0.5 * i * sr),
            beat_in_bar=(i % 4) + 1,
            bar_index=i // 4,
            is_downbeat=(i % 4) == 0,
            confidence=0.95,
        )
        for i in range(40)
    )
    grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
    )
    phrases = (
        PhraseSegment(
            label=PhraseLabel.DROP,
            start_seconds=2.0,
            end_seconds=4.0,
            start_frame=round(2.0 * sr),
            end_frame=round(4.0 * sr),
            start_bar=1,
            end_bar=2,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
        PhraseSegment(
            label=PhraseLabel.BREAKDOWN,
            start_seconds=4.0,
            end_seconds=6.0,
            start_frame=round(4.0 * sr),
            end_frame=round(6.0 * sr),
            start_bar=2,
            end_bar=3,
            confidence=0.95,
            snapped_to_downbeat=True,
        ),
    )
    track = SourceTrackRef(
        track_id="trk-ta-trim",
        audio_sha256="6" * 64,
        original_filename="ta_trim.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        channels=2,
        beat_grid=grid,
        phrases=phrases,
    )
    meta = ExportMetadata(title="TA Trim", artist="DJ", bpm=120.0)

    # Case 1: 0.25 s trim with automation changes at beat 4 (140 BPM) and beat 8 (150 BPM).
    # Beat 1 -> 0.250 s (120 BPM, Battito=2)
    # Beat 4 -> -0.25 + 4*0.5 = 1.750 s (140 BPM, Battito=1)
    # Beat 8 -> 1.75 + 4*(60/140) = 3.464 s (150 BPM, Battito=1)
    manifest1 = MashupProjectManifest(
        project_id="proj-ta-trim-1",
        title="TA Trim 1",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tempo_automation=(
            TempoAutomationPoint(position_beats=4.0, bpm=140.0),
            TempoAutomationPoint(position_beats=8.0, bpm=150.0),
        ),
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-ta-1",
                track_id="trk-ta-trim",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(0.25 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
        cue_markers=(
            CueMarker(cue_id="c4", label="Beat4Cue", position_beats=4.0, kind=CueKind.HOT_CUE),
            CueMarker(cue_id="c8", label="Beat8Cue", position_beats=8.0, kind=CueKind.HOT_CUE),
            CueMarker(cue_id="c12", label="Beat12Cue", position_beats=12.0, kind=CueKind.HOT_CUE),
        ),
    )
    xml1 = tmp_path / "ta_trim_1.xml"
    export_rekordbox_xml(
        xml1,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=12.0,
        sample_rate_hz=sr,
        manifest=manifest1,
    )
    root1 = ET.parse(xml1).getroot()
    tempos1 = [
        (float(n.attrib["Inizio"]), float(n.attrib["Bpm"]), int(n.attrib["Battito"]))
        for n in root1.findall(".//TRACK/TEMPO")
    ]
    expected_beat8_sec = round(1.75 + 4.0 * (60.0 / 140.0), 3)
    expected_beat12_sec = round(1.75 + 4.0 * (60.0 / 140.0) + 4.0 * (60.0 / 150.0), 3)
    assert len(tempos1) == 3
    for (got_sec, got_bpm, got_bat), (exp_sec, exp_bpm, exp_bat) in zip(
        tempos1,
        [(0.25, 120.0, 2), (1.75, 140.0, 1), (expected_beat8_sec, 150.0, 1)],
        strict=True,
    ):
        assert got_sec == pytest.approx(exp_sec, abs=1e-3)
        assert got_bpm == pytest.approx(exp_bpm, abs=1e-2)
        assert got_bat == exp_bat
    marks1 = {
        n.attrib["Name"]: float(n.attrib["Start"]) for n in root1.findall(".//TRACK/POSITION_MARK")
    }
    assert marks1["Beat4Cue"] == pytest.approx(1.75, abs=1e-3)
    assert marks1["Chorus Drop"] == pytest.approx(1.75, abs=1e-3)
    assert marks1["Beat8Cue"] == pytest.approx(expected_beat8_sec, abs=1e-3)
    assert marks1["Breakdown"] == pytest.approx(expected_beat8_sec, abs=1e-3)
    assert marks1["Beat12Cue"] == pytest.approx(expected_beat12_sec, abs=1e-3)

    # Case 2: Automation point strictly BEFORE 0.0 (raw_origin=-2.25s; beat 4 at -0.25s @ 150 BPM).
    # First beat >= 0 is beat 5 at -0.25 + 0.40 = 0.150 s (150 BPM, Battito=2),
    # followed by beat 8 at -0.25 + 4*0.40 = 1.350 s (140 BPM, Battito=1).
    manifest2 = MashupProjectManifest(
        project_id="proj-ta-trim-2",
        title="TA Trim PreZero",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tempo_automation=(
            TempoAutomationPoint(position_beats=4.0, bpm=150.0),
            TempoAutomationPoint(position_beats=8.0, bpm=140.0),
        ),
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-ta-2",
                track_id="trk-ta-trim",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(2.25 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
        cue_markers=(
            CueMarker(cue_id="c5", label="Beat5Cue", position_beats=5.0, kind=CueKind.HOT_CUE),
            CueMarker(cue_id="c8b", label="Beat8CueB", position_beats=8.0, kind=CueKind.HOT_CUE),
        ),
    )
    xml2 = tmp_path / "ta_trim_2.xml"
    export_rekordbox_xml(
        xml2,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=12.0,
        sample_rate_hz=sr,
        manifest=manifest2,
    )
    root2 = ET.parse(xml2).getroot()
    tempos2 = [
        (float(n.attrib["Inizio"]), float(n.attrib["Bpm"]), int(n.attrib["Battito"]))
        for n in root2.findall(".//TRACK/TEMPO")
    ]
    assert len(tempos2) == 2
    for (got_sec, got_bpm, got_bat), (exp_sec, exp_bpm, exp_bat) in zip(
        tempos2,
        [(0.15, 150.0, 2), (1.35, 140.0, 1)],
        strict=True,
    ):
        assert got_sec == pytest.approx(exp_sec, abs=1e-3)
        assert got_bpm == pytest.approx(exp_bpm, abs=1e-2)
        assert got_bat == exp_bat
    marks2 = {
        n.attrib["Name"]: float(n.attrib["Start"]) for n in root2.findall(".//TRACK/POSITION_MARK")
    }
    assert marks2["Beat5Cue"] == pytest.approx(0.15, abs=1e-3)
    assert marks2["Beat8CueB"] == pytest.approx(1.35, abs=1e-3)

    # Case 3: Automation point landing in 0.0 <= sec < origin_sec (0.125 s < 0.250 s) stays ordered.
    manifest3 = MashupProjectManifest(
        project_id="proj-ta-trim-3",
        title="TA Trim EarlyPos",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tempo_automation=(
            TempoAutomationPoint(position_beats=0.75, bpm=150.0),
            TempoAutomationPoint(position_beats=4.0, bpm=140.0),
        ),
        tracks=(track,),
        clips=(
            StemClip(
                clip_id="clip-ta-3",
                track_id="trk-ta-trim",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(0.25 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
    )
    xml3 = tmp_path / "ta_trim_3.xml"
    export_rekordbox_xml(
        xml3,
        audio_path=wav_path,
        metadata=meta,
        duration_seconds=12.0,
        sample_rate_hz=sr,
        manifest=manifest3,
    )
    tempos3 = [
        (float(n.attrib["Inizio"]), float(n.attrib["Bpm"]))
        for n in ET.parse(xml3).getroot().findall(".//TRACK/TEMPO")
    ]
    assert [t[0] for t in tempos3] == sorted(t[0] for t in tempos3)
    assert all(t[0] >= 0.0 for t in tempos3)
    assert len(tempos3) == 2
    for (got_sec, got_bpm), (exp_sec, exp_bpm) in zip(
        tempos3,
        [(0.125, 150.0), (1.425, 140.0)],
        strict=True,
    ):
        assert got_sec == pytest.approx(exp_sec, abs=1e-3)
        assert got_bpm == pytest.approx(exp_bpm, abs=1e-2)


def test_pass3_variable_tempo_mid_beat_trim_cross_track_phrases_and_subbar_phrases(
    tmp_path: Path,
) -> None:
    """Pass-3 #5, #6, #7: Variable-tempo mid-beat trim, cross-track phrases, sub-bar phrases."""
    sr = 48_000
    wav_path = tmp_path / "pass3_rb.wav"
    soundfile.write(str(wav_path), np.zeros((sr * 20, 2), dtype=np.float32), sr)

    # --- Finding 5: Mid-beat variable-tempo trim (visible beats AND deep pre-zero fallback) ---
    beat_times = [0.0]
    for bpm_seg, count in ((120.0, 4), (150.0, 4)):
        dt = 60.0 / bpm_seg
        for _ in range(count):
            beat_times.append(beat_times[-1] + dt)
    # beat_times: [0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 2.8, 3.2, 3.6]
    var_beats = tuple(
        BeatMarker(
            sample_frame=round(t_sec * sr),
            time_seconds=t_sec,
            bar_index=i // 4,
            beat_in_bar=(i % 4) + 1,
            is_downbeat=(i % 4 == 0),
        )
        for i, t_sec in enumerate(beat_times)
    )
    total_frames = sr * 12
    var_grid = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=120.0,
        beats=var_beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
        is_variable_tempo=True,
    )
    var_track = SourceTrackRef(
        track_id="trk-var-mid",
        audio_sha256="7" * 64,
        original_filename="var_mid.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        beat_grid=var_grid,
    )
    meta_var = ExportMetadata(title="Var Mid Trim", artist="DJ", bpm=120.0)

    # Case 5a: Mid-beat trim at source_in=0.75 s (halfway between beat 1 @ 0.5s & beat 2 @ 1.0s)
    # First visible beat is beat 2 at 0.250 s (120 BPM, Battito=3), then beat 4 at 1.250 s
    # (150 BPM, Battito=1). Cue at beat 2 must align exactly to 0.250 s!
    manifest_5a = MashupProjectManifest(
        project_id="proj-p3-5a",
        title="Var Mid 5a",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(var_track,),
        clips=(
            StemClip(
                clip_id="clip-5a",
                track_id="trk-var-mid",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(0.75 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
        cue_markers=(
            CueMarker(cue_id="c2", label="Beat2Cue", position_beats=2.0, kind=CueKind.HOT_CUE),
            CueMarker(cue_id="c4", label="Beat4Cue", position_beats=4.0, kind=CueKind.HOT_CUE),
        ),
    )
    xml_5a = tmp_path / "p3_5a.xml"
    export_rekordbox_xml(
        xml_5a,
        audio_path=wav_path,
        metadata=meta_var,
        duration_seconds=10.0,
        sample_rate_hz=sr,
        manifest=manifest_5a,
    )
    root_5a = ET.parse(xml_5a).getroot()
    tempos_5a = [
        (float(n.attrib["Inizio"]), float(n.attrib["Bpm"]), int(n.attrib["Battito"]))
        for n in root_5a.findall(".//TRACK/TEMPO")
    ]
    assert len(tempos_5a) == 2
    for (got_sec, got_bpm, got_bat), (exp_sec, exp_bpm, exp_bat) in zip(
        tempos_5a,
        [(0.25, 120.0, 3), (1.25, 150.0, 1)],
        strict=True,
    ):
        assert got_sec == pytest.approx(exp_sec, abs=1e-3)
        assert got_bpm == pytest.approx(exp_bpm, abs=1e-2)
        assert got_bat == exp_bat
    marks_5a = {
        n.attrib["Name"]: float(n.attrib["Start"])
        for n in root_5a.findall(".//TRACK/POSITION_MARK")
    }
    assert marks_5a["Beat2Cue"] == pytest.approx(0.25, abs=1e-3)
    assert marks_5a["Beat4Cue"] == pytest.approx(1.25, abs=1e-3)

    # Case 5b: Deep trim past ALL beats (source_in=3.85 s; last b0 is beat 7 at 3.2 s, Battito=4,
    # 150 BPM -> dt=0.4s -> pre_sec=-0.65s -> advances 2 whole beats to +0.150 s, Battito=2).
    manifest_5b = MashupProjectManifest(
        project_id="proj-p3-5b",
        title="Var Mid 5b",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(var_track,),
        clips=(
            StemClip(
                clip_id="clip-5b",
                track_id="trk-var-mid",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(3.85 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
    )
    xml_5b = tmp_path / "p3_5b.xml"
    export_rekordbox_xml(
        xml_5b,
        audio_path=wav_path,
        metadata=meta_var,
        duration_seconds=10.0,
        sample_rate_hz=sr,
        manifest=manifest_5b,
    )
    tempos_5b = [
        (float(n.attrib["Inizio"]), float(n.attrib["Bpm"]), int(n.attrib["Battito"]))
        for n in ET.parse(xml_5b).getroot().findall(".//TRACK/TEMPO")
    ]
    assert len(tempos_5b) == 1
    assert tempos_5b[0][0] == pytest.approx(0.15, abs=1e-3)
    assert tempos_5b[0][1] == pytest.approx(150.0, abs=1e-2)
    assert tempos_5b[0][2] == 2

    # --- Finding 6: Cross-track phrases (Track A has beat_grid, Track B has beat_grid=None) ---
    # Track A has a 3/4 variable-tempo BeatGrid with first_downbeat=2.0 s, slip=+0.5 s, no phrases.
    # Track B has beat_grid=None, phrases at bars 0..4 and 4..8, placed at timeline_offset=4.0 s.
    # Track B's phrases must use 4/4 from Track B's own phrase_shift_sec (4.0 s), NEVER inheriting
    # Track A's 3/4 meter, slip, variable grid, or bar1_origin_sec!
    grid_a_beats = tuple(
        BeatMarker(
            sample_frame=round((2.0 + 0.5 * i) * sr),
            time_seconds=2.0 + 0.5 * i,
            bar_index=i // 3,
            beat_in_bar=(i % 3) + 1,
            is_downbeat=(i % 3 == 0),
        )
        for i in range(18)
    )
    grid_a = BeatGrid(
        sample_rate_hz=sr,
        total_frames=sr * 20,
        nominal_bpm=120.0,
        beats=grid_a_beats,
        beats_per_bar=3,
        first_downbeat_frame=round(2.0 * sr),
        slip_offset_frames=round(0.5 * sr),
        is_variable_tempo=True,
    )
    track_a = SourceTrackRef(
        track_id="trk-a-grid",
        audio_sha256="8" * 64,
        original_filename="track_a.wav",
        duration_frames=sr * 20,
        sample_rate_hz=sr,
        beat_grid=grid_a,
        phrases=(),
    )
    track_b = SourceTrackRef(
        track_id="trk-b-phrases",
        audio_sha256="9" * 64,
        original_filename="track_b.wav",
        duration_frames=sr * 20,
        sample_rate_hz=sr,
        beat_grid=None,
        phrases=(
            PhraseSegment(
                label=PhraseLabel.INTRO,
                start_seconds=0.0,
                end_seconds=8.0,
                start_frame=0,
                end_frame=sr * 8,
                start_bar=0,
                end_bar=4,
                confidence=0.95,
                snapped_to_downbeat=True,
            ),
            PhraseSegment(
                label=PhraseLabel.DROP,
                start_seconds=8.0,
                end_seconds=16.0,
                start_frame=sr * 8,
                end_frame=sr * 16,
                start_bar=4,
                end_bar=8,
                confidence=0.95,
                snapped_to_downbeat=True,
            ),
        ),
    )
    manifest_6 = MashupProjectManifest(
        project_id="proj-p3-6",
        title="Cross Track Phrases",
        sample_rate_hz=sr,
        master_bpm=120.0,
        tracks=(track_a, track_b),
        clips=(
            StemClip(
                clip_id="clip-a",
                track_id="trk-a-grid",
                stem_kind=StemKind.DRUMS,
                source_in_frame=0,
                source_out_frame=sr * 15,
                timeline_offset_frames=sr * 1,
            ),
            StemClip(
                clip_id="clip-b",
                track_id="trk-b-phrases",
                stem_kind=StemKind.VOCALS,
                source_in_frame=0,
                source_out_frame=sr * 16,
                timeline_offset_frames=sr * 4,
            ),
        ),
    )
    xml_6 = tmp_path / "p3_6.xml"
    export_rekordbox_xml(
        xml_6,
        audio_path=wav_path,
        metadata=ExportMetadata(title="Cross Track", artist="DJ", bpm=120.0),
        duration_seconds=20.0,
        sample_rate_hz=sr,
        manifest=manifest_6,
    )
    marks_6 = {
        n.attrib["Name"]: float(n.attrib["Start"])
        for n in ET.parse(xml_6).getroot().findall(".//TRACK/POSITION_MARK")
    }
    assert marks_6["Intro"] == pytest.approx(4.0, abs=1e-3)
    assert marks_6["Chorus Drop"] == pytest.approx(12.0, abs=1e-3)

    # --- Finding 7: Sub-bar PhraseSegment (end_bar == start_bar) on variable-tempo grid ---
    subbar_phrase = PhraseSegment(
        label=PhraseLabel.INTRO,
        start_seconds=0.0,
        end_seconds=1.0,
        start_frame=0,
        end_frame=sr,
        start_bar=0,
        end_bar=0,
        confidence=0.9,
        snapped_to_downbeat=True,
    )

    # Case 7a: nominal_bpm=140 > average_bpm=100 (1.4x ratio) with source_in=1.2 s:
    # Unstretched phrase end is 1.0 - 1.2 = -0.2 s <= 0 -> MUST be skipped!
    grid_7a = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=140.0,
        beats=var_beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
        is_variable_tempo=True,
    )
    track_7a = SourceTrackRef(
        track_id="trk-7a",
        audio_sha256="a" * 64,
        original_filename="subbar_7a.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        beat_grid=grid_7a,
        phrases=(subbar_phrase,),
    )
    manifest_7a = MashupProjectManifest(
        project_id="proj-p3-7a",
        title="Subbar Skip",
        sample_rate_hz=sr,
        master_bpm=100.0,
        tracks=(track_7a,),
        clips=(
            StemClip(
                clip_id="clip-7a",
                track_id="trk-7a",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(1.2 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
    )
    xml_7a = tmp_path / "p3_7a.xml"
    export_rekordbox_xml(
        xml_7a,
        audio_path=wav_path,
        metadata=ExportMetadata(title="Subbar Skip", artist="DJ", bpm=100.0),
        duration_seconds=10.0,
        sample_rate_hz=sr,
        manifest=manifest_7a,
    )
    marks_7a = [
        n.attrib["Name"] for n in ET.parse(xml_7a).getroot().findall(".//TRACK/POSITION_MARK")
    ]
    assert "Intro" not in marks_7a

    # Case 7b: nominal_bpm=80 < average_bpm=140 (0.57x ratio) with source_in=0.8 s:
    # Unstretched phrase end is 1.0 - 0.8 = +0.2 s > 0 -> MUST be kept at Start=0.0!
    grid_7b = BeatGrid(
        sample_rate_hz=sr,
        total_frames=total_frames,
        nominal_bpm=80.0,
        beats=var_beats,
        beats_per_bar=4,
        first_downbeat_frame=0,
        is_variable_tempo=True,
    )
    track_7b = SourceTrackRef(
        track_id="trk-7b",
        audio_sha256="b" * 64,
        original_filename="subbar_7b.wav",
        duration_frames=total_frames,
        sample_rate_hz=sr,
        beat_grid=grid_7b,
        phrases=(subbar_phrase,),
    )
    manifest_7b = MashupProjectManifest(
        project_id="proj-p3-7b",
        title="Subbar Keep",
        sample_rate_hz=sr,
        master_bpm=140.0,
        tracks=(track_7b,),
        clips=(
            StemClip(
                clip_id="clip-7b",
                track_id="trk-7b",
                stem_kind=StemKind.FULL_MIX,
                source_in_frame=round(0.8 * sr),
                source_out_frame=total_frames,
                timeline_offset_frames=0,
            ),
        ),
    )
    xml_7b = tmp_path / "p3_7b.xml"
    export_rekordbox_xml(
        xml_7b,
        audio_path=wav_path,
        metadata=ExportMetadata(title="Subbar Keep", artist="DJ", bpm=140.0),
        duration_seconds=10.0,
        sample_rate_hz=sr,
        manifest=manifest_7b,
    )
    marks_7b = {
        n.attrib["Name"]: float(n.attrib["Start"])
        for n in ET.parse(xml_7b).getroot().findall(".//TRACK/POSITION_MARK")
    }
    assert marks_7b["Intro"] == pytest.approx(0.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Slice B Regression Tests (B-EX-1 .. B-EX-3)
# ---------------------------------------------------------------------------


def test_b_ex_1_export_mp3_320_cbr_handles_relative_filename_with_colons(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-EX-1: Relative output MP3 filename containing colons encodes cleanly via file: URL."""
    monkeypatch.chdir(tmp_path)
    audio = _synth_stereo_audio(duration_seconds=0.5, sample_rate_hz=SR)
    meta = ExportMetadata(
        title="Midnight 12:30 Mashup",
        artist="DJ Colon",
        bpm=126.0,
        camelot_key=CamelotKey.parse("8A"),
    )
    rel_mp3 = Path("12:30_mashup.mp3")
    out = export_mp3_320_cbr(audio, rel_mp3, SR, meta)
    assert out == rel_mp3
    assert rel_mp3.is_file()
    assert rel_mp3.stat().st_size > 1_000

    tags = read_id3v2_tags(rel_mp3)
    assert tags["TIT2"] == "Midnight 12:30 Mashup"
    assert tags["TPE1"] == "DJ Colon"
    assert tags["TBPM"] == "126"


def test_b_ex_2_export_rekordbox_xml_sanitizes_xml_control_characters(tmp_path: Path) -> None:
    """B-EX-2: Illegal XML 1.0 control characters are stripped so Rekordbox XML is well-formed."""
    audio_path = tmp_path / "clean.wav"
    soundfile.write(str(audio_path), _synth_stereo_audio(0.25, SR), SR, subtype="PCM_24")
    xml_path = tmp_path / "sanitized.xml"
    meta = ExportMetadata(
        title="Drop\x00\x07\x0b\x0c\x1f\x7fTitle",
        artist="DJ\x01\x08Mix",
        album="Set\x0e2026",
        comment="Line1\x02\x1b\tOK\nLine2",
        bpm=128.0,
    )
    cues = (
        CueMarker(
            cue_id="cue-ctrl",
            label="Chorus\x00\x07\x1f\x7fDrop",
            position_beats=4.0,
            kind=CueKind.HOT_CUE,
            color_hex="#FF0000",
        ),
    )

    export_rekordbox_xml(
        xml_path,
        audio_path=audio_path,
        metadata=meta,
        duration_seconds=16.0,
        sample_rate_hz=SR,
        cue_markers=cues,
    )

    # Must parse cleanly as well-formed XML 1.0 via both ElementTree and pyrekordbox
    root = ET.parse(xml_path).getroot()
    track = root.find(".//COLLECTION/TRACK")
    assert track is not None
    assert track.attrib["Name"] == "DropTitle"
    assert track.attrib["Artist"] == "DJMix"
    assert track.attrib["Album"] == "Set2026"
    assert track.attrib["Comments"] == "Line1\tOK\nLine2"

    marks = track.findall("POSITION_MARK")
    assert any(m.attrib["Name"] == "ChorusDrop" for m in marks)
    parsed_rb = RekordboxXml(xml_path)
    assert len(parsed_rb.get_tracks()) == 1


def test_b_ex_3_export_rekordbox_xml_rejects_invalid_duration_seconds(tmp_path: Path) -> None:
    """B-EX-3: export_rekordbox_xml rejects bool, NaN, Inf, and <= 0 duration_seconds."""
    audio_path = tmp_path / "dur.wav"
    xml_path = tmp_path / "dur.xml"
    meta = ExportMetadata(title="Dur Test", artist="DJ", bpm=128.0)

    for bad_dur in (True, False, 0.0, -1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ContractValidationError, match="duration_seconds"):
            export_rekordbox_xml(
                xml_path,
                audio_path=audio_path,
                metadata=meta,
                duration_seconds=bad_dur,
                sample_rate_hz=SR,
            )


def test_p2_b_8_xml_sanitizer_strips_surrogates_and_noncharacters(tmp_path: Path) -> None:
    """P2-B-8: _XML_ILLEGAL_CONTROL_RE strips UTF-16 surrogates and U+FFFE/U+FFFF cleanly."""
    from mashup_studio.exporters import _sanitize_xml_text

    assert _sanitize_xml_text("A\ud800B\udfffC\ufffeD\uffffE\t\n\rCafé") == "ABCDE\t\n\rCafé"

    audio_path = tmp_path / "surrogate_clean.wav"
    soundfile.write(str(audio_path), _synth_stereo_audio(0.25, SR), SR, subtype="PCM_24")
    xml_path = tmp_path / "surrogate_sanitized.xml"
    meta = ExportMetadata(
        title="Mix\ud800\udfff\ufffe\uffffLive",
        artist="DJ\ud83dMix",
        album="Club\uffff2026",
        comment="OK\ufffe\tLine2",
        bpm=128.0,
    )
    export_rekordbox_xml(
        xml_path,
        audio_path=audio_path,
        metadata=meta,
        duration_seconds=8.0,
        sample_rate_hz=SR,
    )

    root = ET.parse(xml_path).getroot()
    track = root.find(".//COLLECTION/TRACK")
    assert track is not None
    assert track.attrib["Name"] == "MixLive"
    assert track.attrib["Artist"] == "DJMix"
    assert track.attrib["Album"] == "Club2026"
    assert track.attrib["Comments"] == "OK\tLine2"
    assert len(RekordboxXml(xml_path).get_tracks()) == 1
