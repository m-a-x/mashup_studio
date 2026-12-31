"""Zero-mock end-to-end tests for Native Instruments 5-stream .stem muxing."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
import soundfile

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

from mashup_studio.contracts import (
    DEFAULT_NI_STEM_SPECS,
    AudioProcessingError,
    ContractValidationError,
    StemContainerMuxer,
    StemMuxCodec,
    StemMuxRequest,
    StemTrackSpec,
)
from mashup_studio.stem_mux import (
    FfmpegStemMuxer,
    _pack_box,
    _parse_boxes,
    build_ni_stem_metadata_json,
    inject_ni_stem_atom,
    mux_stems,
    read_ni_stem_metadata,
    read_stem_container_tags,
)


def _stereo_tone(
    freq_hz: float,
    sample_rate_hz: int,
    duration_s: float = 1.0,
    amplitude: float = 0.25,
) -> NDArray[np.float32]:
    n_frames = round(sample_rate_hz * duration_s)
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate_hz)
    # Apply tiny 5 ms fade-in/out so codecs (AAC/ALAC) have clean boundaries
    fade = min(round(0.005 * sample_rate_hz), n_frames // 4)
    env = np.ones(n_frames, dtype=np.float64)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    sig = amplitude * env * np.sin(2.0 * np.pi * freq_hz * t)
    return np.ascontiguousarray(np.column_stack((sig, sig)), dtype=np.float32)


def _ffprobe_json(media_path: Path) -> dict[str, object]:
    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None, "ffprobe must be available in pixi environment"
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, dict)
    return parsed


def _decode_stream_pcm(
    media_path: Path,
    stream_index: int,
    sample_rate_hz: int,
) -> NDArray[np.float32]:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "ffmpeg must be available in pixi environment"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(media_path),
            "-map",
            f"0:a:{stream_index}",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(sample_rate_hz),
            "-ac",
            "2",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    assert raw.size > 0
    assert raw.size % 2 == 0
    return raw.reshape(-1, 2)


def _dominant_frequency_hz(stereo: NDArray[np.float32], sample_rate_hz: int) -> float:
    # Trim edges slightly to avoid AAC priming/padding silence
    n = stereo.shape[0]
    trim = min(n // 8, round(0.05 * sample_rate_hz))
    mono = stereo[trim : n - trim, 0].astype(np.float64)
    windowed = mono * np.hanning(mono.size)
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(mono.size, d=1.0 / float(sample_rate_hz))
    peak_idx = int(np.argmax(spectrum))
    return float(freqs[peak_idx])


def test_protocol_conformance_and_ni_metadata_builder() -> None:
    muxer = FfmpegStemMuxer()
    assert isinstance(muxer, StemContainerMuxer)

    raw_json = build_ni_stem_metadata_json()
    parsed = json.loads(raw_json)
    assert parsed["version"] == 1
    assert parsed["stems"] == [
        {"color": spec.color_hex, "name": spec.name} for spec in DEFAULT_NI_STEM_SPECS
    ]
    assert "compressor" in parsed["mastering_dsp"]
    assert "limiter" in parsed["mastering_dsp"]
    assert parsed["mastering_dsp"]["compressor"]["enabled"] is False
    assert parsed["mastering_dsp"]["limiter"]["enabled"] is False

    custom_specs = (
        StemTrackSpec("Perc", "#112233"),
        StemTrackSpec("Sub", "#445566"),
        StemTrackSpec("Synths", "#778899"),
        StemTrackSpec("Acapella", "#aabbcc"),
    )
    custom_parsed = json.loads(build_ni_stem_metadata_json(custom_specs))
    assert custom_parsed["stems"] == [
        {"color": "#112233", "name": "Perc"},
        {"color": "#445566", "name": "Sub"},
        {"color": "#778899", "name": "Synths"},
        {"color": "#aabbcc", "name": "Acapella"},
    ]

    with pytest.raises(AudioProcessingError, match="exactly 4"):
        build_ni_stem_metadata_json(DEFAULT_NI_STEM_SPECS[:3])


@pytest.mark.parametrize(
    ("filename", "codec", "sample_rate_hz", "aac_bitrate_kbps"),
    [
        ("club_mix.stem.mp4", StemMuxCodec.ALAC, 48_000, 256),
        ("club_mix.stem.mp4", StemMuxCodec.AAC, 44_100, 256),
        ("club_mix.stem.m4a", StemMuxCodec.ALAC, 44_100, 256),
        ("club_mix.stem.m4a", StemMuxCodec.AAC, 48_000, 320),
    ],
)
def test_mux_stems_end_to_end_ffprobe_decode_and_ni_atom(
    tmp_path: Path,
    filename: str,
    codec: StemMuxCodec,
    sample_rate_hz: int,
    aac_bitrate_kbps: int,
) -> None:
    """Mux all 5 distinct streams, verify via ffprobe, decode each stream, and check NI atom."""
    freqs = (440.0, 110.0, 220.0, 880.0, 1_760.0)
    duration_s = 1.0
    master = _stereo_tone(freqs[0], sample_rate_hz, duration_s)
    drums = _stereo_tone(freqs[1], sample_rate_hz, duration_s)
    bass = _stereo_tone(freqs[2], sample_rate_hz, duration_s)
    other = _stereo_tone(freqs[3], sample_rate_hz, duration_s)
    vocals = _stereo_tone(freqs[4], sample_rate_hz, duration_s)

    output_path = tmp_path / filename
    req = StemMuxRequest(
        output_path=output_path,
        sample_rate_hz=sample_rate_hz,
        codec=codec,
        aac_bitrate_kbps=aac_bitrate_kbps,
        title="Midnight Mashup",
        artist="Mashup Studio",
        bpm=128.0,
        key_text="8A",
    )

    muxer = FfmpegStemMuxer()
    result_path = muxer.mux_stems(
        master=master,
        drums=drums,
        bass=bass,
        other=other,
        vocals=vocals,
        request=req,
    )
    assert result_path == output_path
    assert output_path.is_file()
    # Verify atomic write left zero temporary artifacts behind
    assert list(tmp_path.iterdir()) == [output_path]

    # 1. Verify container & all 5 streams via real ffprobe
    probe = _ffprobe_json(output_path)
    streams = probe["streams"]
    assert isinstance(streams, list)
    assert len(streams) == 5

    expected_titles = ("Master", "Drums", "Bass", "Melody", "Vocals")
    expected_codec = "alac" if codec is StemMuxCodec.ALAC else "aac"

    for idx, stream in enumerate(streams):
        assert isinstance(stream, dict)
        assert stream["codec_type"] == "audio"
        assert stream["codec_name"] == expected_codec
        assert int(stream["sample_rate"]) == sample_rate_hz
        assert int(stream["channels"]) == 2
        stream_dur = float(stream["duration"])
        assert stream_dur == pytest.approx(duration_s, abs=0.08)

        disposition = stream["disposition"]
        assert isinstance(disposition, dict)
        if idx == 0:
            assert int(disposition["default"]) == 1
        else:
            assert int(disposition["default"]) == 0

        tags = stream.get("tags", {})
        assert isinstance(tags, dict)
        assert tags.get("handler_name") == expected_titles[idx]

    fmt = probe["format"]
    assert isinstance(fmt, dict)
    fmt_tags = fmt.get("tags", {})
    assert isinstance(fmt_tags, dict)
    assert fmt_tags.get("title") == "Midnight Mashup"
    assert fmt_tags.get("artist") == "Mashup Studio"
    assert fmt_tags.get("bpm") == "128"
    assert fmt_tags.get("initial_key") == "8A"

    # Verify pure-Python container tag reader matches ffprobe truthfully
    container_tags = read_stem_container_tags(output_path)
    assert container_tags.get("title") == "Midnight Mashup"
    assert container_tags.get("artist") == "Mashup Studio"
    assert container_tags.get("bpm") == "128"
    assert container_tags.get("initial_key") == "8A"

    # Verify ffmpeg warning-level decode emits ZERO stderr warnings (no UDTA parsing errors)
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    warn_proc = subprocess.run(
        [ffmpeg_bin, "-v", "warning", "-i", str(output_path), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert warn_proc.returncode == 0
    assert warn_proc.stderr.strip() == "", f"Unexpected ffmpeg decode warning: {warn_proc.stderr}"

    # 2. Decode EVERY ONE of the 5 streams independently via real ffmpeg and verify frequency!
    for idx, expected_freq in enumerate(freqs):
        decoded = _decode_stream_pcm(output_path, idx, sample_rate_hz)
        assert decoded.shape[1] == 2
        assert np.all(np.isfinite(decoded))
        measured_freq = _dominant_frequency_hz(decoded, sample_rate_hz)
        assert measured_freq == pytest.approx(expected_freq, abs=5.0)

        if codec is StemMuxCodec.ALAC:
            # Verify lossless ALAC accuracy against original stream buffer
            source_buf = (master, drums, bass, other, vocals)[idx]
            common = min(decoded.shape[0], source_buf.shape[0])
            corr = float(np.corrcoef(decoded[:common, 0], source_buf[:common, 0])[0, 1])
            assert corr > 0.9999

    # 3. Verify Native Instruments 'stem' atom JSON and MP4 box hierarchy integrity
    ni_meta = read_ni_stem_metadata(output_path)
    assert ni_meta["version"] == 1
    assert ni_meta["stems"] == [
        {"color": spec.color_hex, "name": spec.name} for spec in DEFAULT_NI_STEM_SPECS
    ]
    assert "mastering_dsp" in ni_meta
    dsp = ni_meta["mastering_dsp"]
    assert isinstance(dsp, dict)
    assert "compressor" in dsp
    assert "limiter" in dsp

    # Verify top-level moov precedes mdat (+faststart) and meta has valid FullBox header
    raw = output_path.read_bytes()
    top_boxes = _parse_boxes(raw)
    top_types = [b.box_type for b in top_boxes]
    assert b"ftyp" in top_types
    assert b"moov" in top_types
    assert b"mdat" in top_types
    assert top_types.index(b"moov") < top_types.index(b"mdat")

    moov = next(b for b in top_boxes if b.box_type == b"moov")
    udta = next(b for b in _parse_boxes(moov.payload) if b.box_type == b"udta")
    meta = next(b for b in _parse_boxes(udta.payload) if b.box_type == b"meta")
    assert meta.payload[:4] == b"\x00\x00\x00\x00"
    meta_children = _parse_boxes(meta.payload[4:])
    meta_child_types = [b.box_type for b in meta_children]
    assert b"hdlr" in meta_child_types
    assert meta_child_types.count(b"stem") == 1


def test_inject_ni_stem_atom_non_faststart_and_idempotent_update(tmp_path: Path) -> None:
    """Verify injection works when mdat precedes moov AND when re-injecting updates cleanly."""
    sr = 48_000
    tone = _stereo_tone(660.0, sr, 0.5)
    wav_path = tmp_path / "src.wav"
    soundfile.write(wav_path, tone, sr, subtype="PCM_24")

    # Build a non-faststart MP4 where mdat precedes moov
    mp4_path = tmp_path / "non_faststart.stem.mp4"
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "alac",
            "-f",
            "mp4",
            str(mp4_path),
        ],
        check=True,
    )

    pre_boxes = _parse_boxes(mp4_path.read_bytes())
    pre_types = [b.box_type for b in pre_boxes]
    assert pre_types.index(b"mdat") < pre_types.index(b"moov")

    first_json = build_ni_stem_metadata_json(DEFAULT_NI_STEM_SPECS)
    inject_ni_stem_atom(mp4_path, first_json)
    assert read_ni_stem_metadata(mp4_path)["stems"] == [
        {"color": s.color_hex, "name": s.name} for s in DEFAULT_NI_STEM_SPECS
    ]

    # Idempotent update with custom stem specs replaces existing 'stem' atom cleanly
    updated_specs = (
        StemTrackSpec("KickSnare", "#ff0000"),
        StemTrackSpec("LowEnd", "#00ff00"),
        StemTrackSpec("Chords", "#0000ff"),
        StemTrackSpec("LeadVox", "#ff00ff"),
    )
    inject_ni_stem_atom(mp4_path, build_ni_stem_metadata_json(updated_specs))
    meta_after = read_ni_stem_metadata(mp4_path)
    assert meta_after["stems"] == [{"color": s.color_hex, "name": s.name} for s in updated_specs]

    # Confirm no duplicate 'stem' atom and audio still decodes cleanly
    moov = next(b for b in _parse_boxes(mp4_path.read_bytes()) if b.box_type == b"moov")
    udta = next(b for b in _parse_boxes(moov.payload) if b.box_type == b"udta")
    meta = next(b for b in _parse_boxes(udta.payload) if b.box_type == b"meta")
    assert [b.box_type for b in _parse_boxes(meta.payload[4:])].count(b"stem") == 1

    decoded = _decode_stream_pcm(mp4_path, 0, sr)
    assert _dominant_frequency_hz(decoded, sr) == pytest.approx(660.0, abs=5.0)


def test_co64_chunk_offset_patching_in_pure_python_box_writer(tmp_path: Path) -> None:
    """Verify 64-bit co64 chunk offset tables are shifted by exact moov growth delta."""
    ftyp = _pack_box(b"ftyp", b"isom\x00\x00\x02\x00isom")
    mdat_payload = b"AUDIO_PAYLOAD_BYTES" * 4

    # Construct a minimal moov -> trak -> mdia -> minf -> stbl -> co64 preceding mdat
    placeholder_co64_payload = b"\x00\x00\x00\x00" + struct.pack(">IQ", 1, 0)
    stbl_tmp = _pack_box(b"stbl", _pack_box(b"co64", placeholder_co64_payload))
    moov_tmp = _pack_box(
        b"moov",
        _pack_box(b"trak", _pack_box(b"mdia", _pack_box(b"minf", stbl_tmp))),
    )
    initial_mdat_offset = len(ftyp) + len(moov_tmp) + 8  # offset to mdat payload
    co64_payload = b"\x00\x00\x00\x00" + struct.pack(">IQ", 1, initial_mdat_offset)
    stbl = _pack_box(b"stbl", _pack_box(b"co64", co64_payload))
    moov = _pack_box(
        b"moov",
        _pack_box(b"trak", _pack_box(b"mdia", _pack_box(b"minf", stbl))),
    )
    mdat = _pack_box(b"mdat", mdat_payload)

    mp4_path = tmp_path / "co64_test.stem.mp4"
    mp4_path.write_bytes(ftyp + moov + mdat)
    old_len = len(ftyp + moov + mdat)

    inject_ni_stem_atom(mp4_path, build_ni_stem_metadata_json())
    new_raw = mp4_path.read_bytes()
    delta = len(new_raw) - old_len
    assert delta > 0

    top = _parse_boxes(new_raw)
    new_moov = next(b for b in top if b.box_type == b"moov")
    new_mdat = next(b for b in top if b.box_type == b"mdat")
    trak = next(b for b in _parse_boxes(new_moov.payload) if b.box_type == b"trak")
    mdia = next(b for b in _parse_boxes(trak.payload) if b.box_type == b"mdia")
    minf = next(b for b in _parse_boxes(mdia.payload) if b.box_type == b"minf")
    new_stbl = next(b for b in _parse_boxes(minf.payload) if b.box_type == b"stbl")
    new_co64 = next(b for b in _parse_boxes(new_stbl.payload) if b.box_type == b"co64")

    (count, shifted_offset) = struct.unpack_from(">IQ", new_co64.payload, 4)
    assert count == 1
    assert shifted_offset == initial_mdat_offset + delta
    assert shifted_offset == new_mdat.start + 8
    assert new_raw[shifted_offset : shifted_offset + len(mdat_payload)] == mdat_payload


def test_mono_promotion_and_validation_errors(tmp_path: Path) -> None:
    sr = 48_000
    mono = _stereo_tone(330.0, sr, 0.4)[:, 0]
    req = StemMuxRequest(
        output_path=tmp_path / "mono_promoted.stem.mp4",
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
    )
    out = mux_stems(
        master=mono,
        drums=mono,
        bass=mono,
        other=mono,
        vocals=mono,
        request=req,
    )
    probe = _ffprobe_json(out)
    streams = probe["streams"]
    assert isinstance(streams, list)
    assert len(streams) == 5
    assert all(int(s["channels"]) == 2 for s in streams if isinstance(s, dict))

    # Mismatched stream frame counts raise AudioProcessingError
    short = mono[:1000]
    with pytest.raises(AudioProcessingError, match="identical frame counts"):
        mux_stems(
            master=mono,
            drums=short,
            bass=mono,
            other=mono,
            vocals=mono,
            request=req,
        )

    # NaN samples rejected
    bad = mono.copy()
    bad[10] = np.nan
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        mux_stems(
            master=bad,
            drums=mono,
            bass=mono,
            other=mono,
            vocals=mono,
            request=req,
        )

    # Corrupted / missing MP4 files raise AudioProcessingError
    broken = tmp_path / "broken.stem.mp4"
    broken.write_bytes(b"not_an_mp4_file")
    with pytest.raises(AudioProcessingError):
        read_ni_stem_metadata(broken)
    with pytest.raises(AudioProcessingError):
        read_stem_container_tags(broken)
    with pytest.raises(AudioProcessingError):
        inject_ni_stem_atom(broken, build_ni_stem_metadata_json())


def test_fractional_bpm_container_tags_and_clean_ffmpeg_decode(tmp_path: Path) -> None:
    """Fractional BPM and initial_key survive NI stem atom injection with zero ffmpeg warnings."""
    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.5)
    out = tmp_path / "fractional.stem.mp4"
    req = StemMuxRequest(
        output_path=out,
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        title="Half-BPM Edit",
        artist="DJ Precision",
        bpm=126.5,
        key_text="11A",
    )
    mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req)

    probe = _ffprobe_json(out)
    fmt = probe["format"]
    assert isinstance(fmt, dict)
    fmt_tags = fmt.get("tags", {})
    assert isinstance(fmt_tags, dict)
    assert fmt_tags.get("title") == "Half-BPM Edit"
    assert fmt_tags.get("artist") == "DJ Precision"
    assert fmt_tags.get("bpm") == "126.5"
    assert fmt_tags.get("initial_key") == "11A"

    tags = read_stem_container_tags(out)
    assert tags["title"] == "Half-BPM Edit"
    assert tags["artist"] == "DJ Precision"
    assert tags["bpm"] == "126.5"
    assert tags["initial_key"] == "11A"

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    warn_proc = subprocess.run(
        [ffmpeg_bin, "-v", "warning", "-i", str(out), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert warn_proc.returncode == 0
    assert warn_proc.stderr.strip() == ""


def test_h10_stem_container_writes_apple_mdir_ilst_alongside_ni_stem(tmp_path: Path) -> None:
    """H-10: moov/udta/meta uses Apple mdir hdlr + standard ilst atoms alongside NI stem box."""
    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.5)
    out = tmp_path / "apple_mdir.stem.mp4"
    req = StemMuxRequest(
        output_path=out,
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        title="Club Anthem",
        artist="DJ TrackB",
        bpm=126.5,
        key_text="11A",
    )
    mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req)

    raw = out.read_bytes()
    top = _parse_boxes(raw)
    moov = next(b for b in top if b.box_type == b"moov")
    udta = next(b for b in _parse_boxes(moov.payload) if b.box_type == b"udta")
    meta = next(b for b in _parse_boxes(udta.payload) if b.box_type == b"meta")
    # meta is a FullBox (4-byte version+flags) followed by child boxes
    meta_children = _parse_boxes(meta.payload[4:])
    hdlr = next(b for b in meta_children if b.box_type == b"hdlr")
    # Handler subtype sits at bytes [8:12] of hdlr payload: MUST be Apple 'mdir', NOT 'mdta'!
    assert hdlr.payload[8:12] == b"mdir"

    child_types = {b.box_type for b in meta_children}
    assert b"stem" in child_types
    assert b"ilst" in child_types

    ilst = next(b for b in meta_children if b.box_type == b"ilst")
    ilst_children = _parse_boxes(ilst.payload)
    ilst_types = {b.box_type for b in ilst_children}
    assert b"\xa9nam" in ilst_types
    assert b"\xa9ART" in ilst_types
    assert b"tmpo" in ilst_types
    assert b"----" in ilst_types

    # Verify integer tmpo atom holds round(126.5) == 126 or 127 cleanly
    tmpo_box = next(b for b in ilst_children if b.box_type == b"tmpo")
    tmpo_data = next(b for b in _parse_boxes(tmpo_box.payload) if b.box_type == b"data")
    tmpo_val = struct.unpack(">H", tmpo_data.payload[8:10])[0]
    assert tmpo_val in (126, 127)

    # Read back both NI stem JSON and Apple ilst tags cleanly
    stem_meta = read_ni_stem_metadata(out)
    stems_list = stem_meta["stems"]
    assert isinstance(stems_list, list)
    assert len(stems_list) == 4
    tags = read_stem_container_tags(out)
    assert tags["title"] == "Club Anthem"
    assert tags["artist"] == "DJ TrackB"
    assert tags["bpm"] == "126.5"
    assert tags["initial_key"] == "11A"


def test_m10_stem_mux_skips_ilst_free_box_and_rejects_nul_metadata(tmp_path: Path) -> None:
    """M-10: free/skip boxes inside ilst do not break tag reader; NUL bytes in metadata rejected."""
    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.25)
    out = tmp_path / "ilst_free.stem.mp4"
    req = StemMuxRequest(
        output_path=out,
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        title="Clean Title",
        artist="Clean Artist",
        bpm=128.0,
        key_text="8A",
    )
    mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req)

    # Inject a `free` and `skip` padding box inside moov/udta/meta/ilst
    raw = out.read_bytes()
    top = _parse_boxes(raw)
    rebuilt_top: list[bytes] = []
    for box in top:
        if box.box_type != b"moov":
            rebuilt_top.append(_pack_box(box.box_type, box.payload))
            continue
        rebuilt_moov: list[bytes] = []
        for mchild in _parse_boxes(box.payload):
            if mchild.box_type != b"udta":
                rebuilt_moov.append(_pack_box(mchild.box_type, mchild.payload))
                continue
            rebuilt_udta: list[bytes] = []
            for uchild in _parse_boxes(mchild.payload):
                if uchild.box_type != b"meta":
                    rebuilt_udta.append(_pack_box(uchild.box_type, uchild.payload))
                    continue
                meta_hdr = uchild.payload[:4]
                rebuilt_meta: list[bytes] = []
                for mc in _parse_boxes(uchild.payload[4:]):
                    if mc.box_type == b"ilst":
                        padded_ilst = (
                            _pack_box(b"free", b"\x00" * 16)
                            + mc.payload
                            + _pack_box(b"skip", b"\x00" * 8)
                        )
                        rebuilt_meta.append(_pack_box(b"ilst", padded_ilst))
                    else:
                        rebuilt_meta.append(_pack_box(mc.box_type, mc.payload))
                rebuilt_udta.append(_pack_box(b"meta", meta_hdr + b"".join(rebuilt_meta)))
            rebuilt_moov.append(_pack_box(b"udta", b"".join(rebuilt_udta)))
        rebuilt_top.append(_pack_box(b"moov", b"".join(rebuilt_moov)))

    patched_mp4 = tmp_path / "ilst_with_free.stem.mp4"
    patched_mp4.write_bytes(b"".join(rebuilt_top))
    tags = read_stem_container_tags(patched_mp4)
    assert tags["title"] == "Clean Title"
    assert tags["artist"] == "Clean Artist"
    assert tags["initial_key"] == "8A"

    # NUL byte in metadata raises AudioProcessingError
    bad_req = StemMuxRequest(
        output_path=tmp_path / "nul_meta.stem.mp4",
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        title="Bad\x00Title",
    )
    with pytest.raises(AudioProcessingError, match="NUL"):
        mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=bad_req)


def test_bonus_inject_ni_stem_atom_validates_bpm(tmp_path: Path) -> None:
    """Bonus: inject_ni_stem_atom rejects bool, non-finite, <=0, and >65535 bpm cleanly."""
    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.25)
    out = tmp_path / "bpm_validation.stem.mp4"
    req = StemMuxRequest(
        output_path=out,
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        title="BPM Test",
        bpm=128.0,
    )
    mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req)
    stem_json = build_ni_stem_metadata_json()

    for bad_bpm in (
        True,
        False,
        0.0,
        -128.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        65_535.1,
        100_000.0,
    ):
        with pytest.raises(ContractValidationError, match="bpm"):
            inject_ni_stem_atom(out, stem_json, bpm=bad_bpm)

    # Boundary valid values succeed cleanly
    inject_ni_stem_atom(out, stem_json, bpm=65_535.0)
    assert read_stem_container_tags(out)["bpm"] == "65535"
    inject_ni_stem_atom(out, stem_json, bpm=126.25)
    assert read_stem_container_tags(out)["bpm"] == "126.25"


def test_p2_b_2_mux_stems_colon_relative_paths_and_file_protocol_whitelist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-B-2: Relative colon & protocol-like output paths work safely via file: whitelist."""
    from pathlib import Path as _Path
    from typing import Any

    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.25)
    monkeypatch.chdir(tmp_path)

    captured_cmds: list[list[str]] = []
    real_run: Any = subprocess.run

    def _spy_run(cmd: list[str], *args: object, **kwargs: object) -> object:
        captured_cmds.append(list(cmd))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _spy_run)

    for rel_target in (_Path("set-12:30/mix.stem.mp4"), _Path("http:host/mix.stem.mp4")):
        captured_cmds.clear()
        req = StemMuxRequest(
            output_path=rel_target,
            sample_rate_hz=sr,
            codec=StemMuxCodec.ALAC,
            title="Colon Safe",
        )
        result_path = mux_stems(
            master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req
        )
        assert result_path.is_absolute()
        assert result_path == (tmp_path / rel_target).resolve()
        assert result_path.is_file()
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]

        # Every -i WAV input must be guarded by -protocol_whitelist file and file:<abs path>
        i_indices = [idx for idx, tok in enumerate(cmd) if tok == "-i"]
        assert len(i_indices) == 5
        for idx in i_indices:
            assert cmd[idx - 2 : idx] == ["-protocol_whitelist", "file"]
            assert cmd[idx + 1].startswith("file:")
            assert _Path(cmd[idx + 1].removeprefix("file:")).is_absolute()

        # Final output must be file:<resolved staged path> following -f mp4
        assert cmd[-3:-1] == ["-f", "mp4"]
        assert cmd[-1].startswith("file:")
        assert _Path(cmd[-1].removeprefix("file:")).is_absolute()
        stems_meta = read_ni_stem_metadata(result_path)["stems"]
        assert isinstance(stems_meta, list)
        assert len(stems_meta) == 4


def test_p2_b_9_tmpo_signed_packing_above_32767(tmp_path: Path) -> None:
    """P2-B-9: Apple tmpo packs >h for <=32767 and >i for >32767 under data_type=21."""
    from mashup_studio.stem_mux import _decode_ilst_data_box

    sr = 48_000
    tone = _stereo_tone(440.0, sr, 0.25)
    out = tmp_path / "tmpo_signed.stem.mp4"
    req = StemMuxRequest(
        output_path=out,
        sample_rate_hz=sr,
        codec=StemMuxCodec.ALAC,
        bpm=128.0,
    )
    mux_stems(master=tone, drums=tone, bass=tone, other=tone, vocals=tone, request=req)
    stem_json = build_ni_stem_metadata_json()

    def _read_tmpo_data_payload(path: Path) -> bytes:
        top = _parse_boxes(path.read_bytes())
        moov = next(b for b in top if b.box_type == b"moov")
        udta = next(b for b in _parse_boxes(moov.payload) if b.box_type == b"udta")
        meta = next(b for b in _parse_boxes(udta.payload) if b.box_type == b"meta")
        ilst = next(b for b in _parse_boxes(meta.payload[4:]) if b.box_type == b"ilst")
        tmpo = next(b for b in _parse_boxes(ilst.payload) if b.box_type == b"tmpo")
        return next(b for b in _parse_boxes(tmpo.payload) if b.box_type == b"data").payload

    for bpm_val, expected_len, expected_str in (
        (32_767.0, 2, "32767"),
        (32_768.0, 4, "32768"),
        (65_535.0, 4, "65535"),
    ):
        inject_ni_stem_atom(out, stem_json, bpm=bpm_val)
        payload = _read_tmpo_data_payload(out)
        (data_type,) = struct.unpack_from(">I", payload, 0)
        assert data_type == 21
        assert len(payload[8:]) == expected_len
        assert _decode_ilst_data_box(payload) == expected_str
        assert read_stem_container_tags(out)["bpm"] == expected_str
