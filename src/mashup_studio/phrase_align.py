"""Stem-fed allin1 functional phrase segmentation and beat_this downbeat snapping.

Implements ``contracts.PhraseSegmenter`` under Licensing Track B (Permissive / LGPL):
- Consumes all 4 pre-separated Track-B stems (``bass``, ``drums``, ``other``, ``vocals``)
  from either audio files (``.wav``, ``.flac``, etc.) or cached raw float32 memmaps
  (``.f32`` via ``mashup_studio.mixer.open_stem_memmap``).
- Stages cached stems into ``allin1``'s expected ``demix_dir`` directory layout
  (``bass.wav``, ``drums.wav``, ``other.wav``, ``vocals.wav``) so ``allin1`` consumes
  pre-separated stems directly and NEVER triggers redundant Demucs inference.
- Extracts 100 FPS (10 ms resolution) 4-stem log-frequency spectrograms matching
  ``allin1`` ``harmonix-all`` framing for ONNX Runtime, injectable callables, or the
  built-in deterministic Track-B spectral novelty + stem-energy section classifier.
- Snaps every predicted section boundary onto ``beat_this`` ``BeatGrid.downbeats`` while
  guaranteeing all frozen ``PhraseSegment`` and ``SourceTrackRef.phrases`` invariants,
  and exposes 4-/8-/16-bar phrase-quantized magnetic timeline snapping.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import inspect
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np
import soundfile
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from mashup_studio.contracts import (
    AudioProcessingError,
    BeatGrid,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    ModelCheckpointRef,
    PhraseLabel,
    PhraseSegment,
    StemKind,
)
from mashup_studio.mir_rhythm import (
    OnnxSessionHandle,
    create_onnx_inference_session,
    decode_audio_file,
    resample_audio,
)
from mashup_studio.mixer import open_stem_memmap
from mashup_studio.stem_post import validate_track_b_model, validate_track_b_model_path

if TYPE_CHECKING:
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Constants: 100 FPS (10 ms) 4-Stem Framing & Harmonix/allin1 Label Map
# ---------------------------------------------------------------------------

REQUIRED_PHRASE_STEMS: Final[tuple[StemKind, StemKind, StemKind, StemKind]] = (
    StemKind.BASS,
    StemKind.DRUMS,
    StemKind.OTHER,
    StemKind.VOCALS,
)

ALLIN1_STEM_FILENAMES: Final[Mapping[StemKind, str]] = MappingProxyType(
    {
        StemKind.BASS: "bass.wav",
        StemKind.DRUMS: "drums.wav",
        StemKind.OTHER: "other.wav",
        StemKind.VOCALS: "vocals.wav",
    }
)

ALLIN1_SAMPLE_RATE_HZ: Final[int] = 44_100
ALLIN1_N_FFT: Final[int] = 4_096
ALLIN1_HOP_LENGTH: Final[int] = 441  # 44_100 / 441 == 100.0 FPS (10 ms resolution) exact
ALLIN1_FPS: Final[float] = ALLIN1_SAMPLE_RATE_HZ / ALLIN1_HOP_LENGTH
ALLIN1_N_BINS: Final[int] = 81
ALLIN1_F_MIN_HZ: Final[float] = 30.0
ALLIN1_F_MAX_HZ: Final[float] = 17_000.0

SUPPORTED_PHRASE_GRID_BARS: Final[tuple[int, int, int]] = (4, 8, 16)

# Canonical 10-class ordering used by mir-aidj/all-in-one (harmonix-all)
ALLIN1_FUNCTIONAL_LABELS: Final[tuple[PhraseLabel, ...]] = (
    PhraseLabel.START,
    PhraseLabel.END,
    PhraseLabel.INTRO,
    PhraseLabel.OUTRO,
    PhraseLabel.BREAKDOWN,
    PhraseLabel.BRIDGE,
    PhraseLabel.INST,
    PhraseLabel.SOLO,
    PhraseLabel.VERSE,
    PhraseLabel.CHORUS,
)

_PHRASE_LABEL_ALIASES: Final[Mapping[str, PhraseLabel]] = MappingProxyType(
    {
        "intro": PhraseLabel.INTRO,
        "opening": PhraseLabel.INTRO,
        "fadein": PhraseLabel.INTRO,
        "fade_in": PhraseLabel.INTRO,
        "verse": PhraseLabel.VERSE,
        "prechorus": PhraseLabel.VERSE,
        "pre_chorus": PhraseLabel.VERSE,
        "rap": PhraseLabel.VERSE,
        "chorus": PhraseLabel.CHORUS,
        "hook": PhraseLabel.CHORUS,
        "refrain": PhraseLabel.CHORUS,
        "bridge": PhraseLabel.BRIDGE,
        "middle8": PhraseLabel.BRIDGE,
        "coda": PhraseLabel.BRIDGE,
        "break": PhraseLabel.BREAKDOWN,
        "breakdown": PhraseLabel.BREAKDOWN,
        "build": PhraseLabel.BREAKDOWN,
        "buildup": PhraseLabel.BREAKDOWN,
        "build_up": PhraseLabel.BREAKDOWN,
        "interlude": PhraseLabel.BREAKDOWN,
        "transition": PhraseLabel.BREAKDOWN,
        "drop": PhraseLabel.DROP,
        "climax": PhraseLabel.DROP,
        "inst": PhraseLabel.INST,
        "instrumental": PhraseLabel.INST,
        "theme": PhraseLabel.INST,
        "solo": PhraseLabel.SOLO,
        "outro": PhraseLabel.OUTRO,
        "ending": PhraseLabel.OUTRO,
        "fadeout": PhraseLabel.OUTRO,
        "fade_out": PhraseLabel.OUTRO,
        "start": PhraseLabel.START,
        "end": PhraseLabel.END,
    }
)

_SAFE_TRACK_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")
_EPS: Final[float] = 1e-12
_ALLIN1_DEFAULT_DEMIX_SUBDIR: Final[str] = "htdemucs"
_ALLIN1_STAGING_LOCK = threading.Lock()
_ALLIN1_DEMUX_GUARD_LOCK = threading.Lock()
_ACTIVE_STAGED_DEMIX_DIRS: dict[str, list[Path]] = {}
_ACTIVE_DEMIX_PATCHES: dict[tuple[int, str], tuple[object, str, object, int]] = {}


class PhraseBackend(StrEnum):
    """Execution backend routing modes for AllInOnePhraseSegmenter."""

    AUTO = "auto"
    ALLIN1 = "allin1"
    ONNX = "onnx"
    CALLABLE = "callable"
    DSP_FALLBACK = "dsp_fallback"


# ---------------------------------------------------------------------------
# Public Immutable Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RawPhrasePrediction:
    """Unsnapped section prediction prior to beat_this downbeat alignment."""

    label: PhraseLabel
    start_seconds: float
    end_seconds: float
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.label, PhraseLabel):
            raise ContractValidationError(f"label must be a PhraseLabel, got {self.label!r}.")
        if (
            isinstance(self.start_seconds, bool)
            or not isinstance(self.start_seconds, (int, float))
            or not math.isfinite(self.start_seconds)
            or self.start_seconds < 0.0
        ):
            raise ContractValidationError(
                f"start_seconds must be a finite float >= 0, got {self.start_seconds!r}."
            )
        if (
            isinstance(self.end_seconds, bool)
            or not isinstance(self.end_seconds, (int, float))
            or not math.isfinite(self.end_seconds)
            or self.end_seconds <= self.start_seconds
        ):
            raise ContractValidationError(
                f"end_seconds ({self.end_seconds!r}) must be > start_seconds "
                f"({self.start_seconds!r})."
            )
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(self.confidence)
            or not (0.0 <= float(self.confidence) <= 1.0)
        ):
            raise ContractValidationError(
                f"confidence must be in [0.0, 1.0], got {self.confidence!r}."
            )


@dataclass(frozen=True, slots=True)
class PhraseActivations:
    """100 FPS frame-wise boundary and functional section probabilities/logits."""

    boundary_scores: NDArray[np.float32]
    label_scores: NDArray[np.float32]
    fps: float = ALLIN1_FPS
    class_labels: tuple[PhraseLabel, ...] = ALLIN1_FUNCTIONAL_LABELS
    scores_are_logits: bool = True
    labels_channels_first: bool | None = None

    def __post_init__(self) -> None:
        b = np.asarray(self.boundary_scores)
        lbl = np.asarray(self.label_scores)
        if b.ndim != 1:
            raise AudioProcessingError(f"boundary_scores must be 1D (T,), got shape {b.shape}.")
        if lbl.ndim != 2:
            raise AudioProcessingError(
                f"label_scores must be 2D (T, C) or (C, T), got shape {lbl.shape}."
            )
        n_frames = int(b.shape[0])
        n_classes = len(self.class_labels)
        if n_classes < 1:
            raise ContractValidationError("class_labels must contain at least one PhraseLabel.")
        if lbl.shape not in ((n_frames, n_classes), (n_classes, n_frames)):
            raise AudioProcessingError(
                f"label_scores shape {lbl.shape} is incompatible with T={n_frames} "
                f"and C={n_classes}."
            )
        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(lbl)):
            raise AudioProcessingError("boundary_scores and label_scores must be finite.")
        if (
            isinstance(self.fps, bool)
            or not isinstance(self.fps, (int, float))
            or not math.isfinite(self.fps)
            or self.fps <= 0.0
        ):
            raise ContractValidationError(f"fps must be a positive finite float, got {self.fps!r}.")


@dataclass(frozen=True, slots=True)
class StagedDemixLayout:
    """Materialized allin1 demix_dir layout containing the 4 pre-separated Track-B stems."""

    demix_dir: Path
    track_dir: Path
    track_name: str
    sample_rate_hz: int
    total_frames: int
    stem_wav_paths: Mapping[StemKind, Path]
    track_audio_path: Path | None = None


@dataclass(frozen=True, slots=True)
class PhraseSnapResult:
    """Result of 4-/8-/16-bar phrase-quantized magnetic timeline snapping."""

    snapped_frame: int
    snapped_seconds: float
    bar_index: int
    phrase_label: PhraseLabel | None
    distance_frames: int
    snapped: bool


PhrasePredictorCallable = Callable[
    ["NDArray[np.float32]"],
    "PhraseActivations | Sequence[RawPhrasePrediction]",
]


# ---------------------------------------------------------------------------
# Label Mapping & 4-Stem Loading (.wav/.flac AND .f32 memmap)
# ---------------------------------------------------------------------------


def map_phrase_label(raw_label: PhraseLabel | str) -> PhraseLabel:
    """Map an allin1 / Harmonix / DJ section label string into ``contracts.PhraseLabel``."""
    if isinstance(raw_label, PhraseLabel):
        return raw_label
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ContractValidationError(f"raw_label must be a non-empty string, got {raw_label!r}.")
    cleaned = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    resolved = _PHRASE_LABEL_ALIASES.get(cleaned)
    if resolved is None:
        raise ContractValidationError(f"Unrecognized phrase section label: {raw_label!r}.")
    return resolved


def validate_four_stem_paths(stem_paths: Mapping[StemKind, Path]) -> dict[StemKind, Path]:
    """Validate that all 4 required Track-B stems exist as files on disk."""
    if not isinstance(stem_paths, Mapping):
        raise ContractValidationError(
            f"stem_paths must be a Mapping[StemKind, Path], got {type(stem_paths).__name__}."
        )
    missing = [stem for stem in REQUIRED_PHRASE_STEMS if stem not in stem_paths]
    if missing:
        missing_names = ", ".join(s.value for s in missing)
        raise ContractValidationError(
            f"Phrase segmentation requires all 4 stems (bass, drums, other, vocals); "
            f"missing: {missing_names}."
        )

    resolved: dict[StemKind, Path] = {}
    for stem in REQUIRED_PHRASE_STEMS:
        raw_path = stem_paths[stem]
        if not isinstance(raw_path, Path) or not str(raw_path).strip():
            raise ContractValidationError(
                f"stem_paths[{stem.value!r}] must be a non-empty Path, got {raw_path!r}."
            )
        if not raw_path.is_file():
            raise AudioProcessingError(
                f"Required {stem.value} stem file does not exist: {raw_path}"
            )
        resolved[stem] = raw_path
    return resolved


def load_stem_audio(
    path: Path,
    *,
    sample_rate_hz: int,
    expected_frames: int | None = None,
    memmap_channels: int | None = None,
) -> NDArray[np.float32]:
    """Load a single stem from either a cached ``.f32`` memmap or standard audio file.

    Returns a C-contiguous 2D float32 array of shape ``(frames, channels)``.
    """
    if not isinstance(path, Path) or not str(path).strip():
        raise ContractValidationError(f"path must be a non-empty Path, got {path!r}.")
    if not path.is_file():
        raise AudioProcessingError(f"Stem audio file does not exist: {path}")

    if path.suffix.lower() == ".f32":
        byte_size = path.stat().st_size
        if memmap_channels is not None:
            if isinstance(memmap_channels, bool) or memmap_channels not in (1, 2):
                raise ContractValidationError(
                    f"memmap_channels must be 1 or 2, got {memmap_channels!r}."
                )
            channels = memmap_channels
        elif expected_frames is not None and byte_size == expected_frames * 2 * 4:
            channels = 2
        elif expected_frames is not None and byte_size == expected_frames * 1 * 4:
            channels = 1
        elif byte_size <= 0 or (byte_size % 4) != 0:
            channels = 2  # Triggers CacheIntegrityError inside open_stem_memmap
        elif (byte_size % 8) != 0:
            # Odd number of float32 samples cannot be interleaved stereo -> unambiguously mono.
            channels = 1
        else:
            raise CacheIntegrityError(
                f"Ambiguous raw .f32 channel layout for {path} ({byte_size} bytes is "
                "divisible by both 4 and 8 and does not disambiguate via expected_frames="
                f"{expected_frames!r}); pass explicit memmap_channels=1 or memmap_channels=2."
            )

        mm = open_stem_memmap(path, channels=channels)
        try:
            arr = np.array(mm, dtype=np.float32, copy=True)
        finally:
            mm_handle = getattr(mm, "_mmap", None)
            close_fn = getattr(mm_handle, "close", None)
            if callable(close_fn):
                with contextlib.suppress(OSError, BufferError, ValueError):
                    close_fn()
            del mm
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[0] <= 0 or not np.all(np.isfinite(arr)):
            raise CacheIntegrityError(
                f"Stem memmap {path} is empty or contains non-finite samples."
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    decoded = decode_audio_file(path, target_sample_rate_hz=sample_rate_hz)
    return decoded.audio


def _align_stem_length(audio_2d: NDArray[np.float32], target_frames: int) -> NDArray[np.float32]:
    cur_frames = int(audio_2d.shape[0])
    if cur_frames == target_frames:
        return audio_2d
    if cur_frames > target_frames:
        return np.ascontiguousarray(audio_2d[:target_frames, :], dtype=np.float32)
    pad = target_frames - cur_frames
    return np.ascontiguousarray(
        np.pad(audio_2d, ((0, pad), (0, 0)), mode="constant"),
        dtype=np.float32,
    )


def stage_allin1_demix_dir(
    stem_paths: Mapping[StemKind, Path],
    demix_dir: Path,
    *,
    track_name: str,
    sample_rate_hz: int,
    total_frames: int | None = None,
    subdir: str | None = None,
    materialize_mix: bool = False,
) -> StagedDemixLayout:
    """Stage 4 pre-separated Track-B stems into ``allin1``'s ``demix_dir`` layout.

    Materializes ``bass.wav``, ``drums.wav``, ``other.wav``, and ``vocals.wav`` inside
    ``demix_dir / [subdir /] track_name`` from either ``.wav``/``.flac`` files or cached
    ``.f32`` memmaps so ``allin1`` consumes cached stems directly without ever running
    redundant Demucs inference. When ``materialize_mix=True``, also writes a real mix
    WAV (the sum of the 4 stems) outside ``track_dir`` whose stem matches ``track_name``.
    """
    if not isinstance(demix_dir, Path) or not str(demix_dir).strip():
        raise ContractValidationError("demix_dir must be a non-empty Path.")
    if (
        not isinstance(track_name, str)
        or not _SAFE_TRACK_NAME_RE.fullmatch(track_name)
        or track_name.startswith(".")
        or ".." in track_name
    ):
        raise ContractValidationError(
            f"track_name must be a safe path segment matching {_SAFE_TRACK_NAME_RE.pattern!r}, "
            f"got {track_name!r}."
        )
    if subdir is not None and (
        not isinstance(subdir, str)
        or not _SAFE_TRACK_NAME_RE.fullmatch(subdir)
        or subdir.startswith(".")
        or ".." in subdir
    ):
        raise ContractValidationError(
            f"subdir must be a safe path segment matching {_SAFE_TRACK_NAME_RE.pattern!r}, "
            f"got {subdir!r}."
        )
    if (
        isinstance(sample_rate_hz, bool)
        or not isinstance(sample_rate_hz, int)
        or sample_rate_hz <= 0
    ):
        raise ContractValidationError(
            f"sample_rate_hz must be a positive integer, got {sample_rate_hz!r}."
        )

    validated = validate_four_stem_paths(stem_paths)
    track_dir = (
        (demix_dir / subdir / track_name) if subdir is not None else (demix_dir / track_name)
    )
    track_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[StemKind, NDArray[np.float32]] = {}
    for stem in REQUIRED_PHRASE_STEMS:
        loaded[stem] = load_stem_audio(
            validated[stem],
            sample_rate_hz=sample_rate_hz,
            expected_frames=total_frames,
        )

    resolved_frames = (
        int(total_frames)
        if total_frames is not None
        else max(int(arr.shape[0]) for arr in loaded.values())
    )
    if resolved_frames <= 0:
        raise AudioProcessingError("Staged stems must contain at least one sample frame.")

    aligned_stems: dict[StemKind, NDArray[np.float32]] = {}
    staged_paths: dict[StemKind, Path] = {}
    for stem in REQUIRED_PHRASE_STEMS:
        aligned = _align_stem_length(loaded[stem], resolved_frames)
        aligned_stems[stem] = aligned
        dst = track_dir / ALLIN1_STEM_FILENAMES[stem]
        tmp = track_dir / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp.wav"
        try:
            soundfile.write(str(tmp), aligned, sample_rate_hz, format="WAV", subtype="FLOAT")
            os.replace(tmp, dst)
        except (soundfile.LibsndfileError, OSError, ValueError) as err:
            tmp.unlink(missing_ok=True)
            raise AudioProcessingError(
                f"Failed to stage {stem.value} stem into {dst}: {err}"
            ) from err
        staged_paths[stem] = dst

    track_audio_path: Path | None = None
    if materialize_mix:
        max_channels = max(int(arr.shape[1]) for arr in aligned_stems.values())
        mix_acc = np.zeros((resolved_frames, max_channels), dtype=np.float64)
        for aligned in aligned_stems.values():
            if aligned.shape[1] == max_channels:
                mix_acc += aligned.astype(np.float64, copy=False)
            else:
                mix_acc += np.repeat(aligned.astype(np.float64, copy=False), max_channels, axis=1)
        mix_f32 = np.ascontiguousarray(mix_acc, dtype=np.float32)

        mix_inputs_dir = demix_dir / "_mix_inputs"
        with _ALLIN1_STAGING_LOCK:
            mix_inputs_dir.mkdir(parents=True, exist_ok=True)
            mix_dst = mix_inputs_dir / f"{track_name}.wav"
            mix_tmp = (
                mix_inputs_dir / f".{mix_dst.name}.{os.getpid()}.{threading.get_ident()}.tmp.wav"
            )
            try:
                soundfile.write(
                    str(mix_tmp), mix_f32, sample_rate_hz, format="WAV", subtype="FLOAT"
                )
                os.replace(mix_tmp, mix_dst)
            except (soundfile.LibsndfileError, OSError, ValueError) as err:
                mix_tmp.unlink(missing_ok=True)
                raise AudioProcessingError(
                    f"Failed to materialize allin1 mix audio {mix_dst}: {err}"
                ) from err
        track_audio_path = mix_dst

    return StagedDemixLayout(
        demix_dir=demix_dir,
        track_dir=track_dir,
        track_name=track_name,
        sample_rate_hz=sample_rate_hz,
        total_frames=resolved_frames,
        stem_wav_paths=MappingProxyType(staged_paths),
        track_audio_path=track_audio_path,
    )


# ---------------------------------------------------------------------------
# 100 FPS (10 ms) 4-Stem Log-Spectrogram Feature Extraction
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def _log_frequency_filterbank(
    sample_rate_hz: int = ALLIN1_SAMPLE_RATE_HZ,
    n_fft: int = ALLIN1_N_FFT,
    n_bins: int = ALLIN1_N_BINS,
    f_min_hz: float = ALLIN1_F_MIN_HZ,
    f_max_hz: float = ALLIN1_F_MAX_HZ,
) -> NDArray[np.float64]:
    """Build an 81-bin log-spaced triangular filterbank matching allin1 framing (MIT NumPy)."""
    n_freqs = (n_fft // 2) + 1
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))
    center_freqs = np.geomspace(f_min_hz, f_max_hz, n_bins + 2, dtype=np.float64)

    fb = np.zeros((n_freqs, n_bins), dtype=np.float64)
    for b_idx in range(n_bins):
        f_left = float(center_freqs[b_idx])
        f_center = float(center_freqs[b_idx + 1])
        f_right = float(center_freqs[b_idx + 2])
        lower = (fft_freqs - f_left) / max(f_center - f_left, _EPS)
        upper = (f_right - fft_freqs) / max(f_right - f_center, _EPS)
        tri = np.maximum(0.0, np.minimum(lower, upper))
        total = float(np.sum(tri))
        if total > _EPS:
            fb[:, b_idx] = tri / total
        else:
            # Nearest FFT bin fallback for very narrow low-frequency bands.
            nearest_bin = int(np.argmin(np.abs(fft_freqs - f_center)))
            fb[nearest_bin, b_idx] = 1.0

    fb.setflags(write=False)
    return fb


def _extract_single_stem_100fps_spec(
    audio_2d: NDArray[np.float32],
    sample_rate_hz: int,
) -> NDArray[np.float32]:
    arr = np.asarray(audio_2d)
    if not np.issubdtype(arr.dtype, np.floating):
        raise AudioProcessingError(
            f"Expected floating-point stem audio array, got dtype {arr.dtype!r}."
        )
    if arr.ndim == 1:
        if arr.shape[0] <= 0:
            raise AudioProcessingError("Stem audio array must contain at least one sample frame.")
        if not np.all(np.isfinite(arr)):
            raise AudioProcessingError("Stem audio array contains NaN or infinite sample values.")
        mono_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    elif arr.ndim == 2:
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise AudioProcessingError(
                f"Stem audio array must be non-empty, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise AudioProcessingError("Stem audio array contains NaN or infinite sample values.")
        mono_f32 = np.ascontiguousarray(np.mean(arr, axis=1, dtype=np.float64), dtype=np.float32)
    else:
        raise AudioProcessingError(
            f"Expected 1D (frames,) or 2D (frames, channels) stem audio array, got {arr.ndim}D."
        )
    mono_44k = (
        mono_f32
        if sample_rate_hz == ALLIN1_SAMPLE_RATE_HZ
        else resample_audio(mono_f32, sample_rate_hz, ALLIN1_SAMPLE_RATE_HZ)
    )
    signal = mono_44k.astype(np.float64, copy=False)

    pad = ALLIN1_N_FFT // 2
    if signal.shape[0] > pad:
        padded = np.pad(signal, (pad, pad), mode="reflect")
    else:
        padded = np.pad(signal, (pad, pad), mode="constant")
    n_frames = 1 + ((padded.shape[0] - ALLIN1_N_FFT) // ALLIN1_HOP_LENGTH)

    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, ALLIN1_N_FFT),
        strides=(ALLIN1_HOP_LENGTH * stride, stride),
        writeable=False,
    )
    window = np.hanning(ALLIN1_N_FFT + 1)[:-1]
    mag = np.abs(np.fft.rfft(frames * window[np.newaxis, :], axis=-1)) / math.sqrt(
        float(ALLIN1_N_FFT)
    )
    fb = _log_frequency_filterbank()
    log_spec = np.log1p(np.maximum(np.matmul(mag, fb), 0.0) * 100.0)
    return np.ascontiguousarray(log_spec, dtype=np.float32)


def extract_four_stem_100fps_spectrograms(
    stems: Mapping[StemKind, NDArray[np.float32]],
    sample_rate_hz: int,
) -> NDArray[np.float32]:
    """Extract 100 FPS (10 ms) 4-stem log-spectrogram tensor of shape ``(4, T, 81)``.

    Stem axis order matches ``REQUIRED_PHRASE_STEMS``: ``(bass, drums, other, vocals)``.
    """
    missing = [stem for stem in REQUIRED_PHRASE_STEMS if stem not in stems]
    if missing:
        raise ContractValidationError(
            f"Missing required stems for spectrogram extraction: {[s.value for s in missing]}."
        )
    specs = [
        _extract_single_stem_100fps_spec(stems[stem], sample_rate_hz)
        for stem in REQUIRED_PHRASE_STEMS
    ]
    min_t = min(int(s.shape[0]) for s in specs)
    aligned = [s[:min_t, :] for s in specs]
    return np.ascontiguousarray(np.stack(aligned, axis=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Activation Decoding & Deterministic 100 FPS 4-Stem DSP Classifier
# ---------------------------------------------------------------------------


def _sigmoid(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0))), dtype=np.float64)


def _softmax(arr: NDArray[np.float64], axis: int = -1) -> NDArray[np.float64]:
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    exp_vals = np.exp(np.clip(shifted, -60.0, 0.0))
    denom = np.sum(exp_vals, axis=axis, keepdims=True) + _EPS
    return np.asarray(exp_vals / denom, dtype=np.float64)


def decode_phrase_activations(
    activations: PhraseActivations,
    *,
    duration_seconds: float,
    boundary_threshold: float = 0.35,
    min_section_seconds: float = 2.0,
) -> tuple[RawPhrasePrediction, ...]:
    """Decode 100 FPS boundary & label activations into raw unsnapped phrase predictions."""
    b_raw = np.asarray(activations.boundary_scores, dtype=np.float64)
    l_raw = np.asarray(activations.label_scores, dtype=np.float64)
    n_frames = int(b_raw.shape[0])
    n_classes = len(activations.class_labels)

    if activations.labels_channels_first is True:
        l_tc = l_raw.T
    elif activations.labels_channels_first is False:
        l_tc = l_raw
    else:
        # Canonical layout is (T, C); only transpose (C, T) -> (T, C) when non-square.
        is_transposed = l_raw.shape == (n_classes, n_frames) and n_frames != n_classes
        l_tc = l_raw.T if is_transposed else l_raw

    if n_frames == 0:
        return (
            RawPhrasePrediction(
                label=PhraseLabel.INST,
                start_seconds=0.0,
                end_seconds=duration_seconds,
                confidence=0.5,
            ),
        )

    b_probs = _sigmoid(b_raw) if activations.scores_are_logits else np.clip(b_raw, 0.0, 1.0)
    l_probs = _softmax(l_tc, axis=1) if activations.scores_are_logits else np.clip(l_tc, 0.0, 1.0)

    min_gap_frames = max(1, round(min_section_seconds * activations.fps))
    peak_win = max(3, min(n_frames, round(0.8 * activations.fps)))
    if peak_win % 2 == 0:
        peak_win += 1

    local_max = maximum_filter1d(b_probs, size=peak_win, mode="nearest")
    cand_indices = np.flatnonzero((b_probs >= boundary_threshold) & (b_probs >= local_max - 1e-12))

    # Greedily keep strongest boundary peaks separated by at least min_gap_frames
    # and strictly interior to (min_gap_frames // 2, n_frames - min_gap_frames // 2).
    edge_guard = max(1, min_gap_frames // 2)
    filtered = [
        int(idx) for idx in cand_indices if edge_guard <= int(idx) < (n_frames - edge_guard)
    ]
    filtered.sort(key=lambda i: float(b_probs[i]), reverse=True)

    selected: list[int] = []
    for idx in filtered:
        if all(abs(idx - kept) >= min_gap_frames for kept in selected):
            selected.append(idx)
    selected.sort()

    cut_frames = [0, *selected, n_frames]
    raw_preds: list[RawPhrasePrediction] = []
    for seg_i in range(len(cut_frames) - 1):
        f_start = cut_frames[seg_i]
        f_end = cut_frames[seg_i + 1]
        if f_end <= f_start:
            continue
        t_start = min(duration_seconds, f_start / activations.fps)
        t_end = (
            duration_seconds
            if seg_i == (len(cut_frames) - 2)
            else min(duration_seconds, f_end / activations.fps)
        )
        if t_end <= t_start:
            continue
        mean_probs = np.mean(l_probs[f_start:f_end, :], axis=0)
        best_cls = int(np.argmax(mean_probs))
        label = activations.class_labels[best_cls]
        conf = float(np.clip(mean_probs[best_cls], 0.0, 1.0))
        raw_preds.append(
            RawPhrasePrediction(
                label=label,
                start_seconds=t_start,
                end_seconds=t_end,
                confidence=conf,
            )
        )

    if not raw_preds:
        mean_all = np.mean(l_probs, axis=0)
        best_cls = int(np.argmax(mean_all))
        return (
            RawPhrasePrediction(
                label=activations.class_labels[best_cls],
                start_seconds=0.0,
                end_seconds=duration_seconds,
                confidence=float(np.clip(mean_all[best_cls], 0.0, 1.0)),
            ),
        )
    return tuple(raw_preds)


def _predict_dsp_phrases(
    specs_4_t_f: NDArray[np.float32],
    beat_grid: BeatGrid,
) -> tuple[RawPhrasePrediction, ...]:
    """Deterministic Track-B 100 FPS 4-stem novelty + stem-energy functional section classifier."""
    duration_seconds = beat_grid.duration_seconds
    n_frames = int(specs_4_t_f.shape[1])
    if n_frames < 4:
        return (
            RawPhrasePrediction(
                label=PhraseLabel.INST,
                start_seconds=0.0,
                end_seconds=duration_seconds,
                confidence=0.5,
            ),
        )

    specs = specs_4_t_f.astype(np.float64, copy=False)
    # 4 stem energies + 3 coarse spectral sub-band means per stem -> 16D 100 FPS feature matrix.
    stem_energy = np.mean(specs, axis=2)  # (4, T)
    band_low = np.mean(specs[:, :, :27], axis=2)
    band_mid = np.mean(specs[:, :, 27:54], axis=2)
    band_high = np.mean(specs[:, :, 54:], axis=2)
    features = np.concatenate([stem_energy, band_low, band_mid, band_high], axis=0).T  # (T, 16)

    # Normalize each feature dimension so quiet/loud stems contribute comparably to novelty.
    feat_scale = np.percentile(features, 95, axis=0) + 1e-3
    norm_features = features / feat_scale[np.newaxis, :]

    bar_seconds = (60.0 / beat_grid.nominal_bpm) * float(beat_grid.beats_per_bar)
    # Use ~1-bar left/right sliding windows to detect structural transitions cleanly.
    win_frames = max(25, min(n_frames // 4, round(bar_seconds * ALLIN1_FPS)))
    if win_frames < 10:
        return (
            RawPhrasePrediction(
                label=PhraseLabel.INST,
                start_seconds=0.0,
                end_seconds=duration_seconds,
                confidence=0.5,
            ),
        )

    # Vectorized exact left-window vs. right-window L2 structural novelty curve at 100 FPS.
    csum = np.zeros((n_frames + 1, norm_features.shape[1]), dtype=np.float64)
    np.cumsum(norm_features, axis=0, out=csum[1:])

    novelty = np.zeros(n_frames, dtype=np.float64)
    idx = np.arange(win_frames, n_frames - win_frames)
    if idx.size > 0:
        left_mean = (csum[idx] - csum[idx - win_frames]) / float(win_frames)
        right_mean = (csum[idx + win_frames] - csum[idx]) / float(win_frames)
        novelty[idx] = np.linalg.norm(right_mean - left_mean, axis=1)

    smooth_win = max(5, min(n_frames, round(0.25 * ALLIN1_FPS)))
    novelty_smooth = uniform_filter1d(novelty, size=smooth_win, mode="nearest")

    peak_novelty = float(np.max(novelty_smooth))
    min_section_frames = max(win_frames, round(max(1.5 * bar_seconds, 2.0) * ALLIN1_FPS))

    boundaries: list[int] = []
    if peak_novelty > 0.18:
        # Adaptive prominence threshold separating true phrase transitions from intra-phrase jitter.
        med_nov = float(np.median(novelty_smooth[idx])) if idx.size > 0 else 0.0
        threshold = max(0.22, med_nov + 0.30 * (peak_novelty - med_nov))
        peak_size = max(5, min(n_frames, round(bar_seconds * ALLIN1_FPS)))
        if peak_size % 2 == 0:
            peak_size += 1
        local_max = maximum_filter1d(novelty_smooth, size=peak_size, mode="nearest")
        cand = np.flatnonzero((novelty_smooth >= threshold) & (novelty_smooth >= local_max - 1e-12))
        edge_min = min_section_frames // 2
        edge_max = n_frames - edge_min
        ordered = sorted(
            (int(c) for c in cand if edge_min <= int(c) <= edge_max),
            key=lambda c: float(novelty_smooth[c]),
            reverse=True,
        )
        for c in ordered:
            if all(abs(c - kept) >= min_section_frames for kept in boundaries):
                boundaries.append(c)
        boundaries.sort()

    cuts = [0, *boundaries, n_frames]

    # First pass: compute raw per-section 4-stem mean energies so impulsive stems (e.g., drums)
    # are normalized against the track's peak section energy rather than single-frame spikes.
    raw_seg_means: list[tuple[int, int, float, float, float, float]] = []
    for seg_idx in range(len(cuts) - 1):
        f0 = cuts[seg_idx]
        f1 = cuts[seg_idx + 1]
        if f1 <= f0:
            continue
        raw_seg_means.append(
            (
                f0,
                f1,
                float(np.mean(stem_energy[0, f0:f1])),
                float(np.mean(stem_energy[1, f0:f1])),
                float(np.mean(stem_energy[2, f0:f1])),
                float(np.mean(stem_energy[3, f0:f1])),
            )
        )

    stem_refs = np.array(
        [
            max(
                max((row[2 + s] for row in raw_seg_means), default=0.0),
                0.05,
            )
            for s in range(4)
        ],
        dtype=np.float64,
    )

    seg_profiles: list[tuple[int, int, float, float, float, float, float]] = []
    for f0, f1, m_bass, m_drums, m_other, m_vocals in raw_seg_means:
        e_bass = m_bass / float(stem_refs[0])
        e_drums = m_drums / float(stem_refs[1])
        e_other = m_other / float(stem_refs[2])
        e_vocals = m_vocals / float(stem_refs[3])
        e_total = 0.25 * (e_bass + e_drums + e_other + e_vocals)
        seg_profiles.append((f0, f1, e_bass, e_drums, e_other, e_vocals, e_total))

    vocal_totals = [p[6] for p in seg_profiles if p[5] >= 0.30]
    max_vocal_total = max(vocal_totals) if vocal_totals else 1.0
    min_vocal_total = min(vocal_totals) if vocal_totals else 0.0
    has_vocal_contrast = (len(vocal_totals) >= 2) and ((max_vocal_total - min_vocal_total) > 0.12)

    predictions: list[RawPhrasePrediction] = []
    n_segs = len(seg_profiles)
    for seg_idx, (f0, f1, e_bass, e_drums, e_other, e_vocals, e_total) in enumerate(seg_profiles):
        t_start = min(duration_seconds, f0 / ALLIN1_FPS)
        t_end = (
            duration_seconds if seg_idx == (n_segs - 1) else min(duration_seconds, f1 / ALLIN1_FPS)
        )
        if t_end <= t_start:
            continue

        has_bass = e_bass >= 0.30
        has_drums = e_drums >= 0.30
        has_other = e_other >= 0.25
        has_vocals = e_vocals >= 0.30

        is_intro_shape = not has_vocals and (not (has_drums and has_bass) or e_total < 0.72)
        is_outro_shape = not has_vocals and (not (has_drums and has_bass) or e_total < 0.65)
        if seg_idx == 0 and n_segs >= 2 and is_intro_shape:
            label = PhraseLabel.INTRO
            conf = 0.85
        elif seg_idx == (n_segs - 1) and n_segs >= 2 and is_outro_shape:
            label = PhraseLabel.OUTRO
            conf = 0.85
        elif has_vocals:
            if not has_drums and not has_bass:
                label = PhraseLabel.BRIDGE
                conf = 0.78
            elif has_vocal_contrast and e_total >= (0.5 * (max_vocal_total + min_vocal_total)):
                label = PhraseLabel.CHORUS
                conf = min(0.95, 0.72 + 0.25 * (e_total - min_vocal_total))
            elif (
                not has_vocal_contrast and has_drums and has_bass and has_other and e_total >= 0.78
            ):
                label = PhraseLabel.CHORUS
                conf = 0.82
            else:
                label = PhraseLabel.VERSE
                conf = 0.80
        else:
            if has_drums and has_bass and e_drums >= 0.65 and e_bass >= 0.65:
                label = PhraseLabel.DROP
                conf = 0.84
            elif not has_drums or (not has_bass and e_total < 0.55):
                label = PhraseLabel.BREAKDOWN
                conf = 0.82
            else:
                label = PhraseLabel.INST
                conf = 0.75

        predictions.append(
            RawPhrasePrediction(
                label=label,
                start_seconds=t_start,
                end_seconds=t_end,
                confidence=float(np.clip(conf, 0.0, 1.0)),
            )
        )

    if not predictions:
        return (
            RawPhrasePrediction(
                label=PhraseLabel.INST,
                start_seconds=0.0,
                end_seconds=duration_seconds,
                confidence=0.5,
            ),
        )
    return tuple(predictions)


# ---------------------------------------------------------------------------
# Downbeat Snapping & Magnetic 4-/8-/16-Bar Timeline Quantization
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SnapAnchor:
    frame: int
    time_seconds: float
    bar_index: int
    is_real_downbeat: bool


def _build_snap_anchors(beat_grid: BeatGrid) -> tuple[_SnapAnchor, ...]:
    sr = beat_grid.sample_rate_hz
    total_frames = beat_grid.total_frames
    duration_seconds = beat_grid.duration_seconds
    bar_seconds = (60.0 / beat_grid.nominal_bpm) * float(beat_grid.beats_per_bar)
    downbeats = beat_grid.downbeats

    anchors: list[_SnapAnchor] = []
    if downbeats:
        first_db = downbeats[0]
        if first_db.sample_frame > 0 and first_db.time_seconds > 0.0 and first_db.bar_index > 0:
            anchors.append(
                _SnapAnchor(frame=0, time_seconds=0.0, bar_index=0, is_real_downbeat=False)
            )
        for db in downbeats:
            anchors.append(
                _SnapAnchor(
                    frame=db.sample_frame,
                    time_seconds=db.time_seconds,
                    bar_index=db.bar_index,
                    is_real_downbeat=True,
                )
            )
        last_db = downbeats[-1]
        tail_seconds = max(0.0, duration_seconds - last_db.time_seconds)
        tail_bars = max(1, round(tail_seconds / max(bar_seconds, 1e-6)))
        end_time = max(duration_seconds, last_db.time_seconds + (1.0 / float(sr)))
        anchors.append(
            _SnapAnchor(
                frame=total_frames,
                time_seconds=end_time,
                bar_index=last_db.bar_index + tail_bars,
                is_real_downbeat=False,
            )
        )
    else:
        # BeatGrid with no downbeat markers: synthesize regular virtual bar anchors.
        bar_idx = 0
        t_sec = 0.0
        while True:
            frame = round(t_sec * sr)
            if frame >= total_frames:
                break
            if not anchors or frame > anchors[-1].frame:
                anchors.append(
                    _SnapAnchor(
                        frame=frame,
                        time_seconds=frame / float(sr),
                        bar_index=bar_idx,
                        is_real_downbeat=False,
                    )
                )
            bar_idx += 1
            t_sec = bar_idx * bar_seconds
        end_bar = (anchors[-1].bar_index + 1) if anchors else 1
        end_time = max(
            duration_seconds,
            (anchors[-1].time_seconds + (1.0 / float(sr))) if anchors else duration_seconds,
        )
        anchors.append(
            _SnapAnchor(
                frame=total_frames,
                time_seconds=end_time,
                bar_index=end_bar,
                is_real_downbeat=False,
            )
        )

    return tuple(anchors)


def _nearest_anchor_index(
    target_seconds: float,
    anchors: Sequence[_SnapAnchor],
    *,
    allowed_indices: Sequence[int],
) -> int:
    return min(
        allowed_indices,
        key=lambda idx: (abs(anchors[idx].time_seconds - target_seconds), anchors[idx].frame),
    )


def snap_phrases_to_downbeats(
    raw_predictions: Sequence[RawPhrasePrediction],
    beat_grid: BeatGrid,
    *,
    merge_adjacent_same_label: bool = True,
) -> tuple[PhraseSegment, ...]:
    """Snap raw phrase boundaries onto ``beat_grid.downbeats`` preserving all contract invariants.

    Handles pickup intros preceding Bar 1, track tails up to ``beat_grid.total_frames``,
    collapsing near-zero/degenerate segments, and merging adjacent duplicate labels.
    """
    if not isinstance(beat_grid, BeatGrid):
        raise ContractValidationError(
            f"beat_grid must be a BeatGrid, got {type(beat_grid).__name__}."
        )
    if not raw_predictions:
        raise ContractValidationError(
            "raw_predictions must contain at least one RawPhrasePrediction."
        )

    anchors = _build_snap_anchors(beat_grid)
    all_indices = tuple(range(len(anchors)))
    last_anchor_idx = len(anchors) - 1
    db_indices = tuple(i for i, a in enumerate(anchors) if a.is_real_downbeat)
    internal_indices = db_indices if db_indices else all_indices
    end_allowed_pool = tuple(sorted({*internal_indices, last_anchor_idx}))

    sorted_preds = sorted(raw_predictions, key=lambda p: (p.start_seconds, p.end_seconds))
    n_preds = len(sorted_preds)

    # Step 1: Snap each segment start/end to anchors while preventing overlaps.
    snapped_drafts: list[tuple[PhraseLabel, int, int, float]] = []
    min_start_idx = 0
    contiguous_chain_end: float | None = None

    for idx, pred in enumerate(sorted_preds):
        is_last = idx == (n_preds - 1)
        is_contiguous = False

        if not snapped_drafts:
            start_candidates = all_indices[:-1]
            start_idx = _nearest_anchor_index(
                pred.start_seconds, anchors, allowed_indices=start_candidates
            )
        else:
            # Stay contiguous with the last kept segment only when no unbridged gap intervened.
            is_contiguous = (
                contiguous_chain_end is not None
                and pred.start_seconds <= contiguous_chain_end + 1e-6
            )
            if is_contiguous:
                start_idx = min_start_idx
            else:
                valid_starts = tuple(i for i in internal_indices if i >= min_start_idx)
                if not valid_starts:
                    valid_starts = tuple(i for i in all_indices[:-1] if i >= min_start_idx)
                if not valid_starts:
                    contiguous_chain_end = None
                    continue
                start_idx = _nearest_anchor_index(
                    pred.start_seconds, anchors, allowed_indices=valid_starts
                )

        if is_last:
            end_candidates = tuple(i for i in all_indices if i >= start_idx)
        else:
            # Include start_idx so tiny leading/interior segments collapse to zero length
            # instead of inflating across a full pickup bar.
            end_candidates = tuple(
                sorted({start_idx, *(i for i in end_allowed_pool if i >= start_idx)})
            )
            if not end_candidates:
                end_candidates = tuple(i for i in all_indices if i >= start_idx)

        end_idx = _nearest_anchor_index(pred.end_seconds, anchors, allowed_indices=end_candidates)
        if end_idx <= start_idx:
            # Degenerate zero-length segment after snapping: collapse cleanly without pulling
            # subsequent post-gap segments backward across an unbridged gap.
            if is_contiguous and contiguous_chain_end is not None:
                contiguous_chain_end = max(contiguous_chain_end, pred.end_seconds)
            else:
                contiguous_chain_end = None
            continue

        snapped_drafts.append((pred.label, start_idx, end_idx, float(pred.confidence)))
        min_start_idx = end_idx
        contiguous_chain_end = pred.end_seconds

    # If every raw prediction collapsed (e.g. ultra-short track), emit one full-span phrase.
    if not snapped_drafts:
        dominant = max(
            sorted_preds,
            key=lambda p: (p.end_seconds - p.start_seconds, p.confidence),
        )
        snapped_drafts.append((dominant.label, 0, len(anchors) - 1, float(dominant.confidence)))

    # Step 2: Merge adjacent segments sharing the exact same PhraseLabel (when contiguous).
    merged: list[tuple[PhraseLabel, int, int, float]] = []
    for label, s_idx, e_idx, conf in snapped_drafts:
        if (
            merge_adjacent_same_label
            and merged
            and merged[-1][0] is label
            and merged[-1][2] == s_idx
        ):
            prev_label, prev_s, prev_e, prev_conf = merged[-1]
            prev_dur = max(1, anchors[prev_e].frame - anchors[prev_s].frame)
            cur_dur = max(1, anchors[e_idx].frame - anchors[s_idx].frame)
            weighted_conf = ((prev_conf * prev_dur) + (conf * cur_dur)) / float(prev_dur + cur_dur)
            merged[-1] = (prev_label, prev_s, e_idx, float(np.clip(weighted_conf, 0.0, 1.0)))
        else:
            merged.append((label, s_idx, e_idx, conf))

    # Step 3: Materialize contract-validated PhraseSegment tuples.
    result: list[PhraseSegment] = []
    for label, s_idx, e_idx, conf in merged:
        a_start = anchors[s_idx]
        a_end = anchors[e_idx]
        result.append(
            PhraseSegment(
                label=label,
                start_seconds=a_start.time_seconds,
                end_seconds=a_end.time_seconds,
                start_frame=a_start.frame,
                end_frame=a_end.frame,
                start_bar=a_start.bar_index,
                end_bar=a_end.bar_index,
                confidence=float(np.clip(conf, 0.0, 1.0)),
                snapped_to_downbeat=a_start.is_real_downbeat,
            )
        )

    return tuple(result)


def snap_frame_to_phrase_boundary(
    target_frame: int,
    beat_grid: BeatGrid,
    phrases: Sequence[PhraseSegment] = (),
    *,
    phrase_bars: int = 8,
    magnetic_radius_frames: int | None = None,
    bypass_snap: bool = False,
) -> PhraseSnapResult:
    """Snap a timeline frame to 4-/8-/16-bar phrase boundaries for magnetic arrangement.

    Combines explicit ``PhraseSegment`` boundaries with ``phrase_bars``-quantized
    downbeats aligned to Bar 1. Set ``bypass_snap=True`` when a DJ holds a modifier
    key for millisecond groove-pocket nudging.
    """
    if isinstance(target_frame, bool) or not isinstance(target_frame, int):
        raise ContractValidationError(
            f"target_frame must be an integer, got {type(target_frame).__name__}."
        )
    if not isinstance(beat_grid, BeatGrid):
        raise ContractValidationError(
            f"beat_grid must be a BeatGrid, got {type(beat_grid).__name__}."
        )
    if not (0 <= target_frame <= beat_grid.total_frames):
        raise ContractValidationError(
            f"target_frame ({target_frame}) must be in [0, {beat_grid.total_frames}]."
        )
    if isinstance(phrase_bars, bool) or phrase_bars not in SUPPORTED_PHRASE_GRID_BARS:
        raise ContractValidationError(
            f"phrase_bars must be one of {SUPPORTED_PHRASE_GRID_BARS}, got {phrase_bars!r}."
        )
    if magnetic_radius_frames is not None and (
        isinstance(magnetic_radius_frames, bool)
        or not isinstance(magnetic_radius_frames, int)
        or magnetic_radius_frames < 0
    ):
        raise ContractValidationError(
            f"magnetic_radius_frames must be an int >= 0, got {magnetic_radius_frames!r}."
        )

    sr = beat_grid.sample_rate_hz
    downbeats = beat_grid.downbeats
    nearest_bar = 0
    if downbeats:
        nearest_db = min(downbeats, key=lambda db: abs(db.sample_frame - target_frame))
        nearest_bar = nearest_db.bar_index

    if bypass_snap:
        return PhraseSnapResult(
            snapped_frame=target_frame,
            snapped_seconds=target_frame / float(sr),
            bar_index=nearest_bar,
            phrase_label=None,
            distance_frames=0,
            snapped=False,
        )

    # Candidate map: frame -> (bar_index, phrase_label | None, is_explicit_phrase_start)
    candidates: dict[int, tuple[int, PhraseLabel | None, bool]] = {}

    if downbeats:
        base_bar = downbeats[0].bar_index
        for db in downbeats:
            if (db.bar_index - base_bar) % phrase_bars == 0:
                candidates[db.sample_frame] = (db.bar_index, None, False)
    else:
        candidates[0] = (0, None, False)

    for phrase in phrases:
        candidates[phrase.start_frame] = (phrase.start_bar, phrase.label, True)
        if phrase.end_frame not in candidates:
            candidates[phrase.end_frame] = (phrase.end_bar, phrase.label, False)

    best_frame = min(
        candidates.keys(),
        key=lambda f: (abs(f - target_frame), not candidates[f][2], f),
    )
    distance = abs(best_frame - target_frame)
    if magnetic_radius_frames is not None and distance > magnetic_radius_frames:
        return PhraseSnapResult(
            snapped_frame=target_frame,
            snapped_seconds=target_frame / float(sr),
            bar_index=nearest_bar,
            phrase_label=None,
            distance_frames=0,
            snapped=False,
        )

    best_bar, best_label, _ = candidates[best_frame]
    return PhraseSnapResult(
        snapped_frame=best_frame,
        snapped_seconds=best_frame / float(sr),
        bar_index=best_bar,
        phrase_label=best_label,
        distance_frames=distance,
        snapped=True,
    )


# ---------------------------------------------------------------------------
# ONNX & allin1 Adapter Execution Helpers
# ---------------------------------------------------------------------------


def _run_onnx_phrase_inference(
    handle: OnnxSessionHandle,
    specs_4_t_f: NDArray[np.float32],
    *,
    class_labels: tuple[PhraseLabel, ...],
    scores_are_logits: bool,
) -> PhraseActivations:
    session = handle.session
    inputs = session.get_inputs()
    if not inputs:
        raise AudioProcessingError("ONNX phrase model declares no input tensors.")

    input_meta = inputs[0]
    input_shape = tuple(input_meta.shape)
    n_stems, n_frames, n_bins = specs_4_t_f.shape

    if len(input_shape) == 4:
        if input_shape[2] == n_bins and input_shape[3] != n_bins:
            feed = np.ascontiguousarray(
                np.transpose(specs_4_t_f, (0, 2, 1))[np.newaxis, :, :, :],
                dtype=np.float32,
            )
        else:
            feed = np.ascontiguousarray(specs_4_t_f[np.newaxis, :, :, :], dtype=np.float32)
    elif len(input_shape) == 3:
        if input_shape[1] == n_bins and input_shape[2] != n_bins:
            feed = np.ascontiguousarray(np.transpose(specs_4_t_f, (0, 2, 1)), dtype=np.float32)
        else:
            feed = np.ascontiguousarray(specs_4_t_f, dtype=np.float32)
    else:
        raise AudioProcessingError(
            f"Unsupported ONNX phrase model input rank {len(input_shape)} (shape {input_shape}); "
            f"expected (1, {n_stems}, T, {n_bins}) or ({n_stems}, T, {n_bins})."
        )

    try:
        raw_outputs = session.run(None, {input_meta.name: feed})
    except Exception as err:
        raise AudioProcessingError(f"ONNX phrase inference failed: {err}") from err

    output_metas = session.get_outputs()
    n_classes = len(class_labels)

    if len(raw_outputs) >= 2:
        names = [m.name.lower() for m in output_metas] if output_metas else []
        b_idx: int | None = None
        l_idx: int | None = None
        for i, name in enumerate(names):
            if "bound" in name or "seg" in name:
                if b_idx is None:
                    b_idx = i
            elif ("label" in name or "func" in name or "class" in name) and l_idx is None:
                l_idx = i
        if b_idx is None and l_idx is None:
            b_idx, l_idx = 0, 1
        elif b_idx is None:
            assert l_idx is not None
            b_idx = next(i for i in range(len(raw_outputs)) if i != l_idx)
        elif l_idx is None:
            l_idx = next(i for i in range(len(raw_outputs)) if i != b_idx)

        b_arr = np.asarray(raw_outputs[b_idx], dtype=np.float32)
        while b_arr.ndim > 1 and (b_arr.shape[0] == 1 or b_arr.shape[-1] == 1):
            b_arr = b_arr[0] if b_arr.shape[0] == 1 else b_arr[..., 0]

        l_arr = np.asarray(raw_outputs[l_idx], dtype=np.float32)
        if l_arr.ndim == 3 and l_arr.shape[0] == 1:
            l_arr = l_arr[0]

        labels_cf: bool | None = None
        if l_idx < len(output_metas):
            out_shape = tuple(output_metas[l_idx].shape)
            inner_shape = out_shape[1:] if len(out_shape) == 3 else out_shape
            if len(inner_shape) == 2:
                if inner_shape[0] == n_classes and inner_shape[1] != n_classes:
                    labels_cf = True
                elif inner_shape[1] == n_classes and inner_shape[0] != n_classes:
                    labels_cf = False

        return PhraseActivations(
            boundary_scores=np.ascontiguousarray(b_arr, dtype=np.float32),
            label_scores=np.ascontiguousarray(l_arr, dtype=np.float32),
            fps=ALLIN1_FPS,
            class_labels=class_labels,
            scores_are_logits=scores_are_logits,
            labels_channels_first=labels_cf,
        )

    if len(raw_outputs) == 1:
        combined = np.asarray(raw_outputs[0], dtype=np.float32)
        if combined.ndim == 3 and combined.shape[0] == 1:
            combined = combined[0]
        if combined.ndim == 2:
            is_time_first = combined.shape == (n_frames, 1 + n_classes)
            is_channels_first = combined.shape == (1 + n_classes, n_frames)
            prefer_cf = False
            if is_time_first and is_channels_first and output_metas:
                out_shape = tuple(output_metas[0].shape)
                inner_shape = out_shape[1:] if len(out_shape) == 3 else out_shape
                if (
                    len(inner_shape) == 2
                    and inner_shape[0] == 1 + n_classes
                    and inner_shape[1] != 1 + n_classes
                ):
                    prefer_cf = True
            if is_time_first and not prefer_cf:
                return PhraseActivations(
                    boundary_scores=np.ascontiguousarray(combined[:, 0], dtype=np.float32),
                    label_scores=np.ascontiguousarray(combined[:, 1:], dtype=np.float32),
                    fps=ALLIN1_FPS,
                    class_labels=class_labels,
                    scores_are_logits=scores_are_logits,
                    labels_channels_first=False,
                )
            if is_channels_first:
                return PhraseActivations(
                    boundary_scores=np.ascontiguousarray(combined[0, :], dtype=np.float32),
                    label_scores=np.ascontiguousarray(combined[1:, :], dtype=np.float32),
                    fps=ALLIN1_FPS,
                    class_labels=class_labels,
                    scores_are_logits=scores_are_logits,
                    labels_channels_first=True,
                )
        raise AudioProcessingError(
            f"Unsupported single-output ONNX phrase shape {combined.shape}; "
            f"expected (1, T, {1 + n_classes}) or (1, {1 + n_classes}, T)."
        )

    raise AudioProcessingError("ONNX phrase model produced zero output tensors.")


def _extract_raw_predictions_from_allin1_result(
    result: object,
    *,
    duration_seconds: float,
) -> tuple[RawPhrasePrediction, ...]:
    """Parse segment objects or dicts returned by ``allin1.analyze``."""
    if isinstance(result, Sequence) and not isinstance(result, (str, bytes)):
        if len(result) == 0:
            raise AudioProcessingError("allin1 returned an empty result sequence.")
        target = result[0]
    else:
        target = result
    raw_segments = (
        target.get("segments") if isinstance(target, Mapping) else getattr(target, "segments", None)
    )
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)):
        raise AudioProcessingError("allin1 result did not contain a valid `segments` sequence.")

    preds: list[RawPhrasePrediction] = []
    for seg in raw_segments:
        if isinstance(seg, Mapping):
            raw_label = seg.get("label")
            start_s = seg.get("start")
            end_s = seg.get("end")
            conf = seg.get("confidence", 1.0)
        else:
            raw_label = getattr(seg, "label", None)
            start_s = getattr(seg, "start", None)
            end_s = getattr(seg, "end", None)
            conf = getattr(seg, "confidence", 1.0)

        if not isinstance(raw_label, (str, PhraseLabel)):
            raise AudioProcessingError(f"Invalid allin1 segment label: {raw_label!r}.")
        if (
            isinstance(start_s, bool)
            or not isinstance(start_s, (int, float))
            or not math.isfinite(start_s)
            or isinstance(end_s, bool)
            or not isinstance(end_s, (int, float))
            or not math.isfinite(end_s)
        ):
            raise AudioProcessingError(f"Invalid allin1 segment bounds: ({start_s!r}, {end_s!r}).")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf):
            raise AudioProcessingError(f"Invalid allin1 segment confidence: {conf!r}.")
        try:
            mapped_label = map_phrase_label(raw_label)
        except ContractValidationError as err:
            raise AudioProcessingError(
                f"Invalid allin1 segment label {raw_label!r}: {err}"
            ) from err
        s_clamped = max(0.0, min(duration_seconds, float(start_s)))
        e_clamped = max(0.0, min(duration_seconds, float(end_s)))
        if e_clamped <= s_clamped:
            continue
        preds.append(
            RawPhrasePrediction(
                label=mapped_label,
                start_seconds=s_clamped,
                end_seconds=e_clamped,
                confidence=float(np.clip(float(conf), 0.0, 1.0)),
            )
        )

    if not preds:
        raise AudioProcessingError("allin1 returned zero positive-duration phrase segments.")
    return tuple(preds)


# ---------------------------------------------------------------------------
# AllInOnePhraseSegmenter (Conforming to contracts.PhraseSegmenter Protocol)
# ---------------------------------------------------------------------------


class AllInOnePhraseSegmenter:
    """Stem-fed functional phrase segmenter implementing ``contracts.PhraseSegmenter``.

    Accepts 4 pre-separated Track-B stems (``.wav``/``.flac`` or cached ``.f32`` memmaps),
    supports ``allin1`` ``demix_dir`` staging (zero redundant Demucs inference), 100 FPS
    4-stem ONNX / callable models, and a built-in deterministic Track-B DSP backend,
    snapping every boundary onto ``beat_this`` ``BeatGrid.downbeats``.
    """

    def __init__(
        self,
        *,
        backend: PhraseBackend = PhraseBackend.AUTO,
        model_path: Path | str | None = None,
        checkpoint: ModelCheckpointRef | None = None,
        verify_sha256: bool = False,
        prefer_gpu: bool = True,
        preferred_providers: Sequence[str] | None = None,
        allow_cpu_fallback: bool = True,
        predictor_fn: PhrasePredictorCallable | None = None,
        allin1_demix_root: Path | None = None,
        allin1_demix_subdir: str | None = _ALLIN1_DEFAULT_DEMIX_SUBDIR,
        allin1_module: object | None = None,
        class_labels: tuple[PhraseLabel, ...] = ALLIN1_FUNCTIONAL_LABELS,
        scores_are_logits: bool = True,
        boundary_threshold: float = 0.35,
        min_section_seconds: float = 2.0,
        merge_adjacent_same_label: bool = True,
    ) -> None:
        if not isinstance(backend, PhraseBackend):
            raise ContractValidationError(f"backend must be a PhraseBackend, got {backend!r}.")
        if checkpoint is not None:
            validate_track_b_model(checkpoint)
        if model_path is not None:
            validate_track_b_model_path(model_path)
            if verify_sha256 and checkpoint is None:
                raise ContractValidationError(
                    "verify_sha256=True requires checkpoint when model_path is provided."
                )
        if not class_labels:
            raise ContractValidationError("class_labels must be non-empty.")
        if (
            isinstance(boundary_threshold, bool)
            or not isinstance(boundary_threshold, (int, float))
            or not math.isfinite(boundary_threshold)
            or not (0.0 <= float(boundary_threshold) <= 1.0)
        ):
            raise ContractValidationError(
                f"boundary_threshold must be in [0.0, 1.0], got {boundary_threshold!r}."
            )
        if (
            isinstance(min_section_seconds, bool)
            or not isinstance(min_section_seconds, (int, float))
            or not math.isfinite(min_section_seconds)
            or float(min_section_seconds) <= 0.0
        ):
            raise ContractValidationError(
                f"min_section_seconds must be > 0, got {min_section_seconds!r}."
            )

        self._requested_backend = backend
        self._model_path = Path(model_path) if model_path is not None else None
        self._checkpoint = checkpoint
        self._verify_sha256 = bool(verify_sha256)
        self._prefer_gpu = bool(prefer_gpu)
        self._preferred_providers = (
            tuple(preferred_providers) if preferred_providers is not None else None
        )
        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self._predictor_fn = predictor_fn
        self._allin1_demix_root = allin1_demix_root
        self._allin1_demix_subdir = allin1_demix_subdir
        self._allin1_module = allin1_module
        self._class_labels = tuple(class_labels)
        self._scores_are_logits = bool(scores_are_logits)
        self._boundary_threshold = float(boundary_threshold)
        self._min_section_seconds = float(min_section_seconds)
        self._merge_adjacent_same_label = bool(merge_adjacent_same_label)

        self._onnx_handle: OnnxSessionHandle | None = None
        self._resolved_backend: PhraseBackend = self._resolve_and_init_backend()

    @property
    def backend(self) -> PhraseBackend:
        return self._requested_backend

    @property
    def resolved_backend(self) -> PhraseBackend:
        return self._resolved_backend

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self._onnx_handle.active_providers if self._onnx_handle is not None else ()

    def _resolve_and_init_backend(self) -> PhraseBackend:
        if self._predictor_fn is not None:
            if self._requested_backend not in (PhraseBackend.AUTO, PhraseBackend.CALLABLE):
                raise AudioProcessingError(
                    f"Cannot combine predictor_fn with backend={self._requested_backend.value!r}."
                )
            return PhraseBackend.CALLABLE

        if self._requested_backend is PhraseBackend.CALLABLE:
            raise AudioProcessingError(
                "backend=PhraseBackend.CALLABLE requires a non-None predictor_fn."
            )

        if self._requested_backend is PhraseBackend.DSP_FALLBACK:
            return PhraseBackend.DSP_FALLBACK

        if self._requested_backend is PhraseBackend.ONNX:
            self._init_onnx_backend()
            return PhraseBackend.ONNX

        if self._requested_backend is PhraseBackend.ALLIN1:
            self._resolve_allin1_module()
            return PhraseBackend.ALLIN1

        # AUTO routing: prefer ONNX checkpoint if supplied, else explicit allin1 module, else DSP.
        if self._model_path is not None:
            self._init_onnx_backend()
            return PhraseBackend.ONNX
        if self._allin1_module is not None:
            return PhraseBackend.ALLIN1
        return PhraseBackend.DSP_FALLBACK

    def _init_onnx_backend(self) -> None:
        if self._model_path is None:
            raise AudioProcessingError(
                "ONNX phrase backend requires a local .onnx checkpoint path."
            )
        expected_sha = (
            self._checkpoint.sha256
            if (self._verify_sha256 and self._checkpoint is not None)
            else None
        )
        self._onnx_handle = create_onnx_inference_session(
            self._model_path,
            preferred_providers=self._preferred_providers,
            prefer_gpu=self._prefer_gpu,
            allow_cpu_fallback=self._allow_cpu_fallback,
            expected_sha256=expected_sha,
            checkpoint=self._checkpoint,
        )

    def _resolve_allin1_module(self) -> object:
        if self._allin1_module is not None:
            return self._allin1_module
        try:
            return importlib.import_module("allin1")
        except ImportError as err:
            raise AudioProcessingError(
                "Optional package `allin1` is not installed. Use PhraseBackend.ONNX, "
                "PhraseBackend.CALLABLE, or PhraseBackend.DSP_FALLBACK (Demucs downloads "
                "are strictly disabled under Track B)."
            ) from err

    def _run_allin1_adapter(
        self,
        validated_paths: Mapping[StemKind, Path],
        beat_grid: BeatGrid,
    ) -> tuple[RawPhrasePrediction, ...]:
        allin1_mod = self._resolve_allin1_module()
        analyze_fn = getattr(allin1_mod, "analyze", None)
        if not callable(analyze_fn):
            raise AudioProcessingError(
                "Provided allin1 module does not expose a callable `analyze`."
            )

        # Generate a unique per-invocation track_name (content hash prefix + unique token)
        # so concurrent callers sharing allin1_demix_root never overwrite each other's stems.
        hasher = hashlib.sha256()
        for stem in REQUIRED_PHRASE_STEMS:
            resolved_stem = validated_paths[stem].resolve()
            stat_info = resolved_stem.stat()
            hasher.update(
                f"{stem.value}:{resolved_stem}:{stat_info.st_size}:{stat_info.st_mtime_ns}\n".encode()
            )
        track_name = f"track_{hasher.hexdigest()[:12]}_{uuid.uuid4().hex[:12]}"

        # Never run without pre-staged Track-B stems + real mix WAV so Demucs is never triggered.
        if self._allin1_demix_root is not None:
            staged = stage_allin1_demix_dir(
                validated_paths,
                self._allin1_demix_root,
                track_name=track_name,
                sample_rate_hz=beat_grid.sample_rate_hz,
                total_frames=beat_grid.total_frames,
                subdir=self._allin1_demix_subdir,
                materialize_mix=True,
            )
            try:
                return self._invoke_allin1_on_staged(allin1_mod, analyze_fn, staged, beat_grid)
            finally:
                with _ALLIN1_STAGING_LOCK:
                    if staged.track_audio_path is not None:
                        with contextlib.suppress(OSError):
                            staged.track_audio_path.unlink(missing_ok=True)
                        with contextlib.suppress(OSError):
                            mix_dir = staged.track_audio_path.parent
                            if mix_dir.is_dir() and not any(mix_dir.iterdir()):
                                mix_dir.rmdir()
                    shutil.rmtree(staged.track_dir, ignore_errors=True)
                    with contextlib.suppress(OSError):
                        parent_dir = staged.track_dir.parent
                        if (
                            parent_dir != staged.demix_dir
                            and parent_dir.is_dir()
                            and not any(parent_dir.iterdir())
                        ):
                            parent_dir.rmdir()

        with tempfile.TemporaryDirectory(prefix="mashup_allin1_demix_") as tmp_dir:
            staged = stage_allin1_demix_dir(
                validated_paths,
                Path(tmp_dir),
                track_name=track_name,
                sample_rate_hz=beat_grid.sample_rate_hz,
                total_frames=beat_grid.total_frames,
                subdir=self._allin1_demix_subdir,
                materialize_mix=True,
            )
            return self._invoke_allin1_on_staged(allin1_mod, analyze_fn, staged, beat_grid)

    @staticmethod
    @contextlib.contextmanager
    def _guard_against_demucs_execution(
        allin1_mod: object,
        staged: StagedDemixLayout,
    ) -> Generator[None]:
        """Block ``allin1.demix`` / ``demucs`` from ever downloading or executing HTDemucs.

        Uses brief refcounted patching so concurrent ``segment_phrases()`` calls overlap
        safely without serializing on the guard lock while still blocking any unstaged
        Demucs execution.
        """
        expected_stems = ("bass.wav", "drums.wav", "other.wav", "vocals.wav")

        def _track_b_demix_guard(
            paths: object,
            demix_dir: object = None,
            *_args: object,
            **_kwargs: object,
        ) -> list[Path]:
            items = (
                list(paths)
                if isinstance(paths, Sequence) and not isinstance(paths, (str, bytes, Path))
                else [paths]
            )
            resolved_dirs: list[Path] = []
            for item in items:
                item_path = Path(str(item))
                with _ALLIN1_DEMUX_GUARD_LOCK:
                    candidate_dirs = list(_ACTIVE_STAGED_DEMIX_DIRS.get(item_path.stem, ()))
                matched_dir: Path | None = None
                if demix_dir is not None:
                    with contextlib.suppress(OSError):
                        demix_root = Path(str(demix_dir)).resolve()
                        for cdir in reversed(candidate_dirs):
                            if cdir.resolve().is_relative_to(demix_root) and all(
                                (cdir / name).is_file() for name in expected_stems
                            ):
                                matched_dir = cdir
                                break
                if matched_dir is None:
                    for cdir in reversed(candidate_dirs):
                        if all((cdir / name).is_file() for name in expected_stems):
                            matched_dir = cdir
                            break
                if matched_dir is not None:
                    resolved_dirs.append(matched_dir)
                else:
                    raise LicenseComplianceError(
                        "Blocked prohibited Demucs/HTDemucs auto-demix attempt inside allin1 "
                        f"for {item_path.name!r}; Track B requires pre-staged stems."
                    )
            return resolved_dirs

        acquired_keys: list[tuple[int, str]] = []
        with _ALLIN1_DEMUX_GUARD_LOCK:
            _ACTIVE_STAGED_DEMIX_DIRS.setdefault(staged.track_name, []).append(staged.track_dir)
            targets: list[tuple[object, str]] = []
            demix_attr = getattr(allin1_mod, "demix", None)
            if callable(demix_attr):
                targets.append((allin1_mod, "demix"))
            elif demix_attr is not None and callable(getattr(demix_attr, "demix", None)):
                targets.append((demix_attr, "demix"))
            for mod_name in ("allin1.demix", "allin1.analyze"):
                mod_obj = sys.modules.get(mod_name)
                if mod_obj is not None and callable(getattr(mod_obj, "demix", None)):
                    targets.append((mod_obj, "demix"))

            seen_pairs: set[tuple[int, str]] = set()
            for obj, attr_name in targets:
                pair_key = (id(obj), attr_name)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                existing = _ACTIVE_DEMIX_PATCHES.get(pair_key)
                if existing is not None:
                    e_obj, e_attr, e_orig, e_count = existing
                    _ACTIVE_DEMIX_PATCHES[pair_key] = (e_obj, e_attr, e_orig, e_count + 1)
                    acquired_keys.append(pair_key)
                else:
                    orig = getattr(obj, attr_name)
                    try:
                        setattr(obj, attr_name, _track_b_demix_guard)
                        _ACTIVE_DEMIX_PATCHES[pair_key] = (obj, attr_name, orig, 1)
                        acquired_keys.append(pair_key)
                    except (AttributeError, TypeError):
                        pass

        try:
            yield
        finally:
            with _ALLIN1_DEMUX_GUARD_LOCK:
                active_dirs = _ACTIVE_STAGED_DEMIX_DIRS.get(staged.track_name)
                if active_dirs is not None:
                    with contextlib.suppress(ValueError):
                        active_dirs.remove(staged.track_dir)
                    if not active_dirs:
                        _ACTIVE_STAGED_DEMIX_DIRS.pop(staged.track_name, None)
                for pair_key in reversed(acquired_keys):
                    entry = _ACTIVE_DEMIX_PATCHES.get(pair_key)
                    if entry is None:
                        continue
                    e_obj, e_attr, e_orig, e_count = entry
                    if e_count <= 1:
                        _ACTIVE_DEMIX_PATCHES.pop(pair_key, None)
                        with contextlib.suppress(AttributeError, TypeError):
                            setattr(e_obj, e_attr, e_orig)
                    else:
                        _ACTIVE_DEMIX_PATCHES[pair_key] = (e_obj, e_attr, e_orig, e_count - 1)

    @classmethod
    def _invoke_allin1_on_staged(
        cls,
        allin1_mod: object,
        analyze_fn: Callable[..., object],
        staged: StagedDemixLayout,
        beat_grid: BeatGrid,
    ) -> tuple[RawPhrasePrediction, ...]:
        # Verify all 4 WAV files are materialized on disk before invoking allin1.
        for stem in REQUIRED_PHRASE_STEMS:
            wav_path = staged.stem_wav_paths.get(stem)
            if wav_path is None or not wav_path.is_file() or wav_path.stat().st_size == 0:
                raise AudioProcessingError(
                    f"Refusing to run allin1: staged {stem.value} stem is missing or empty "
                    "(Demucs auto-demix is strictly prohibited under Licensing Track B)."
                )

        track_audio_path = staged.track_audio_path
        if (
            track_audio_path is None
            or not track_audio_path.is_file()
            or track_audio_path.stat().st_size == 0
            or track_audio_path.stem != staged.track_name
        ):
            raise AudioProcessingError(
                "Refusing to run allin1: materialized mix audio file is missing or mismatched."
            )

        # Build kwargs compatible with allin1.analyze while strictly passing demix_dir,
        # isolating spec_dir inside a managed temp directory (never leaking ./spec in CWD),
        # and forbidding Demucs downloads/execution.
        sig = inspect.signature(analyze_fn)
        params = sig.parameters
        kwargs: dict[str, object] = {}
        if "demix_dir" in params:
            kwargs["demix_dir"] = staged.demix_dir
        else:
            raise AudioProcessingError(
                "allin1.analyze must accept `demix_dir` so cached Track-B stems are consumed "
                "without triggering Demucs."
            )
        if "model" in params:
            kwargs["model"] = "harmonix-all"

        with tempfile.TemporaryDirectory(prefix="mashup_allin1_spec_") as spec_tmp_dir:
            if "spec_dir" in params:
                kwargs["spec_dir"] = Path(spec_tmp_dir)
                if "keep_byproducts" in params:
                    kwargs["keep_byproducts"] = True
            elif "keep_byproducts" in params:
                kwargs["keep_byproducts"] = False

            try:
                with cls._guard_against_demucs_execution(allin1_mod, staged):
                    if "paths" in params:
                        raw_result = analyze_fn(paths=track_audio_path, **kwargs)
                    else:
                        raw_result = analyze_fn(track_audio_path, **kwargs)
            except LicenseComplianceError:
                raise
            except Exception as err:
                raise AudioProcessingError(f"allin1 phrase analysis failed: {err}") from err

        return _extract_raw_predictions_from_allin1_result(
            raw_result,
            duration_seconds=beat_grid.duration_seconds,
        )

    def segment_phrases(
        self,
        stem_paths: Mapping[StemKind, Path],
        beat_grid: BeatGrid,
    ) -> tuple[PhraseSegment, ...]:
        """Segment functional song phrases from 4 cached stems and snap to ``beat_grid``."""
        if not isinstance(beat_grid, BeatGrid):
            raise ContractValidationError(
                f"beat_grid must be a BeatGrid, got {type(beat_grid).__name__}."
            )
        validated_paths = validate_four_stem_paths(stem_paths)

        if self._resolved_backend is PhraseBackend.ALLIN1:
            raw_preds = self._run_allin1_adapter(validated_paths, beat_grid)
            return snap_phrases_to_downbeats(
                raw_preds,
                beat_grid,
                merge_adjacent_same_label=self._merge_adjacent_same_label,
            )

        loaded_stems: dict[StemKind, NDArray[np.float32]] = {}
        for stem in REQUIRED_PHRASE_STEMS:
            raw_audio = load_stem_audio(
                validated_paths[stem],
                sample_rate_hz=beat_grid.sample_rate_hz,
                expected_frames=beat_grid.total_frames,
            )
            loaded_stems[stem] = _align_stem_length(raw_audio, beat_grid.total_frames)

        specs_4_t_f = extract_four_stem_100fps_spectrograms(
            loaded_stems, sample_rate_hz=beat_grid.sample_rate_hz
        )

        if self._resolved_backend is PhraseBackend.CALLABLE:
            assert self._predictor_fn is not None
            predicted = self._predictor_fn(specs_4_t_f)
            if isinstance(predicted, PhraseActivations):
                raw_preds = decode_phrase_activations(
                    predicted,
                    duration_seconds=beat_grid.duration_seconds,
                    boundary_threshold=self._boundary_threshold,
                    min_section_seconds=self._min_section_seconds,
                )
            else:
                raw_preds = tuple(predicted)
        elif self._resolved_backend is PhraseBackend.ONNX:
            assert self._onnx_handle is not None
            activations = _run_onnx_phrase_inference(
                self._onnx_handle,
                specs_4_t_f,
                class_labels=self._class_labels,
                scores_are_logits=self._scores_are_logits,
            )
            raw_preds = decode_phrase_activations(
                activations,
                duration_seconds=beat_grid.duration_seconds,
                boundary_threshold=self._boundary_threshold,
                min_section_seconds=self._min_section_seconds,
            )
        else:
            raw_preds = _predict_dsp_phrases(specs_4_t_f, beat_grid)

        return snap_phrases_to_downbeats(
            raw_preds,
            beat_grid,
            merge_adjacent_same_label=self._merge_adjacent_same_label,
        )


__all__ = [
    "ALLIN1_FPS",
    "ALLIN1_FUNCTIONAL_LABELS",
    "ALLIN1_F_MAX_HZ",
    "ALLIN1_F_MIN_HZ",
    "ALLIN1_HOP_LENGTH",
    "ALLIN1_N_BINS",
    "ALLIN1_N_FFT",
    "ALLIN1_SAMPLE_RATE_HZ",
    "ALLIN1_STEM_FILENAMES",
    "REQUIRED_PHRASE_STEMS",
    "SUPPORTED_PHRASE_GRID_BARS",
    "AllInOnePhraseSegmenter",
    "PhraseActivations",
    "PhraseBackend",
    "PhrasePredictorCallable",
    "PhraseSnapResult",
    "RawPhrasePrediction",
    "StagedDemixLayout",
    "decode_phrase_activations",
    "extract_four_stem_100fps_spectrograms",
    "load_stem_audio",
    "map_phrase_label",
    "snap_frame_to_phrase_boundary",
    "snap_phrases_to_downbeats",
    "stage_allin1_demix_dir",
    "validate_four_stem_paths",
]
