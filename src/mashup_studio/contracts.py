"""Frozen cross-module contracts, immutable payloads, and Protocols for Mashup Studio.

All domain types follow Licensing Track B (Permissive / LGPL) and enforce
strict runtime invariants so parallel Phase 1-6 implementations share a single
verified schema without circular imports.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Specification Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[str] = "1.0.0"
SUPPORTED_PROJECT_SAMPLE_RATES: Final[tuple[int, int]] = (44_100, 48_000)
DEFAULT_SAMPLE_RATE_HZ: Final[int] = 48_000
DEFAULT_CONCERT_PITCH_HZ: Final[float] = 440.0
DEFAULT_MIXING_REFERENCE_LUFS: Final[float] = -16.0
DEFAULT_VOCAL_HPF_HZ: Final[float] = 100.0
DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ: Final[float] = 246.0
DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ: Final[float] = 2_500.0
DEFAULT_TONALITY_LIMIT_HZ: Final[float] = 8_000.0

MIPMAP_HEADER_MAGIC: Final[str] = "MSMP"
MIPMAP_FORMAT_VERSION: Final[int] = 1
MIPMAP_DEFAULT_LEVELS: Final[int] = 10
MIPMAP_DEFAULT_BASE_BUCKET_FRAMES: Final[int] = 64
MIPMAP_SUMMARY_CHANNELS: Final[int] = 6  # min, max, rms, r, g, b
MIPMAP_BAND_LOW_CROSSOVER_HZ: Final[float] = 600.0
MIPMAP_BAND_HIGH_CROSSOVER_HZ: Final[float] = 4_000.0

MIN_BPM: Final[float] = 20.0
MAX_BPM: Final[float] = 400.0
MIN_SEMITONE_INTERVAL: Final[int] = -12
MAX_SEMITONE_INTERVAL: Final[int] = 12
MIN_GAIN_DB: Final[float] = -96.0
MAX_GAIN_DB: Final[float] = 12.0

EXCLUDED_COPYLEFT_PACKAGES: Final[frozenset[str]] = frozenset(
    {
        "librubberband",
        "rubberband",
        "pyrubberband",
        "pedalboard",
        "mutagen",
        "aalink",
        "essentia",
    }
)
EXCLUDED_NONCOMMERCIAL_MODELS: Final[frozenset[str]] = frozenset(
    {
        "htdemucs",
        "htdemucs_ft",
        "htdemucs_6s",
        "madmom",
    }
)
_EXCLUDED_MODEL_FAMILIES: Final[tuple[str, ...]] = ("htdemucs", "madmom")

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_COLOR_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^#[0-9A-Fa-f]{6}$")
_CAMELOT_RE: Final[re.Pattern[str]] = re.compile(r"^(1[0-2]|[1-9])([AaBb])$")
_CACHE_EXT_RE: Final[re.Pattern[str]] = re.compile(r"^\.[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*$")
_SEMVER_RE: Final[re.Pattern[str]] = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_SUPPORTED_SCHEMA_MAJOR: Final[int] = 1


# ---------------------------------------------------------------------------
# Domain Exception Hierarchy
# ---------------------------------------------------------------------------


class MashupStudioError(Exception):
    """Base domain exception for all Mashup Studio failures."""


class ContractValidationError(MashupStudioError):
    """Raised when an immutable contract payload violates a domain invariant."""


class ManifestSerializationError(MashupStudioError):
    """Raised when encoding or decoding a non-destructive .mashup manifest fails."""


class LicenseComplianceError(MashupStudioError):
    """Raised when a GPL/AGPL dependency or non-commercial model violates Track B."""


class CacheIntegrityError(MashupStudioError):
    """Raised on SHA-256 digest mismatch or corrupted cache/mipmap headers."""


class AudioProcessingError(MashupStudioError):
    """Raised when audio decoding, time-stretching, or DSP rendering fails."""


# ---------------------------------------------------------------------------
# Validation & Deterministic Math Helpers
# ---------------------------------------------------------------------------


def _require_non_empty_str(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{field_name} must be a non-empty string.")


def _require_bool(value: bool, field_name: str) -> None:
    if not isinstance(value, bool):
        raise ContractValidationError(f"{field_name} must be a bool, got {type(value).__name__}.")


def _require_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractValidationError(
            f"{field_name} must be an integer, got {type(value).__name__}."
        )


def _require_finite_float(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ContractValidationError(f"{field_name} must be a finite number, got {value!r}.")


def _require_range(
    value: float,
    field_name: str,
    *,
    low: float | None = None,
    high: float | None = None,
) -> None:
    _require_finite_float(value, field_name)
    if low is not None and value < low:
        raise ContractValidationError(f"{field_name} must be >= {low}, got {value}.")
    if high is not None and value > high:
        raise ContractValidationError(f"{field_name} must be <= {high}, got {value}.")


def _require_sample_rate(sample_rate_hz: int, field_name: str = "sample_rate_hz") -> None:
    _require_int(sample_rate_hz, field_name)
    if sample_rate_hz not in SUPPORTED_PROJECT_SAMPLE_RATES:
        raise ContractValidationError(
            f"{field_name} must be one of {SUPPORTED_PROJECT_SAMPLE_RATES}, got {sample_rate_hz}."
        )


def _validate_schema_version(schema_version: str) -> tuple[int, int, int]:
    _require_non_empty_str(schema_version, "schema_version")
    match = _SEMVER_RE.fullmatch(schema_version)
    if match is None:
        raise ContractValidationError(
            f"Invalid schema_version {schema_version!r} (expected MAJOR.MINOR.PATCH)."
        )
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if major != _SUPPORTED_SCHEMA_MAJOR:
        raise ContractValidationError(
            f"Unsupported manifest schema_version {schema_version!r} "
            f"(supported major version is {_SUPPORTED_SCHEMA_MAJOR}.x.y)."
        )
    return (major, minor, patch)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _canonical_float(value: float, digits: int = 6) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def validate_sha256(digest: str, *, field_name: str = "sha256") -> str:
    """Validate that a string is a 64-character lowercase hexadecimal SHA-256 digest."""
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ContractValidationError(
            f"{field_name} must be a 64-character lowercase hex SHA-256 digest, got {digest!r}."
        )
    return digest


def validate_track_b_package(package_name: str) -> None:
    """Reject GPL/AGPL packages disallowed under Licensing Track B."""
    _require_non_empty_str(package_name, "package_name")
    normalized = package_name.strip().lower().replace("_", "-")
    if normalized in EXCLUDED_COPYLEFT_PACKAGES:
        raise LicenseComplianceError(
            f"Package {package_name!r} is excluded under Licensing Track B (permissive/LGPL)."
        )


def tuning_offset_cents(
    tuning_frequency_hz: float,
    reference_hz: float = DEFAULT_CONCERT_PITCH_HZ,
) -> float:
    """Compute cent deviation of a track's concert pitch relative to reference A4."""
    _require_finite_float(tuning_frequency_hz, "tuning_frequency_hz")
    _require_finite_float(reference_hz, "reference_hz")
    if tuning_frequency_hz <= 0.0:
        raise ContractValidationError(
            f"tuning_frequency_hz must be > 0, got {tuning_frequency_hz}."
        )
    if reference_hz <= 0.0:
        raise ContractValidationError(f"reference_hz must be > 0, got {reference_hz}.")
    return 1200.0 * math.log2(tuning_frequency_hz / reference_hz)


def net_semitone_shift(
    semitone_interval: int,
    source_tuning_hz: float,
    master_tuning_hz: float = DEFAULT_CONCERT_PITCH_HZ,
) -> float:
    """Compute net fractional semitone shift combining note interval and micro-tuning."""
    _require_int(semitone_interval, "semitone_interval")
    if not (MIN_SEMITONE_INTERVAL <= semitone_interval <= MAX_SEMITONE_INTERVAL):
        raise ContractValidationError(
            f"semitone_interval must be in [{MIN_SEMITONE_INTERVAL}, {MAX_SEMITONE_INTERVAL}], "
            f"got {semitone_interval}."
        )
    _require_finite_float(source_tuning_hz, "source_tuning_hz")
    _require_finite_float(master_tuning_hz, "master_tuning_hz")
    if source_tuning_hz <= 0.0 or master_tuning_hz <= 0.0:
        raise ContractValidationError("Tuning frequencies must be strictly positive.")
    return float(semitone_interval) + 12.0 * math.log2(master_tuning_hz / source_tuning_hz)


def tempo_speed_ratio(source_bpm: float, target_bpm: float) -> float:
    """Return playback speed factor (BPM_target / BPM_src)."""
    _require_range(source_bpm, "source_bpm", low=MIN_BPM, high=MAX_BPM)
    _require_range(target_bpm, "target_bpm", low=MIN_BPM, high=MAX_BPM)
    return target_bpm / source_bpm


def tempo_duration_ratio(source_bpm: float, target_bpm: float) -> float:
    """Return stretched-to-unstretched duration ratio (BPM_src / BPM_target)."""
    _require_range(source_bpm, "source_bpm", low=MIN_BPM, high=MAX_BPM)
    _require_range(target_bpm, "target_bpm", low=MIN_BPM, high=MAX_BPM)
    return source_bpm / target_bpm


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class LicenseTrack(StrEnum):
    """Software distribution licensing track."""

    TRACK_B_PERMISSIVE = "track_b_permissive"
    TRACK_A_COPYLEFT = "track_a_copyleft"


class ModelLicenseTier(StrEnum):
    """Neural network checkpoint weights license classification."""

    MIT = "mit"
    MIT_ATTRIBUTION = "mit_attribution"
    GPL_EXTERNAL_DATA = "gpl_external_data"
    UNSTATED_VERIFY = "unstated_verify"
    NON_COMMERCIAL_EXCLUDED = "non_commercial_excluded"


class StemKind(StrEnum):
    """Canonical audio stem classifications supported by the timeline and cache."""

    FULL_MIX = "full_mix"
    VOCALS = "vocals"
    LEAD_VOCALS = "lead_vocals"
    BACKING_VOCALS = "backing_vocals"
    INSTRUMENTAL = "instrumental"
    DRUMS = "drums"
    BASS = "bass"
    OTHER = "other"
    GUITAR = "guitar"
    KEYS = "keys"


class PhraseLabel(StrEnum):
    """Functional song section labels produced by phrase segmentation."""

    INTRO = "intro"
    VERSE = "verse"
    CHORUS = "chorus"
    BRIDGE = "bridge"
    BREAKDOWN = "breakdown"
    DROP = "drop"
    INST = "inst"
    SOLO = "solo"
    OUTRO = "outro"
    START = "start"
    END = "end"


class MusicalMode(StrEnum):
    """Diatonic scale mode."""

    MINOR = "minor"
    MAJOR = "major"


class CamelotRing(StrEnum):
    """Camelot harmonic wheel ring (A = minor inner ring, B = major outer ring)."""

    A = "A"
    B = "B"


class VocalShiftTier(StrEnum):
    """Perceptual vocal transposition safety tier."""

    OPTIMAL = "optimal"
    CAUTION = "caution"
    SPLIT_TRANSPOSITION = "split_transposition"


class KeyProfile(StrEnum):
    """Key template profile used for HPCP correlation."""

    EDMA = "edma"
    BGATE = "bgate"
    HPCP_CUSTOM = "hpcp_custom"


class BpmRangePreset(StrEnum):
    """Genre tempo octave-folding presets."""

    BPM_70_140 = "70-140"
    BPM_90_180 = "90-180"


class MipmapDType(StrEnum):
    """Scalar element storage type for waveform mipmap payloads."""

    FLOAT32 = "float32"
    FLOAT16 = "float16"

    @property
    def byte_width(self) -> int:
        return 4 if self is MipmapDType.FLOAT32 else 2


class CueKind(StrEnum):
    """Timeline cue marker categories."""

    HOT_CUE = "hot_cue"
    PHRASE = "phrase"
    LOOP = "loop"
    VOCAL_IN = "vocal_in"
    CHORUS_DROP = "chorus_drop"


class StretchQualityMode(StrEnum):
    """Dual-mode time/pitch stretch rendering quality."""

    LIVE_PREVIEW = "live_preview"
    OFFLINE_MASTER = "offline_master"


# ---------------------------------------------------------------------------
# Portable Directory Architecture & Model Licensing
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AppDirectoryLayout:
    """OS-native portable directories resolved via platformdirs."""

    data_dir: Path
    cache_dir: Path
    config_dir: Path
    cache_quota_bytes: int | None = None

    def __post_init__(self) -> None:
        for attr_name in ("data_dir", "cache_dir", "config_dir"):
            val = getattr(self, attr_name)
            if not isinstance(val, Path) or not str(val).strip():
                raise ContractValidationError(f"{attr_name} must be a non-empty Path.")
        if self.cache_quota_bytes is not None:
            _require_int(self.cache_quota_bytes, "cache_quota_bytes")
            if self.cache_quota_bytes <= 0:
                raise ContractValidationError(
                    f"cache_quota_bytes must be > 0, got {self.cache_quota_bytes}."
                )

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def analysis_db_path(self) -> Path:
        return self.data_dir / "track_analysis.sqlite3"

    @property
    def stems_cache_dir(self) -> Path:
        return self.cache_dir / "stems"

    @property
    def mipmaps_cache_dir(self) -> Path:
        return self.cache_dir / "mipmaps"

    @property
    def stretch_cache_dir(self) -> Path:
        return self.cache_dir / "stretch"


@dataclass(frozen=True, slots=True)
class ModelCheckpointRef:
    """Verified metadata entry for an externally downloaded neural checkpoint."""

    model_id: str
    filename: str
    sha256: str
    code_license: str
    weights_tier: ModelLicenseTier
    attribution: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_id, "model_id")
        _require_non_empty_str(self.filename, "filename")
        if (
            self.filename != self.filename.strip()
            or self.filename in {".", ".."}
            or "/" in self.filename
            or "\\" in self.filename
            or ":" in self.filename
            or "\x00" in self.filename
            or Path(self.filename).name != self.filename
        ):
            raise ContractValidationError(
                f"filename must be a pure single basename with no path separators or traversal, "
                f"got {self.filename!r}."
            )
        validate_sha256(self.sha256, field_name="sha256")
        _require_non_empty_str(self.code_license, "code_license")
        if not isinstance(self.weights_tier, ModelLicenseTier):
            raise ContractValidationError(
                f"weights_tier must be a ModelLicenseTier, got {self.weights_tier!r}."
            )
        if self.attribution is not None and not isinstance(self.attribution, str):
            raise ContractValidationError(
                f"attribution must be a string or None, got {type(self.attribution).__name__}."
            )
        if self.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION and (
            self.attribution is None or not self.attribution.strip()
        ):
            raise ContractValidationError(
                "attribution is required when weights_tier is MIT_ATTRIBUTION."
            )

    def assert_track_b_allowed(self) -> None:
        """Raise LicenseComplianceError if checkpoint weights are disallowed under Track B."""
        normalized_id = self.model_id.strip().lower()
        tokens = set(re.split(r"[^a-z0-9]+", normalized_id))
        if (
            self.weights_tier is ModelLicenseTier.NON_COMMERCIAL_EXCLUDED
            or normalized_id in EXCLUDED_NONCOMMERCIAL_MODELS
            or any(
                family in tokens or family in normalized_id for family in _EXCLUDED_MODEL_FAMILIES
            )
        ):
            raise LicenseComplianceError(
                f"Model checkpoint {self.model_id!r} ({self.weights_tier.value}) "
                "is excluded under Licensing Track B."
            )


# ---------------------------------------------------------------------------
# Harmonic Key & 24-Key Camelot Wheel Contracts
# ---------------------------------------------------------------------------

_MINOR_CANONICAL_TONICS: Final[dict[int, str]] = {
    1: "Ab",
    2: "Eb",
    3: "Bb",
    4: "F",
    5: "C",
    6: "G",
    7: "D",
    8: "A",
    9: "E",
    10: "B",
    11: "F#",
    12: "Db",
}

_MAJOR_CANONICAL_TONICS: Final[dict[int, str]] = {
    1: "B",
    2: "F#",
    3: "Db",
    4: "Ab",
    5: "Eb",
    6: "Bb",
    7: "F",
    8: "C",
    9: "G",
    10: "D",
    11: "A",
    12: "E",
}

_ENHARMONIC_MINOR_TO_CAMELOT: Final[dict[str, int]] = {
    "AB": 1,
    "G#": 1,
    "EB": 2,
    "D#": 2,
    "BB": 3,
    "A#": 3,
    "F": 4,
    "E#": 4,
    "C": 5,
    "B#": 5,
    "G": 6,
    "D": 7,
    "A": 8,
    "E": 9,
    "FB": 9,
    "B": 10,
    "CB": 10,
    "F#": 11,
    "GB": 11,
    "DB": 12,
    "C#": 12,
}

_ENHARMONIC_MAJOR_TO_CAMELOT: Final[dict[str, int]] = {
    "B": 1,
    "CB": 1,
    "F#": 2,
    "GB": 2,
    "DB": 3,
    "C#": 3,
    "AB": 4,
    "G#": 4,
    "EB": 5,
    "D#": 5,
    "BB": 6,
    "A#": 6,
    "F": 7,
    "E#": 7,
    "C": 8,
    "B#": 8,
    "G": 9,
    "D": 10,
    "A": 11,
    "E": 12,
    "FB": 12,
}


@dataclass(frozen=True, slots=True)
class CamelotKey:
    """Immutable 24-key Camelot wheel coordinate with deterministic harmonic math."""

    number: int
    ring: CamelotRing

    def __post_init__(self) -> None:
        _require_int(self.number, "number")
        if not (1 <= self.number <= 12):
            raise ContractValidationError(
                f"Camelot number must be between 1 and 12, got {self.number}."
            )
        if not isinstance(self.ring, CamelotRing):
            raise ContractValidationError(f"ring must be a CamelotRing, got {self.ring!r}.")

    @property
    def code(self) -> str:
        return f"{self.number}{self.ring.value}"

    @property
    def mode(self) -> MusicalMode:
        return MusicalMode.MINOR if self.ring is CamelotRing.A else MusicalMode.MAJOR

    @property
    def open_key(self) -> str:
        open_number = ((self.number - 8) % 12) + 1
        suffix = "m" if self.ring is CamelotRing.A else "d"
        return f"{open_number}{suffix}"

    @property
    def canonical_tonic(self) -> str:
        if self.ring is CamelotRing.A:
            return _MINOR_CANONICAL_TONICS[self.number]
        return _MAJOR_CANONICAL_TONICS[self.number]

    @property
    def canonical_name(self) -> str:
        return f"{self.canonical_tonic} {self.mode.value}"

    @classmethod
    def parse(cls, value: str) -> CamelotKey:
        """Parse a Camelot string such as '11A' or '8B'."""
        _require_non_empty_str(value, "camelot_code")
        match = _CAMELOT_RE.fullmatch(value.strip())
        if match is None:
            raise ContractValidationError(f"Invalid Camelot key code: {value!r}.")
        return cls(number=int(match.group(1)), ring=CamelotRing(match.group(2).upper()))

    @classmethod
    def from_tonic_mode(cls, tonic: str, mode: MusicalMode) -> CamelotKey:
        """Resolve a tonic (including enharmonic spellings) and mode to a CamelotKey."""
        _require_non_empty_str(tonic, "tonic")
        if not isinstance(mode, MusicalMode):
            raise ContractValidationError(f"mode must be a MusicalMode, got {mode!r}.")
        normalized = tonic.strip().upper().replace("♯", "#").replace("♭", "B")
        lookup = (
            _ENHARMONIC_MINOR_TO_CAMELOT
            if mode is MusicalMode.MINOR
            else _ENHARMONIC_MAJOR_TO_CAMELOT
        )
        number = lookup.get(normalized)
        if number is None:
            raise ContractValidationError(
                f"Unrecognized musical tonic {tonic!r} for mode {mode.value!r}."
            )
        ring = CamelotRing.A if mode is MusicalMode.MINOR else CamelotRing.B
        return cls(number=number, ring=ring)

    def transpose(self, semitones: int) -> CamelotKey:
        """Shift this key by integer semitones: C_new = ((C_old - 1 + 7*ds) % 12) + 1."""
        _require_int(semitones, "semitones")
        new_number = ((self.number - 1 + 7 * semitones) % 12) + 1
        return CamelotKey(number=new_number, ring=self.ring)

    def semitones_to(self, target: CamelotKey) -> int:
        """Return minimal signed semitone shift in [-6, +6] to match target.number."""
        return ((7 * (target.number - self.number) + 6) % 12) - 6

    def is_harmonically_compatible(self, other: CamelotKey) -> bool:
        """Check Camelot compatibility: exact/relative match or +-1 neighbor on same ring."""
        if self.number == other.number:
            return True
        if self.ring is not other.ring:
            return False
        distance = (self.number - other.number) % 12
        return distance in (1, 11)

    def nearest_compatible_shifts(self, target: CamelotKey) -> tuple[tuple[int, CamelotKey], ...]:
        """Return minimal-magnitude semitone shift(s) landing in target's compatible zone."""
        candidates: list[tuple[int, CamelotKey]] = []
        for shift in range(-6, 7):
            shifted = self.transpose(shift)
            if shifted.is_harmonically_compatible(target):
                candidates.append((shift, shifted))
        min_abs = min(abs(shift) for shift, _ in candidates)
        best = [pair for pair in candidates if abs(pair[0]) == min_abs]
        best.sort(key=lambda pair: pair[0])
        return tuple(best)

    @staticmethod
    def classify_vocal_shift(semitones: int) -> VocalShiftTier:
        """Classify a transposition interval into vocal timbre safety tiers."""
        _require_int(semitones, "semitones")
        magnitude = abs(semitones)
        if magnitude <= 2:
            return VocalShiftTier.OPTIMAL
        if magnitude == 3:
            return VocalShiftTier.CAUTION
        return VocalShiftTier.SPLIT_TRANSPOSITION


@dataclass(frozen=True, slots=True)
class KeyCandidate:
    """Single key hypothesis pairing standard notation with its Camelot slot."""

    tonic: str
    mode: MusicalMode
    camelot: CamelotKey
    strength: float

    def __post_init__(self) -> None:
        _require_non_empty_str(self.tonic, "tonic")
        if not isinstance(self.mode, MusicalMode):
            raise ContractValidationError(f"mode must be a MusicalMode, got {self.mode!r}.")
        if not isinstance(self.camelot, CamelotKey):
            raise ContractValidationError(
                f"camelot must be a CamelotKey, got {type(self.camelot).__name__}."
            )
        _require_range(self.strength, "strength", low=0.0, high=1.0)
        expected = CamelotKey.from_tonic_mode(self.tonic, self.mode)
        if self.camelot != expected:
            raise ContractValidationError(
                f"Camelot key {self.camelot.code} does not match "
                f"{self.tonic} {self.mode.value} (expected {expected.code})."
            )

    @property
    def standard_name(self) -> str:
        return f"{self.tonic} {self.mode.value}"


@dataclass(frozen=True, slots=True)
class KeyAnalysis:
    """Complete musical key and micro-tuning analysis result for a track."""

    primary: KeyCandidate
    tuning_frequency_hz: float = DEFAULT_CONCERT_PITCH_HZ
    detuning_cents: float = 0.0
    confidence: float = 1.0
    first_to_second_relative_strength: float = 1.0
    profile: KeyProfile = KeyProfile.EDMA
    runner_up: KeyCandidate | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.primary, KeyCandidate):
            raise ContractValidationError(
                f"primary must be a KeyCandidate, got {type(self.primary).__name__}."
            )
        if not isinstance(self.profile, KeyProfile):
            raise ContractValidationError(f"profile must be a KeyProfile, got {self.profile!r}.")
        if self.runner_up is not None and not isinstance(self.runner_up, KeyCandidate):
            raise ContractValidationError(
                f"runner_up must be a KeyCandidate or None, got {type(self.runner_up).__name__}."
            )
        _require_range(self.tuning_frequency_hz, "tuning_frequency_hz", low=400.0, high=480.0)
        _require_range(self.detuning_cents, "detuning_cents", low=-200.0, high=200.0)
        expected_cents = tuning_offset_cents(self.tuning_frequency_hz)
        if abs(self.detuning_cents - expected_cents) > 0.1:
            raise ContractValidationError(
                f"detuning_cents ({self.detuning_cents:.2f}) is inconsistent with "
                f"tuning_frequency_hz ({self.tuning_frequency_hz:.2f} Hz, "
                f"expected {expected_cents:.2f} cents relative to A440)."
            )
        _require_range(self.confidence, "confidence", low=0.0, high=1.0)
        _require_range(
            self.first_to_second_relative_strength,
            "first_to_second_relative_strength",
            low=0.0,
        )
        if self.runner_up is not None and self.runner_up.camelot == self.primary.camelot:
            raise ContractValidationError("runner_up must differ from primary key.")

    @property
    def camelot(self) -> CamelotKey:
        return self.primary.camelot

    @property
    def open_key(self) -> str:
        return self.primary.camelot.open_key

    @property
    def standard_name(self) -> str:
        return self.primary.standard_name


# ---------------------------------------------------------------------------
# BeatGrid, Warp Anchors, and Phrase Segmentation Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BeatMarker:
    """Single detected or user-edited metrical beat event."""

    time_seconds: float
    sample_frame: int
    beat_in_bar: int
    bar_index: int
    is_downbeat: bool
    confidence: float = 1.0

    def __post_init__(self) -> None:
        _require_range(self.time_seconds, "time_seconds", low=0.0)
        _require_int(self.sample_frame, "sample_frame")
        if self.sample_frame < 0:
            raise ContractValidationError(f"sample_frame must be >= 0, got {self.sample_frame}.")
        _require_int(self.beat_in_bar, "beat_in_bar")
        if self.beat_in_bar < 1:
            raise ContractValidationError(f"beat_in_bar must be >= 1, got {self.beat_in_bar}.")
        _require_int(self.bar_index, "bar_index")
        if self.bar_index < 0:
            raise ContractValidationError(f"bar_index must be >= 0, got {self.bar_index}.")
        _require_bool(self.is_downbeat, "is_downbeat")
        if self.is_downbeat != (self.beat_in_bar == 1):
            raise ContractValidationError(
                "is_downbeat must be True if and only if beat_in_bar == 1."
            )
        _require_range(self.confidence, "confidence", low=0.0, high=1.0)


@dataclass(frozen=True, slots=True)
class WarpAnchor:
    """Sample-exact monotonic keyframe mapping source audio frame to master grid frame."""

    source_frame: int
    target_frame: int
    pinned: bool = True

    def __post_init__(self) -> None:
        _require_int(self.source_frame, "source_frame")
        _require_int(self.target_frame, "target_frame")
        _require_bool(self.pinned, "pinned")
        if self.source_frame < 0:
            raise ContractValidationError(f"source_frame must be >= 0, got {self.source_frame}.")
        if self.target_frame < 0:
            raise ContractValidationError(f"target_frame must be >= 0, got {self.target_frame}.")


def _validate_monotonic_warp_anchors(anchors: tuple[WarpAnchor, ...], field_name: str) -> None:
    raw_anchors: object = anchors
    if isinstance(raw_anchors, (str, bytes)) or not isinstance(raw_anchors, Sequence):
        raise ContractValidationError(f"{field_name} must be a sequence of WarpAnchor.")
    prev_source = -1
    prev_target = -1
    for idx, anchor in enumerate(anchors):
        if not isinstance(anchor, WarpAnchor):
            raise ContractValidationError(
                f"{field_name}[{idx}] must be a WarpAnchor, got {type(anchor).__name__}."
            )
        if anchor.source_frame <= prev_source:
            raise ContractValidationError(
                f"{field_name}[{idx}].source_frame ({anchor.source_frame}) "
                f"must be strictly greater than previous ({prev_source})."
            )
        if anchor.target_frame <= prev_target:
            raise ContractValidationError(
                f"{field_name}[{idx}].target_frame ({anchor.target_frame}) "
                f"must be strictly greater than previous ({prev_target})."
            )
        prev_source = anchor.source_frame
        prev_target = anchor.target_frame


@dataclass(frozen=True, slots=True)
class BeatGrid:
    """Variable-tempo beatgrid and downbeat map for an analyzed track."""

    sample_rate_hz: int
    total_frames: int
    nominal_bpm: float
    beats: tuple[BeatMarker, ...]
    beats_per_bar: int = 4
    first_downbeat_frame: int = 0
    slip_offset_frames: int = 0
    range_preset: BpmRangePreset = BpmRangePreset.BPM_70_140
    is_variable_tempo: bool = False

    def __post_init__(self) -> None:
        _require_sample_rate(self.sample_rate_hz)
        _require_int(self.total_frames, "total_frames")
        if self.total_frames <= 0:
            raise ContractValidationError(f"total_frames must be > 0, got {self.total_frames}.")
        _require_range(self.nominal_bpm, "nominal_bpm", low=MIN_BPM, high=MAX_BPM)
        _require_int(self.beats_per_bar, "beats_per_bar")
        if not (1 <= self.beats_per_bar <= 16):
            raise ContractValidationError(
                f"beats_per_bar must be between 1 and 16, got {self.beats_per_bar}."
            )
        _require_int(self.first_downbeat_frame, "first_downbeat_frame")
        if not (0 <= self.first_downbeat_frame < self.total_frames):
            raise ContractValidationError(
                f"first_downbeat_frame must be in [0, {self.total_frames}), "
                f"got {self.first_downbeat_frame}."
            )
        _require_int(self.slip_offset_frames, "slip_offset_frames")
        if not isinstance(self.range_preset, BpmRangePreset):
            raise ContractValidationError(
                f"range_preset must be a BpmRangePreset, got {self.range_preset!r}."
            )
        _require_bool(self.is_variable_tempo, "is_variable_tempo")

        raw_beats: object = self.beats
        if isinstance(raw_beats, (str, bytes)) or not isinstance(raw_beats, Sequence):
            raise ContractValidationError("beats must be a sequence of BeatMarker.")
        prev_time = -1.0
        prev_frame = -1
        prev_bar = -1
        first_seen_downbeat: int | None = None
        for idx, beat in enumerate(self.beats):
            if not isinstance(beat, BeatMarker):
                raise ContractValidationError(
                    f"beats[{idx}] must be a BeatMarker, got {type(beat).__name__}."
                )
            if beat.beat_in_bar > self.beats_per_bar:
                raise ContractValidationError(
                    f"beats[{idx}].beat_in_bar ({beat.beat_in_bar}) exceeds "
                    f"beats_per_bar ({self.beats_per_bar})."
                )
            if beat.sample_frame >= self.total_frames:
                raise ContractValidationError(
                    f"beats[{idx}].sample_frame ({beat.sample_frame}) must be < "
                    f"total_frames ({self.total_frames})."
                )
            if beat.time_seconds <= prev_time:
                raise ContractValidationError(
                    f"beats[{idx}].time_seconds must be strictly increasing."
                )
            if beat.sample_frame <= prev_frame:
                raise ContractValidationError(
                    f"beats[{idx}].sample_frame must be strictly increasing."
                )
            if beat.bar_index < prev_bar:
                raise ContractValidationError(f"beats[{idx}].bar_index must be non-decreasing.")
            if beat.is_downbeat and first_seen_downbeat is None:
                first_seen_downbeat = beat.sample_frame
            prev_time = beat.time_seconds
            prev_frame = beat.sample_frame
            prev_bar = beat.bar_index

        if first_seen_downbeat is not None and self.first_downbeat_frame != first_seen_downbeat:
            raise ContractValidationError(
                f"first_downbeat_frame ({self.first_downbeat_frame}) must match first downbeat "
                f"marker frame ({first_seen_downbeat})."
            )

    @property
    def downbeats(self) -> tuple[BeatMarker, ...]:
        return tuple(beat for beat in self.beats if beat.is_downbeat)

    @property
    def duration_seconds(self) -> float:
        return self.total_frames / self.sample_rate_hz


@dataclass(frozen=True, slots=True)
class PhraseSegment:
    """Functional musical phrase boundary snapped to track downbeats."""

    label: PhraseLabel
    start_seconds: float
    end_seconds: float
    start_frame: int
    end_frame: int
    start_bar: int
    end_bar: int
    confidence: float = 1.0
    snapped_to_downbeat: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.label, PhraseLabel):
            raise ContractValidationError(f"label must be a PhraseLabel, got {self.label!r}.")
        _require_range(self.start_seconds, "start_seconds", low=0.0)
        _require_finite_float(self.end_seconds, "end_seconds")
        if self.end_seconds <= self.start_seconds:
            raise ContractValidationError(
                f"end_seconds ({self.end_seconds}) must be > start_seconds ({self.start_seconds})."
            )
        _require_int(self.start_frame, "start_frame")
        _require_int(self.end_frame, "end_frame")
        if self.start_frame < 0:
            raise ContractValidationError(f"start_frame must be >= 0, got {self.start_frame}.")
        if self.end_frame <= self.start_frame:
            raise ContractValidationError(
                f"end_frame ({self.end_frame}) must be > start_frame ({self.start_frame})."
            )
        _require_int(self.start_bar, "start_bar")
        _require_int(self.end_bar, "end_bar")
        if self.start_bar < 0:
            raise ContractValidationError(f"start_bar must be >= 0, got {self.start_bar}.")
        if self.end_bar < self.start_bar:
            raise ContractValidationError(
                f"end_bar ({self.end_bar}) must be >= start_bar ({self.start_bar})."
            )
        _require_range(self.confidence, "confidence", low=0.0, high=1.0)
        _require_bool(self.snapped_to_downbeat, "snapped_to_downbeat")

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def bar_count(self) -> int:
        return self.end_bar - self.start_bar


# ---------------------------------------------------------------------------
# Content-Addressed SHA-256 Stem & Stretch Cache Keys
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StemSeparationParams:
    """Deterministic model and post-processing parameters governing a cached stem."""

    model_id: str
    model_sha256: str
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    overlap: int = 4
    two_stage_dry_vocal: bool = False
    phase_exact_subtraction: bool = True
    bleed_gate_enabled: bool = False
    extra_options: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_id, "model_id")
        validate_sha256(self.model_sha256, field_name="model_sha256")
        _require_sample_rate(self.sample_rate_hz)
        _require_int(self.overlap, "overlap")
        if self.overlap < 1:
            raise ContractValidationError(f"overlap must be >= 1, got {self.overlap}.")
        _require_bool(self.two_stage_dry_vocal, "two_stage_dry_vocal")
        _require_bool(self.phase_exact_subtraction, "phase_exact_subtraction")
        _require_bool(self.bleed_gate_enabled, "bleed_gate_enabled")
        raw_extra: object = self.extra_options
        if isinstance(raw_extra, (str, bytes)) or not isinstance(raw_extra, Sequence):
            raise ContractValidationError("extra_options must be a sequence of (key, value) pairs.")
        seen_keys: set[str] = set()
        prev_key: str | None = None
        for idx, item in enumerate(self.extra_options):
            raw_item: object = item
            if (
                isinstance(raw_item, (str, bytes))
                or not isinstance(raw_item, Sequence)
                or len(raw_item) != 2
            ):
                raise ContractValidationError(f"extra_options[{idx}] must be a (key, value) pair.")
            key, val = raw_item[0], raw_item[1]
            _require_non_empty_str(key, f"extra_options[{idx}].key")
            if not isinstance(val, str):
                raise ContractValidationError(f"extra_options[{idx}].value must be a string.")
            if key in seen_keys:
                raise ContractValidationError(f"Duplicate extra_options key: {key!r}.")
            if prev_key is not None and key < prev_key:
                raise ContractValidationError("extra_options must be sorted lexicographically.")
            seen_keys.add(key)
            prev_key = key

    def canonical_dict(self) -> dict[str, object]:
        """Return canonical JSON-serializable mapping of separation parameters."""
        return {
            "bleed_gate_enabled": self.bleed_gate_enabled,
            "extra_options": [[k, v] for k, v in self.extra_options],
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "overlap": self.overlap,
            "phase_exact_subtraction": self.phase_exact_subtraction,
            "sample_rate_hz": self.sample_rate_hz,
            "two_stage_dry_vocal": self.two_stage_dry_vocal,
        }

    def canonical_payload(self) -> str:
        """Serialize parameters into canonical JSON for stable SHA-256 hashing."""
        return json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )


@dataclass(frozen=True, slots=True)
class StemCacheKey:
    """Content-addressed SHA-256 cache key for a decoded 32-bit float stem."""

    source_audio_sha256: str
    stem_kind: StemKind
    params: StemSeparationParams
    cache_schema_version: int = 1

    def __post_init__(self) -> None:
        validate_sha256(self.source_audio_sha256, field_name="source_audio_sha256")
        if not isinstance(self.stem_kind, StemKind):
            raise ContractValidationError(f"stem_kind must be a StemKind, got {self.stem_kind!r}.")
        if not isinstance(self.params, StemSeparationParams):
            raise ContractValidationError(
                f"params must be a StemSeparationParams, got {type(self.params).__name__}."
            )
        _require_int(self.cache_schema_version, "cache_schema_version")
        if self.cache_schema_version < 1:
            raise ContractValidationError(
                f"cache_schema_version must be >= 1, got {self.cache_schema_version}."
            )

    def digest(self) -> str:
        """Compute deterministic SHA-256 cache digest from source hash and parameters."""
        canonical = json.dumps(
            {
                "cache_schema_version": self.cache_schema_version,
                "params": self.params.canonical_dict(),
                "source_audio_sha256": self.source_audio_sha256,
                "stem_kind": self.stem_kind.value,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def relative_cache_path(self, extension: str = ".f32") -> str:
        """Return deterministic sharded relative path safe for Linux and Windows."""
        if not isinstance(extension, str) or not _CACHE_EXT_RE.fullmatch(extension):
            raise ContractValidationError(
                "extension must match '.[alnum]+' with no path separators or traversal, "
                f"got {extension!r}."
            )
        key_hash = self.digest()
        return f"stems/{self.source_audio_sha256[:2]}/{key_hash}{extension}"


@dataclass(frozen=True, slots=True)
class PitchShiftSpec:
    """Semitone note-interval, micro-tuning, and formant-preservation specification."""

    semitone_interval: int = 0
    micro_tuning_cents: float = 0.0
    formant_preserve: bool = True
    formant_base_hz: float = 0.0
    tonality_limit_hz: float = DEFAULT_TONALITY_LIMIT_HZ

    def __post_init__(self) -> None:
        _require_int(self.semitone_interval, "semitone_interval")
        if not (MIN_SEMITONE_INTERVAL <= self.semitone_interval <= MAX_SEMITONE_INTERVAL):
            raise ContractValidationError(
                f"semitone_interval must be in [{MIN_SEMITONE_INTERVAL}, {MAX_SEMITONE_INTERVAL}], "
                f"got {self.semitone_interval}."
            )
        _require_range(self.micro_tuning_cents, "micro_tuning_cents", low=-100.0, high=100.0)
        _require_bool(self.formant_preserve, "formant_preserve")
        _require_range(self.formant_base_hz, "formant_base_hz", low=0.0, high=2_000.0)
        _require_range(self.tonality_limit_hz, "tonality_limit_hz", low=100.0, high=24_000.0)

    @property
    def net_semitones(self) -> float:
        return float(self.semitone_interval) + (self.micro_tuning_cents / 100.0)

    @property
    def frequency_ratio(self) -> float:
        return math.pow(2.0, self.net_semitones / 12.0)

    @property
    def vocal_safety_tier(self) -> VocalShiftTier:
        return CamelotKey.classify_vocal_shift(self.semitone_interval)


@dataclass(frozen=True, slots=True)
class StretchCacheKey:
    """Content-addressed SHA-256 key for pre-rendered offline time/pitch stretch buffers."""

    stem_cache_digest: str
    sample_rate_hz: int
    quality_mode: StretchQualityMode
    pitch_shift: PitchShiftSpec
    time_map: tuple[WarpAnchor, ...]
    cache_schema_version: int = 1

    def __post_init__(self) -> None:
        validate_sha256(self.stem_cache_digest, field_name="stem_cache_digest")
        _require_sample_rate(self.sample_rate_hz)
        if not isinstance(self.quality_mode, StretchQualityMode):
            raise ContractValidationError(
                f"quality_mode must be a StretchQualityMode, got {self.quality_mode!r}."
            )
        if not isinstance(self.pitch_shift, PitchShiftSpec):
            raise ContractValidationError(
                f"pitch_shift must be a PitchShiftSpec, got {type(self.pitch_shift).__name__}."
            )
        _require_int(self.cache_schema_version, "cache_schema_version")
        if self.cache_schema_version < 1:
            raise ContractValidationError(
                f"cache_schema_version must be >= 1, got {self.cache_schema_version}."
            )
        nyquist_hz = self.sample_rate_hz / 2.0
        if self.pitch_shift.tonality_limit_hz > nyquist_hz:
            raise ContractValidationError(
                f"tonality_limit_hz ({self.pitch_shift.tonality_limit_hz}) exceeds "
                f"Nyquist ({nyquist_hz})."
            )
        _validate_monotonic_warp_anchors(self.time_map, "time_map")

    def digest(self) -> str:
        """Compute deterministic SHA-256 digest for the stretched audio artifact."""
        canonical = json.dumps(
            {
                "cache_schema_version": self.cache_schema_version,
                "pitch_shift": {
                    "formant_base_hz": _canonical_float(self.pitch_shift.formant_base_hz),
                    "formant_preserve": self.pitch_shift.formant_preserve,
                    "micro_tuning_cents": _canonical_float(self.pitch_shift.micro_tuning_cents),
                    "semitone_interval": self.pitch_shift.semitone_interval,
                    "tonality_limit_hz": _canonical_float(self.pitch_shift.tonality_limit_hz),
                },
                "quality_mode": self.quality_mode.value,
                "sample_rate_hz": self.sample_rate_hz,
                "stem_cache_digest": self.stem_cache_digest,
                "time_map": [
                    [anchor.source_frame, anchor.target_frame] for anchor in self.time_map
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Multi-Resolution RGB Waveform Mipmap Pyramid Headers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MipmapLevelHeader:
    """Descriptor for a single power-of-two level in a waveform mipmap pyramid."""

    level_index: int
    frames_per_bucket: int
    bucket_count: int
    byte_offset: int
    byte_length: int

    def __post_init__(self) -> None:
        _require_int(self.level_index, "level_index")
        _require_int(self.frames_per_bucket, "frames_per_bucket")
        _require_int(self.bucket_count, "bucket_count")
        _require_int(self.byte_offset, "byte_offset")
        _require_int(self.byte_length, "byte_length")
        if self.level_index < 0:
            raise ContractValidationError(f"level_index must be >= 0, got {self.level_index}.")
        if not _is_power_of_two(self.frames_per_bucket):
            raise ContractValidationError(
                f"frames_per_bucket must be a positive power of two, got {self.frames_per_bucket}."
            )
        if self.bucket_count < 1:
            raise ContractValidationError(f"bucket_count must be >= 1, got {self.bucket_count}.")
        if self.byte_offset < 0:
            raise ContractValidationError(f"byte_offset must be >= 0, got {self.byte_offset}.")
        if self.byte_length <= 0:
            raise ContractValidationError(f"byte_length must be > 0, got {self.byte_length}.")


@dataclass(frozen=True, slots=True)
class MipmapPyramidHeader:
    """Header describing a memory-mapped 10-level RGB waveform mipmap pyramid.

    Each bucket stores 6 summary scalars: (min, max, rms, r, g, b) derived from
    4th-order Bessel 3-band crossovers (600 Hz and 4 kHz).
    """

    source_digest: str
    stem_kind: StemKind
    sample_rate_hz: int
    total_frames: int
    levels: tuple[MipmapLevelHeader, ...]
    dtype: MipmapDType = MipmapDType.FLOAT32
    summary_channels: int = MIPMAP_SUMMARY_CHANNELS
    base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES
    low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ
    high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ
    magic: str = MIPMAP_HEADER_MAGIC
    format_version: int = MIPMAP_FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.magic != MIPMAP_HEADER_MAGIC:
            raise ContractValidationError(
                f"magic must be {MIPMAP_HEADER_MAGIC!r}, got {self.magic!r}."
            )
        _require_int(self.format_version, "format_version")
        if self.format_version < 1:
            raise ContractValidationError(
                f"format_version must be >= 1, got {self.format_version}."
            )
        validate_sha256(self.source_digest, field_name="source_digest")
        if not isinstance(self.stem_kind, StemKind):
            raise ContractValidationError(f"stem_kind must be a StemKind, got {self.stem_kind!r}.")
        if not isinstance(self.dtype, MipmapDType):
            raise ContractValidationError(f"dtype must be a MipmapDType, got {self.dtype!r}.")
        _require_sample_rate(self.sample_rate_hz)
        _require_int(self.total_frames, "total_frames")
        if self.total_frames <= 0:
            raise ContractValidationError(f"total_frames must be > 0, got {self.total_frames}.")
        _require_int(self.summary_channels, "summary_channels")
        if self.summary_channels != MIPMAP_SUMMARY_CHANNELS:
            raise ContractValidationError(
                f"summary_channels must be {MIPMAP_SUMMARY_CHANNELS} (min,max,rms,r,g,b), "
                f"got {self.summary_channels}."
            )
        _require_int(self.base_bucket_frames, "base_bucket_frames")
        if not _is_power_of_two(self.base_bucket_frames):
            raise ContractValidationError(
                "base_bucket_frames must be a positive power of two, "
                f"got {self.base_bucket_frames}."
            )
        _require_finite_float(self.low_crossover_hz, "low_crossover_hz")
        _require_finite_float(self.high_crossover_hz, "high_crossover_hz")
        nyquist_hz = self.sample_rate_hz / 2.0
        if not (0.0 < self.low_crossover_hz < self.high_crossover_hz < nyquist_hz):
            raise ContractValidationError(
                f"Crossover frequencies must satisfy 0 < low ({self.low_crossover_hz}) "
                f"< high ({self.high_crossover_hz}) < Nyquist ({nyquist_hz})."
            )
        raw_levels: object = self.levels
        if (
            isinstance(raw_levels, (str, bytes))
            or not isinstance(raw_levels, Sequence)
            or not self.levels
        ):
            raise ContractValidationError("levels must contain at least one MipmapLevelHeader.")

        bytes_per_bucket = self.summary_channels * self.dtype.byte_width
        expected_offset = 0
        for idx, level in enumerate(self.levels):
            if not isinstance(level, MipmapLevelHeader):
                raise ContractValidationError(
                    f"levels[{idx}] must be a MipmapLevelHeader, got {type(level).__name__}."
                )
            if level.level_index != idx:
                raise ContractValidationError(
                    f"levels[{idx}].level_index must be {idx}, got {level.level_index}."
                )
            expected_frames = self.base_bucket_frames * (1 << idx)
            if level.frames_per_bucket != expected_frames:
                raise ContractValidationError(
                    f"levels[{idx}].frames_per_bucket must be {expected_frames}, "
                    f"got {level.frames_per_bucket}."
                )
            expected_buckets = (self.total_frames + expected_frames - 1) // expected_frames
            if level.bucket_count != expected_buckets:
                raise ContractValidationError(
                    f"levels[{idx}].bucket_count must be {expected_buckets}, "
                    f"got {level.bucket_count}."
                )
            expected_length = level.bucket_count * bytes_per_bucket
            if level.byte_length != expected_length:
                raise ContractValidationError(
                    f"levels[{idx}].byte_length must be {expected_length}, got {level.byte_length}."
                )
            if level.byte_offset != expected_offset:
                raise ContractValidationError(
                    f"levels[{idx}].byte_offset must be {expected_offset} (contiguous layout), "
                    f"got {level.byte_offset}."
                )
            expected_offset += level.byte_length

    @property
    def total_buckets(self) -> int:
        return sum(level.bucket_count for level in self.levels)

    @property
    def total_payload_bytes(self) -> int:
        return sum(level.byte_length for level in self.levels)

    @classmethod
    def for_audio(
        cls,
        *,
        source_digest: str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        total_frames: int,
        num_levels: int = MIPMAP_DEFAULT_LEVELS,
        base_bucket_frames: int = MIPMAP_DEFAULT_BASE_BUCKET_FRAMES,
        dtype: MipmapDType = MipmapDType.FLOAT32,
        low_crossover_hz: float = MIPMAP_BAND_LOW_CROSSOVER_HZ,
        high_crossover_hz: float = MIPMAP_BAND_HIGH_CROSSOVER_HZ,
    ) -> MipmapPyramidHeader:
        """Build a contiguous power-of-two mipmap header layout for an audio buffer."""
        _require_int(num_levels, "num_levels")
        if num_levels < 1:
            raise ContractValidationError(f"num_levels must be >= 1, got {num_levels}.")
        _require_int(total_frames, "total_frames")
        if total_frames <= 0:
            raise ContractValidationError(f"total_frames must be > 0, got {total_frames}.")
        _require_int(base_bucket_frames, "base_bucket_frames")
        if not _is_power_of_two(base_bucket_frames):
            raise ContractValidationError(
                f"base_bucket_frames must be a positive power of two, got {base_bucket_frames}."
            )
        if not isinstance(dtype, MipmapDType):
            raise ContractValidationError(f"dtype must be a MipmapDType, got {dtype!r}.")

        bytes_per_bucket = MIPMAP_SUMMARY_CHANNELS * dtype.byte_width
        levels: list[MipmapLevelHeader] = []
        offset = 0
        for idx in range(num_levels):
            frames_per_bucket = base_bucket_frames * (1 << idx)
            bucket_count = (total_frames + frames_per_bucket - 1) // frames_per_bucket
            byte_length = bucket_count * bytes_per_bucket
            levels.append(
                MipmapLevelHeader(
                    level_index=idx,
                    frames_per_bucket=frames_per_bucket,
                    bucket_count=bucket_count,
                    byte_offset=offset,
                    byte_length=byte_length,
                )
            )
            offset += byte_length

        return cls(
            source_digest=source_digest,
            stem_kind=stem_kind,
            sample_rate_hz=sample_rate_hz,
            total_frames=total_frames,
            levels=tuple(levels),
            dtype=dtype,
            base_bucket_frames=base_bucket_frames,
            low_crossover_hz=low_crossover_hz,
            high_crossover_hz=high_crossover_hz,
        )

    def select_level(self, frames_per_pixel: float) -> MipmapLevelHeader:
        """Select the coarsest level whose bucket size does not exceed frames_per_pixel."""
        _require_finite_float(frames_per_pixel, "frames_per_pixel")
        if frames_per_pixel <= 0.0:
            raise ContractValidationError(f"frames_per_pixel must be > 0, got {frames_per_pixel}.")
        selected = self.levels[0]
        for level in self.levels[1:]:
            if level.frames_per_bucket <= frames_per_pixel:
                selected = level
            else:
                break
        return selected


# ---------------------------------------------------------------------------
# Non-Destructive .mashup Project Manifest Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TempoAutomationPoint:
    """Master timeline tempo automation breakpoint indexed in master beats."""

    position_beats: float
    bpm: float

    def __post_init__(self) -> None:
        _require_range(self.position_beats, "position_beats", low=0.0)
        _require_range(self.bpm, "bpm", low=MIN_BPM, high=MAX_BPM)


@dataclass(frozen=True, slots=True)
class IsolatorSettings:
    """Per-stem 3-band full-kill DJ isolator, vocal HPF, and pocket-carve EQ settings."""

    low_gain_db: float = 0.0
    mid_gain_db: float = 0.0
    high_gain_db: float = 0.0
    low_kill: bool = False
    mid_kill: bool = False
    high_kill: bool = False
    low_crossover_hz: float = DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ
    high_crossover_hz: float = DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ
    high_pass_enabled: bool = False
    high_pass_hz: float = DEFAULT_VOCAL_HPF_HZ
    vocal_pocket_carve_db: float = 0.0

    def __post_init__(self) -> None:
        _require_range(self.low_gain_db, "low_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_range(self.mid_gain_db, "mid_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_range(self.high_gain_db, "high_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_bool(self.low_kill, "low_kill")
        _require_bool(self.mid_kill, "mid_kill")
        _require_bool(self.high_kill, "high_kill")
        _require_finite_float(self.low_crossover_hz, "low_crossover_hz")
        _require_finite_float(self.high_crossover_hz, "high_crossover_hz")
        if not (20.0 <= self.low_crossover_hz < self.high_crossover_hz <= 20_000.0):
            raise ContractValidationError(
                f"Isolator crossovers must satisfy 20 <= low ({self.low_crossover_hz}) "
                f"< high ({self.high_crossover_hz}) <= 20000."
            )
        _require_bool(self.high_pass_enabled, "high_pass_enabled")
        _require_range(self.high_pass_hz, "high_pass_hz", low=20.0, high=1_000.0)
        _require_range(self.vocal_pocket_carve_db, "vocal_pocket_carve_db", low=-12.0, high=0.0)


@dataclass(frozen=True, slots=True)
class GainEnvelopePoint:
    """Per-clip gain automation point in master beats."""

    position_beats: float
    gain_db: float

    def __post_init__(self) -> None:
        _require_range(self.position_beats, "position_beats", low=0.0)
        _require_range(self.gain_db, "gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)


@dataclass(frozen=True, slots=True)
class IsolatorEnvelopePoint:
    """Per-clip 3-band isolator automation point in master beats."""

    position_beats: float
    low_gain_db: float
    mid_gain_db: float
    high_gain_db: float

    def __post_init__(self) -> None:
        _require_range(self.position_beats, "position_beats", low=0.0)
        _require_range(self.low_gain_db, "low_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_range(self.mid_gain_db, "mid_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_range(self.high_gain_db, "high_gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)


@dataclass(frozen=True, slots=True)
class CueMarker:
    """Timeline cue or phrase hot-cue marker (exportable to Rekordbox XML)."""

    cue_id: str
    label: str
    position_beats: float
    kind: CueKind = CueKind.HOT_CUE
    color_hex: str = "#FFFFFF"
    loop_length_beats: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.cue_id, "cue_id")
        _require_non_empty_str(self.label, "label")
        _require_range(self.position_beats, "position_beats", low=0.0)
        if not isinstance(self.kind, CueKind):
            raise ContractValidationError(f"kind must be a CueKind, got {self.kind!r}.")
        if not isinstance(self.color_hex, str) or not _COLOR_HEX_RE.fullmatch(self.color_hex):
            raise ContractValidationError(
                f"color_hex must be a #RRGGBB hex string, got {self.color_hex!r}."
            )
        if self.loop_length_beats is not None:
            _require_finite_float(self.loop_length_beats, "loop_length_beats")
            if self.loop_length_beats <= 0.0:
                raise ContractValidationError(
                    f"loop_length_beats must be > 0, got {self.loop_length_beats}."
                )


@dataclass(frozen=True, slots=True)
class SourceTrackRef:
    """Non-destructive reference to an imported source audio file and its MIR metadata."""

    track_id: str
    audio_sha256: str
    original_filename: str
    duration_frames: int
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    channels: int = 2
    integrated_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS
    loudness_range_lu: float = 0.0
    beat_grid: BeatGrid | None = None
    phrases: tuple[PhraseSegment, ...] = ()
    key_analysis: KeyAnalysis | None = None
    source_path: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.track_id, "track_id")
        validate_sha256(self.audio_sha256, field_name="audio_sha256")
        _require_non_empty_str(self.original_filename, "original_filename")
        if self.source_path is not None:
            _require_non_empty_str(self.source_path, "source_path")
        _require_int(self.duration_frames, "duration_frames")
        if self.duration_frames <= 0:
            raise ContractValidationError(
                f"duration_frames must be > 0, got {self.duration_frames}."
            )
        _require_sample_rate(self.sample_rate_hz)
        _require_int(self.channels, "channels")
        if self.channels not in (1, 2):
            raise ContractValidationError(f"channels must be 1 or 2, got {self.channels}.")
        if not (
            not isinstance(self.integrated_lufs, bool)
            and isinstance(self.integrated_lufs, (int, float))
            and self.integrated_lufs == -math.inf
        ):
            _require_range(
                self.integrated_lufs,
                "integrated_lufs",
                low=LUFS_GATE_FLOOR,
                high=48.0,
            )
        _require_range(self.loudness_range_lu, "loudness_range_lu", low=0.0)

        if self.beat_grid is not None:
            if not isinstance(self.beat_grid, BeatGrid):
                raise ContractValidationError(
                    f"beat_grid must be a BeatGrid or None, got {type(self.beat_grid).__name__}."
                )
            if self.beat_grid.sample_rate_hz != self.sample_rate_hz:
                raise ContractValidationError(
                    "beat_grid.sample_rate_hz must match track.sample_rate_hz."
                )
            if self.beat_grid.total_frames != self.duration_frames:
                raise ContractValidationError(
                    "beat_grid.total_frames must match track.duration_frames."
                )
        if self.key_analysis is not None and not isinstance(self.key_analysis, KeyAnalysis):
            raise ContractValidationError(
                "key_analysis must be a KeyAnalysis or None, "
                f"got {type(self.key_analysis).__name__}."
            )

        raw_phrases: object = self.phrases
        if isinstance(raw_phrases, (str, bytes)) or not isinstance(raw_phrases, Sequence):
            raise ContractValidationError("phrases must be a sequence of PhraseSegment.")
        prev_end = 0
        prev_end_seconds = 0.0
        for idx, phrase in enumerate(self.phrases):
            if not isinstance(phrase, PhraseSegment):
                raise ContractValidationError(
                    f"phrases[{idx}] must be a PhraseSegment, got {type(phrase).__name__}."
                )
            if phrase.start_frame < prev_end:
                raise ContractValidationError(
                    f"phrases[{idx}] overlaps or precedes previous phrase "
                    f"({phrase.start_frame} < {prev_end})."
                )
            if phrase.start_seconds < prev_end_seconds:
                raise ContractValidationError(
                    f"phrases[{idx}].start_seconds ({phrase.start_seconds}) precedes "
                    f"previous phrase end ({prev_end_seconds})."
                )
            if phrase.end_frame > self.duration_frames:
                raise ContractValidationError(
                    f"phrases[{idx}].end_frame ({phrase.end_frame}) exceeds "
                    f"duration_frames ({self.duration_frames})."
                )
            prev_end = phrase.end_frame
            prev_end_seconds = phrase.end_seconds


def _validate_increasing_beats(
    points: Sequence[TempoAutomationPoint | GainEnvelopePoint | IsolatorEnvelopePoint],
    field_name: str,
    expected_type: type[TempoAutomationPoint | GainEnvelopePoint | IsolatorEnvelopePoint],
) -> None:
    raw_points: object = points
    if isinstance(raw_points, (str, bytes)) or not isinstance(raw_points, Sequence):
        raise ContractValidationError(
            f"{field_name} must be a sequence of {expected_type.__name__}."
        )
    prev = -1.0
    for idx, point in enumerate(points):
        if not isinstance(point, expected_type):
            raise ContractValidationError(
                f"{field_name}[{idx}] must be a {expected_type.__name__}, "
                f"got {type(point).__name__}."
            )
        if point.position_beats <= prev:
            raise ContractValidationError(
                f"{field_name}[{idx}].position_beats ({point.position_beats}) "
                f"must be strictly greater than previous ({prev})."
            )
        prev = point.position_beats


@dataclass(frozen=True, slots=True)
class StemClip:
    """Single timeline placement of a source track's full mix or separated stem."""

    clip_id: str
    track_id: str
    stem_kind: StemKind
    source_out_frame: int
    source_in_frame: int = 0
    timeline_offset_frames: int = 0
    stem_cache_key: StemCacheKey | None = None
    time_map: tuple[WarpAnchor, ...] = ()
    pitch_shift: PitchShiftSpec = field(default_factory=PitchShiftSpec)
    gain_db: float = 0.0
    muted: bool = False
    solo: bool = False
    isolator: IsolatorSettings = field(default_factory=IsolatorSettings)
    gain_envelope: tuple[GainEnvelopePoint, ...] = ()
    isolator_envelope: tuple[IsolatorEnvelopePoint, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.clip_id, "clip_id")
        _require_non_empty_str(self.track_id, "track_id")
        if not isinstance(self.stem_kind, StemKind):
            raise ContractValidationError(f"stem_kind must be a StemKind, got {self.stem_kind!r}.")
        _require_int(self.source_in_frame, "source_in_frame")
        _require_int(self.source_out_frame, "source_out_frame")
        _require_int(self.timeline_offset_frames, "timeline_offset_frames")
        if self.source_in_frame < 0:
            raise ContractValidationError(
                f"source_in_frame must be >= 0, got {self.source_in_frame}."
            )
        if self.source_out_frame <= self.source_in_frame:
            raise ContractValidationError(
                f"source_out_frame ({self.source_out_frame}) must be > "
                f"source_in_frame ({self.source_in_frame})."
            )
        if self.timeline_offset_frames < 0:
            raise ContractValidationError(
                f"timeline_offset_frames must be >= 0, got {self.timeline_offset_frames}."
            )
        if not isinstance(self.pitch_shift, PitchShiftSpec):
            raise ContractValidationError(
                f"pitch_shift must be a PitchShiftSpec, got {type(self.pitch_shift).__name__}."
            )
        _require_range(self.gain_db, "gain_db", low=MIN_GAIN_DB, high=MAX_GAIN_DB)
        _require_bool(self.muted, "muted")
        _require_bool(self.solo, "solo")
        if not isinstance(self.isolator, IsolatorSettings):
            raise ContractValidationError(
                f"isolator must be an IsolatorSettings, got {type(self.isolator).__name__}."
            )
        if self.stem_cache_key is not None:
            if not isinstance(self.stem_cache_key, StemCacheKey):
                raise ContractValidationError(
                    "stem_cache_key must be a StemCacheKey or None, "
                    f"got {type(self.stem_cache_key).__name__}."
                )
            if self.stem_cache_key.stem_kind is not self.stem_kind:
                raise ContractValidationError(
                    f"stem_cache_key.stem_kind ({self.stem_cache_key.stem_kind.value}) "
                    f"must match clip.stem_kind ({self.stem_kind.value})."
                )
        _validate_monotonic_warp_anchors(self.time_map, "time_map")
        clip_span_frames = self.source_out_frame - self.source_in_frame
        for idx, anchor in enumerate(self.time_map):
            if anchor.source_frame > clip_span_frames:
                raise ContractValidationError(
                    f"time_map[{idx}].source_frame ({anchor.source_frame}) exceeds clip "
                    f"source span ({clip_span_frames})."
                )
        _validate_increasing_beats(self.gain_envelope, "gain_envelope", GainEnvelopePoint)
        _validate_increasing_beats(
            self.isolator_envelope, "isolator_envelope", IsolatorEnvelopePoint
        )


@dataclass(frozen=True, slots=True)
class MashupProjectManifest:
    """Root non-destructive .mashup project manifest serialized as JSON."""

    project_id: str
    title: str
    schema_version: str = SCHEMA_VERSION
    license_track: LicenseTrack = LicenseTrack.TRACK_B_PERMISSIVE
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    master_bpm: float = 128.0
    master_key: CamelotKey | None = None
    concert_pitch_hz: float = DEFAULT_CONCERT_PITCH_HZ
    mixing_reference_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS
    mono_club_check: bool = False
    tempo_automation: tuple[TempoAutomationPoint, ...] = ()
    tracks: tuple[SourceTrackRef, ...] = ()
    clips: tuple[StemClip, ...] = ()
    cue_markers: tuple[CueMarker, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.project_id, "project_id")
        _require_non_empty_str(self.title, "title")
        _validate_schema_version(self.schema_version)
        if not isinstance(self.license_track, LicenseTrack):
            raise ContractValidationError(
                f"license_track must be a LicenseTrack, got {self.license_track!r}."
            )
        _require_sample_rate(self.sample_rate_hz)
        _require_range(self.master_bpm, "master_bpm", low=MIN_BPM, high=MAX_BPM)
        if self.master_key is not None and not isinstance(self.master_key, CamelotKey):
            raise ContractValidationError(
                f"master_key must be a CamelotKey or None, got {self.master_key!r}."
            )
        _require_range(self.concert_pitch_hz, "concert_pitch_hz", low=400.0, high=480.0)
        _require_range(self.mixing_reference_lufs, "mixing_reference_lufs", low=-30.0, high=-6.0)
        _require_bool(self.mono_club_check, "mono_club_check")
        _validate_increasing_beats(self.tempo_automation, "tempo_automation", TempoAutomationPoint)

        raw_tracks: object = self.tracks
        if isinstance(raw_tracks, (str, bytes)) or not isinstance(raw_tracks, Sequence):
            raise ContractValidationError("tracks must be a sequence of SourceTrackRef.")
        tracks_by_id: dict[str, SourceTrackRef] = {}
        for idx, track in enumerate(self.tracks):
            if not isinstance(track, SourceTrackRef):
                raise ContractValidationError(
                    f"tracks[{idx}] must be a SourceTrackRef, got {type(track).__name__}."
                )
            if track.track_id in tracks_by_id:
                raise ContractValidationError(f"Duplicate track_id: {track.track_id!r}.")
            tracks_by_id[track.track_id] = track

        raw_clips: object = self.clips
        if isinstance(raw_clips, (str, bytes)) or not isinstance(raw_clips, Sequence):
            raise ContractValidationError("clips must be a sequence of StemClip.")
        seen_clip_ids: set[str] = set()
        for idx, clip in enumerate(self.clips):
            if not isinstance(clip, StemClip):
                raise ContractValidationError(
                    f"clips[{idx}] must be a StemClip, got {type(clip).__name__}."
                )
            if clip.clip_id in seen_clip_ids:
                raise ContractValidationError(f"Duplicate clip_id: {clip.clip_id!r}.")
            seen_clip_ids.add(clip.clip_id)
            parent_track = tracks_by_id.get(clip.track_id)
            if parent_track is None:
                raise ContractValidationError(
                    f"Clip {clip.clip_id!r} references unknown track_id {clip.track_id!r}."
                )
            if clip.source_out_frame > parent_track.duration_frames:
                raise ContractValidationError(
                    f"Clip {clip.clip_id!r} source_out_frame ({clip.source_out_frame}) "
                    f"exceeds track duration_frames ({parent_track.duration_frames})."
                )
            if (
                clip.stem_cache_key is not None
                and clip.stem_cache_key.source_audio_sha256 != parent_track.audio_sha256
            ):
                raise ContractValidationError(
                    f"Clip {clip.clip_id!r} stem_cache_key source_audio_sha256 does not match "
                    f"track {parent_track.track_id!r}."
                )
            effective_nyquist_hz = min(self.sample_rate_hz, parent_track.sample_rate_hz) / 2.0
            if clip.pitch_shift.tonality_limit_hz > effective_nyquist_hz:
                raise ContractValidationError(
                    f"Clip {clip.clip_id!r} pitch_shift.tonality_limit_hz "
                    f"({clip.pitch_shift.tonality_limit_hz}) exceeds Nyquist "
                    f"({effective_nyquist_hz})."
                )

        raw_cues: object = self.cue_markers
        if isinstance(raw_cues, (str, bytes)) or not isinstance(raw_cues, Sequence):
            raise ContractValidationError("cue_markers must be a sequence of CueMarker.")
        seen_cue_ids: set[str] = set()
        for idx, cue in enumerate(self.cue_markers):
            if not isinstance(cue, CueMarker):
                raise ContractValidationError(
                    f"cue_markers[{idx}] must be a CueMarker, got {type(cue).__name__}."
                )
            if cue.cue_id in seen_cue_ids:
                raise ContractValidationError(f"Duplicate cue_id: {cue.cue_id!r}.")
            seen_cue_ids.add(cue.cue_id)

    def to_dict(self) -> dict[str, object]:
        """Convert the manifest into a JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "title": self.title,
            "license_track": self.license_track.value,
            "sample_rate_hz": self.sample_rate_hz,
            "master_bpm": self.master_bpm,
            "master_key": self.master_key.code if self.master_key is not None else None,
            "concert_pitch_hz": self.concert_pitch_hz,
            "mixing_reference_lufs": self.mixing_reference_lufs,
            "mono_club_check": self.mono_club_check,
            "tempo_automation": [
                {"position_beats": p.position_beats, "bpm": p.bpm} for p in self.tempo_automation
            ],
            "tracks": [_track_to_dict(track) for track in self.tracks],
            "clips": [_clip_to_dict(clip) for clip in self.clips],
            "cue_markers": [_cue_to_dict(cue) for cue in self.cue_markers],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the manifest to strict RFC 8259 JSON (disallowing NaN/Infinity)."""
        try:
            return json.dumps(self.to_dict(), indent=indent, allow_nan=False)
        except (TypeError, ValueError) as err:
            raise ManifestSerializationError("Failed to serialize .mashup manifest.") from err

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MashupProjectManifest:
        """Deserialize and validate a manifest dictionary."""
        try:
            schema_version = _as_str(data["schema_version"], "schema_version")
            _validate_schema_version(schema_version)
            raw_master_key = data.get("master_key")
            master_key = (
                CamelotKey.parse(_as_str(raw_master_key, "master_key"))
                if raw_master_key is not None
                else None
            )
            tempo_points = tuple(
                TempoAutomationPoint(
                    position_beats=_as_float(item["position_beats"], "position_beats"),
                    bpm=_as_float(item["bpm"], "bpm"),
                )
                for item in _as_mapping_list(data.get("tempo_automation", ()), "tempo_automation")
            )
            tracks = tuple(
                _track_from_dict(item)
                for item in _as_mapping_list(data.get("tracks", ()), "tracks")
            )
            clips = tuple(
                _clip_from_dict(item) for item in _as_mapping_list(data.get("clips", ()), "clips")
            )
            cues = tuple(
                _cue_from_dict(item)
                for item in _as_mapping_list(data.get("cue_markers", ()), "cue_markers")
            )
            return cls(
                schema_version=schema_version,
                project_id=_as_str(data["project_id"], "project_id"),
                title=_as_str(data["title"], "title"),
                license_track=LicenseTrack(
                    _as_str(
                        data.get("license_track", LicenseTrack.TRACK_B_PERMISSIVE.value),
                        "license_track",
                    )
                ),
                sample_rate_hz=_as_int(data["sample_rate_hz"], "sample_rate_hz"),
                master_bpm=_as_float(data["master_bpm"], "master_bpm"),
                master_key=master_key,
                concert_pitch_hz=_as_float(
                    data.get("concert_pitch_hz", DEFAULT_CONCERT_PITCH_HZ), "concert_pitch_hz"
                ),
                mixing_reference_lufs=_as_float(
                    data.get("mixing_reference_lufs", DEFAULT_MIXING_REFERENCE_LUFS),
                    "mixing_reference_lufs",
                ),
                mono_club_check=_as_bool(data.get("mono_club_check", False), "mono_club_check"),
                tempo_automation=tempo_points,
                tracks=tracks,
                clips=clips,
                cue_markers=cues,
            )
        except (KeyError, TypeError, ValueError, ContractValidationError) as err:
            raise ManifestSerializationError(f"Invalid .mashup manifest structure: {err}") from err

    @classmethod
    def from_json(cls, payload: str) -> MashupProjectManifest:
        """Parse and validate a strict RFC 8259 JSON string into a MashupProjectManifest."""

        def _reject_non_rfc_constant(token: str) -> object:
            raise ManifestSerializationError(
                f"Non-RFC-8259 JSON constant {token!r} is not allowed in .mashup manifests."
            )

        try:
            parsed = json.loads(payload, parse_constant=_reject_non_rfc_constant)
        except ManifestSerializationError:
            raise
        except (TypeError, json.JSONDecodeError) as err:
            raise ManifestSerializationError(f"Malformed .mashup JSON: {err}") from err
        if not isinstance(parsed, Mapping):
            raise ManifestSerializationError("Root .mashup JSON value must be an object.")
        return cls.from_dict(parsed)


# ---------------------------------------------------------------------------
# Private Manifest Serialization Helpers
# ---------------------------------------------------------------------------


def _as_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be str, got {type(value).__name__}.")
    return value


def _as_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be bool, got {type(value).__name__}.")
    return value


def _as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be int, got {type(value).__name__}.")
    return value


def _as_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be float, got {type(value).__name__}.")
    return float(value)


def _as_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be an object, got {type(value).__name__}.")
    return value


def _as_mapping_list(value: object, field_name: str) -> list[Mapping[str, object]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{field_name} must be a list, got {type(value).__name__}.")
    return [_as_mapping(item, f"{field_name}[{idx}]") for idx, item in enumerate(value)]


def _key_candidate_to_dict(candidate: KeyCandidate) -> dict[str, object]:
    return {
        "tonic": candidate.tonic,
        "mode": candidate.mode.value,
        "camelot": candidate.camelot.code,
        "strength": candidate.strength,
    }


def _key_candidate_from_dict(data: Mapping[str, object]) -> KeyCandidate:
    return KeyCandidate(
        tonic=_as_str(data["tonic"], "tonic"),
        mode=MusicalMode(_as_str(data["mode"], "mode")),
        camelot=CamelotKey.parse(_as_str(data["camelot"], "camelot")),
        strength=_as_float(data["strength"], "strength"),
    )


def _key_analysis_to_dict(analysis: KeyAnalysis) -> dict[str, object]:
    return {
        "primary": _key_candidate_to_dict(analysis.primary),
        "tuning_frequency_hz": analysis.tuning_frequency_hz,
        "detuning_cents": analysis.detuning_cents,
        "confidence": analysis.confidence,
        "first_to_second_relative_strength": analysis.first_to_second_relative_strength,
        "profile": analysis.profile.value,
        "runner_up": (
            _key_candidate_to_dict(analysis.runner_up) if analysis.runner_up is not None else None
        ),
    }


def _key_analysis_from_dict(data: Mapping[str, object]) -> KeyAnalysis:
    raw_runner = data.get("runner_up")
    return KeyAnalysis(
        primary=_key_candidate_from_dict(_as_mapping(data["primary"], "primary")),
        tuning_frequency_hz=_as_float(data["tuning_frequency_hz"], "tuning_frequency_hz"),
        detuning_cents=_as_float(data["detuning_cents"], "detuning_cents"),
        confidence=_as_float(data["confidence"], "confidence"),
        first_to_second_relative_strength=_as_float(
            data["first_to_second_relative_strength"], "first_to_second_relative_strength"
        ),
        profile=KeyProfile(_as_str(data["profile"], "profile")),
        runner_up=(
            _key_candidate_from_dict(_as_mapping(raw_runner, "runner_up"))
            if raw_runner is not None
            else None
        ),
    )


def _beat_grid_to_dict(grid: BeatGrid) -> dict[str, object]:
    return {
        "sample_rate_hz": grid.sample_rate_hz,
        "total_frames": grid.total_frames,
        "nominal_bpm": grid.nominal_bpm,
        "beats_per_bar": grid.beats_per_bar,
        "first_downbeat_frame": grid.first_downbeat_frame,
        "slip_offset_frames": grid.slip_offset_frames,
        "range_preset": grid.range_preset.value,
        "is_variable_tempo": grid.is_variable_tempo,
        "beats": [
            {
                "time_seconds": b.time_seconds,
                "sample_frame": b.sample_frame,
                "beat_in_bar": b.beat_in_bar,
                "bar_index": b.bar_index,
                "is_downbeat": b.is_downbeat,
                "confidence": b.confidence,
            }
            for b in grid.beats
        ],
    }


def _beat_grid_from_dict(data: Mapping[str, object]) -> BeatGrid:
    beats = tuple(
        BeatMarker(
            time_seconds=_as_float(item["time_seconds"], "time_seconds"),
            sample_frame=_as_int(item["sample_frame"], "sample_frame"),
            beat_in_bar=_as_int(item["beat_in_bar"], "beat_in_bar"),
            bar_index=_as_int(item["bar_index"], "bar_index"),
            is_downbeat=_as_bool(item["is_downbeat"], "is_downbeat"),
            confidence=_as_float(item.get("confidence", 1.0), "confidence"),
        )
        for item in _as_mapping_list(data["beats"], "beats")
    )
    return BeatGrid(
        sample_rate_hz=_as_int(data["sample_rate_hz"], "sample_rate_hz"),
        total_frames=_as_int(data["total_frames"], "total_frames"),
        nominal_bpm=_as_float(data["nominal_bpm"], "nominal_bpm"),
        beats=beats,
        beats_per_bar=_as_int(data.get("beats_per_bar", 4), "beats_per_bar"),
        first_downbeat_frame=_as_int(data.get("first_downbeat_frame", 0), "first_downbeat_frame"),
        slip_offset_frames=_as_int(data.get("slip_offset_frames", 0), "slip_offset_frames"),
        range_preset=BpmRangePreset(
            _as_str(data.get("range_preset", BpmRangePreset.BPM_70_140.value), "range_preset")
        ),
        is_variable_tempo=_as_bool(data.get("is_variable_tempo", False), "is_variable_tempo"),
    )


def _phrase_to_dict(phrase: PhraseSegment) -> dict[str, object]:
    return {
        "label": phrase.label.value,
        "start_seconds": phrase.start_seconds,
        "end_seconds": phrase.end_seconds,
        "start_frame": phrase.start_frame,
        "end_frame": phrase.end_frame,
        "start_bar": phrase.start_bar,
        "end_bar": phrase.end_bar,
        "confidence": phrase.confidence,
        "snapped_to_downbeat": phrase.snapped_to_downbeat,
    }


def _phrase_from_dict(data: Mapping[str, object]) -> PhraseSegment:
    return PhraseSegment(
        label=PhraseLabel(_as_str(data["label"], "label")),
        start_seconds=_as_float(data["start_seconds"], "start_seconds"),
        end_seconds=_as_float(data["end_seconds"], "end_seconds"),
        start_frame=_as_int(data["start_frame"], "start_frame"),
        end_frame=_as_int(data["end_frame"], "end_frame"),
        start_bar=_as_int(data["start_bar"], "start_bar"),
        end_bar=_as_int(data["end_bar"], "end_bar"),
        confidence=_as_float(data.get("confidence", 1.0), "confidence"),
        snapped_to_downbeat=_as_bool(data.get("snapped_to_downbeat", True), "snapped_to_downbeat"),
    )


def _track_to_dict(track: SourceTrackRef) -> dict[str, object]:
    return {
        "track_id": track.track_id,
        "audio_sha256": track.audio_sha256,
        "original_filename": track.original_filename,
        "source_path": track.source_path,
        "duration_frames": track.duration_frames,
        "sample_rate_hz": track.sample_rate_hz,
        "channels": track.channels,
        "integrated_lufs": None if track.integrated_lufs == -math.inf else track.integrated_lufs,
        "loudness_range_lu": track.loudness_range_lu,
        "beat_grid": _beat_grid_to_dict(track.beat_grid) if track.beat_grid is not None else None,
        "phrases": [_phrase_to_dict(p) for p in track.phrases],
        "key_analysis": (
            _key_analysis_to_dict(track.key_analysis) if track.key_analysis is not None else None
        ),
    }


def _track_from_dict(data: Mapping[str, object]) -> SourceTrackRef:
    raw_grid = data.get("beat_grid")
    raw_key = data.get("key_analysis")
    raw_source_path = data.get("source_path")
    source_path = _as_str(raw_source_path, "source_path") if raw_source_path is not None else None
    if "integrated_lufs" not in data:
        integrated_lufs = DEFAULT_MIXING_REFERENCE_LUFS
    elif data["integrated_lufs"] is None or data["integrated_lufs"] == "-inf":
        integrated_lufs = -math.inf
    else:
        integrated_lufs = _as_float(data["integrated_lufs"], "integrated_lufs")
    return SourceTrackRef(
        track_id=_as_str(data["track_id"], "track_id"),
        audio_sha256=_as_str(data["audio_sha256"], "audio_sha256"),
        original_filename=_as_str(data["original_filename"], "original_filename"),
        duration_frames=_as_int(data["duration_frames"], "duration_frames"),
        sample_rate_hz=_as_int(data["sample_rate_hz"], "sample_rate_hz"),
        channels=_as_int(data.get("channels", 2), "channels"),
        integrated_lufs=integrated_lufs,
        loudness_range_lu=_as_float(data.get("loudness_range_lu", 0.0), "loudness_range_lu"),
        beat_grid=(
            _beat_grid_from_dict(_as_mapping(raw_grid, "beat_grid"))
            if raw_grid is not None
            else None
        ),
        phrases=tuple(
            _phrase_from_dict(item) for item in _as_mapping_list(data.get("phrases", ()), "phrases")
        ),
        key_analysis=(
            _key_analysis_from_dict(_as_mapping(raw_key, "key_analysis"))
            if raw_key is not None
            else None
        ),
        source_path=source_path,
    )


def _stem_cache_key_to_dict(key: StemCacheKey) -> dict[str, object]:
    return {
        "source_audio_sha256": key.source_audio_sha256,
        "stem_kind": key.stem_kind.value,
        "cache_schema_version": key.cache_schema_version,
        "params": {
            "model_id": key.params.model_id,
            "model_sha256": key.params.model_sha256,
            "sample_rate_hz": key.params.sample_rate_hz,
            "overlap": key.params.overlap,
            "two_stage_dry_vocal": key.params.two_stage_dry_vocal,
            "phase_exact_subtraction": key.params.phase_exact_subtraction,
            "bleed_gate_enabled": key.params.bleed_gate_enabled,
            "extra_options": [[k, v] for k, v in key.params.extra_options],
        },
    }


def _stem_cache_key_from_dict(data: Mapping[str, object]) -> StemCacheKey:
    raw_params = _as_mapping(data["params"], "params")
    raw_extra = raw_params.get("extra_options", ())
    if isinstance(raw_extra, (str, bytes)) or not isinstance(raw_extra, Sequence):
        raise TypeError("extra_options must be a list of [key, value] pairs.")
    extra_pairs: list[tuple[str, str]] = []
    for idx, pair in enumerate(raw_extra):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise TypeError(f"extra_options[{idx}] must be a [key, value] pair.")
        extra_pairs.append(
            (
                _as_str(pair[0], f"extra_options[{idx}][0]"),
                _as_str(pair[1], f"extra_options[{idx}][1]"),
            )
        )
    params = StemSeparationParams(
        model_id=_as_str(raw_params["model_id"], "model_id"),
        model_sha256=_as_str(raw_params["model_sha256"], "model_sha256"),
        sample_rate_hz=_as_int(raw_params["sample_rate_hz"], "sample_rate_hz"),
        overlap=_as_int(raw_params["overlap"], "overlap"),
        two_stage_dry_vocal=_as_bool(raw_params["two_stage_dry_vocal"], "two_stage_dry_vocal"),
        phase_exact_subtraction=_as_bool(
            raw_params["phase_exact_subtraction"], "phase_exact_subtraction"
        ),
        bleed_gate_enabled=_as_bool(raw_params["bleed_gate_enabled"], "bleed_gate_enabled"),
        extra_options=tuple(extra_pairs),
    )
    return StemCacheKey(
        source_audio_sha256=_as_str(data["source_audio_sha256"], "source_audio_sha256"),
        stem_kind=StemKind(_as_str(data["stem_kind"], "stem_kind")),
        params=params,
        cache_schema_version=_as_int(data.get("cache_schema_version", 1), "cache_schema_version"),
    )


def _clip_to_dict(clip: StemClip) -> dict[str, object]:
    return {
        "clip_id": clip.clip_id,
        "track_id": clip.track_id,
        "stem_kind": clip.stem_kind.value,
        "source_in_frame": clip.source_in_frame,
        "source_out_frame": clip.source_out_frame,
        "timeline_offset_frames": clip.timeline_offset_frames,
        "stem_cache_key": (
            _stem_cache_key_to_dict(clip.stem_cache_key)
            if clip.stem_cache_key is not None
            else None
        ),
        "time_map": [
            {
                "source_frame": anchor.source_frame,
                "target_frame": anchor.target_frame,
                "pinned": anchor.pinned,
            }
            for anchor in clip.time_map
        ],
        "pitch_shift": {
            "semitone_interval": clip.pitch_shift.semitone_interval,
            "micro_tuning_cents": clip.pitch_shift.micro_tuning_cents,
            "formant_preserve": clip.pitch_shift.formant_preserve,
            "formant_base_hz": clip.pitch_shift.formant_base_hz,
            "tonality_limit_hz": clip.pitch_shift.tonality_limit_hz,
        },
        "gain_db": clip.gain_db,
        "muted": clip.muted,
        "solo": clip.solo,
        "isolator": {
            "low_gain_db": clip.isolator.low_gain_db,
            "mid_gain_db": clip.isolator.mid_gain_db,
            "high_gain_db": clip.isolator.high_gain_db,
            "low_kill": clip.isolator.low_kill,
            "mid_kill": clip.isolator.mid_kill,
            "high_kill": clip.isolator.high_kill,
            "low_crossover_hz": clip.isolator.low_crossover_hz,
            "high_crossover_hz": clip.isolator.high_crossover_hz,
            "high_pass_enabled": clip.isolator.high_pass_enabled,
            "high_pass_hz": clip.isolator.high_pass_hz,
            "vocal_pocket_carve_db": clip.isolator.vocal_pocket_carve_db,
        },
        "gain_envelope": [
            {"position_beats": p.position_beats, "gain_db": p.gain_db} for p in clip.gain_envelope
        ],
        "isolator_envelope": [
            {
                "position_beats": p.position_beats,
                "low_gain_db": p.low_gain_db,
                "mid_gain_db": p.mid_gain_db,
                "high_gain_db": p.high_gain_db,
            }
            for p in clip.isolator_envelope
        ],
    }


def _clip_from_dict(data: Mapping[str, object]) -> StemClip:
    raw_cache_key = data.get("stem_cache_key")
    raw_pitch = _as_mapping(data.get("pitch_shift", {}), "pitch_shift")
    raw_iso = _as_mapping(data.get("isolator", {}), "isolator")
    return StemClip(
        clip_id=_as_str(data["clip_id"], "clip_id"),
        track_id=_as_str(data["track_id"], "track_id"),
        stem_kind=StemKind(_as_str(data["stem_kind"], "stem_kind")),
        source_in_frame=_as_int(data.get("source_in_frame", 0), "source_in_frame"),
        source_out_frame=_as_int(data["source_out_frame"], "source_out_frame"),
        timeline_offset_frames=_as_int(
            data.get("timeline_offset_frames", 0), "timeline_offset_frames"
        ),
        stem_cache_key=(
            _stem_cache_key_from_dict(_as_mapping(raw_cache_key, "stem_cache_key"))
            if raw_cache_key is not None
            else None
        ),
        time_map=tuple(
            WarpAnchor(
                source_frame=_as_int(item["source_frame"], "source_frame"),
                target_frame=_as_int(item["target_frame"], "target_frame"),
                pinned=_as_bool(item.get("pinned", True), "pinned"),
            )
            for item in _as_mapping_list(data.get("time_map", ()), "time_map")
        ),
        pitch_shift=PitchShiftSpec(
            semitone_interval=_as_int(raw_pitch.get("semitone_interval", 0), "semitone_interval"),
            micro_tuning_cents=_as_float(
                raw_pitch.get("micro_tuning_cents", 0.0), "micro_tuning_cents"
            ),
            formant_preserve=_as_bool(raw_pitch.get("formant_preserve", True), "formant_preserve"),
            formant_base_hz=_as_float(raw_pitch.get("formant_base_hz", 0.0), "formant_base_hz"),
            tonality_limit_hz=_as_float(
                raw_pitch.get("tonality_limit_hz", DEFAULT_TONALITY_LIMIT_HZ),
                "tonality_limit_hz",
            ),
        ),
        gain_db=_as_float(data.get("gain_db", 0.0), "gain_db"),
        muted=_as_bool(data.get("muted", False), "muted"),
        solo=_as_bool(data.get("solo", False), "solo"),
        isolator=IsolatorSettings(
            low_gain_db=_as_float(raw_iso.get("low_gain_db", 0.0), "low_gain_db"),
            mid_gain_db=_as_float(raw_iso.get("mid_gain_db", 0.0), "mid_gain_db"),
            high_gain_db=_as_float(raw_iso.get("high_gain_db", 0.0), "high_gain_db"),
            low_kill=_as_bool(raw_iso.get("low_kill", False), "low_kill"),
            mid_kill=_as_bool(raw_iso.get("mid_kill", False), "mid_kill"),
            high_kill=_as_bool(raw_iso.get("high_kill", False), "high_kill"),
            low_crossover_hz=_as_float(
                raw_iso.get("low_crossover_hz", DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ),
                "low_crossover_hz",
            ),
            high_crossover_hz=_as_float(
                raw_iso.get("high_crossover_hz", DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ),
                "high_crossover_hz",
            ),
            high_pass_enabled=_as_bool(
                raw_iso.get("high_pass_enabled", False), "high_pass_enabled"
            ),
            high_pass_hz=_as_float(
                raw_iso.get("high_pass_hz", DEFAULT_VOCAL_HPF_HZ), "high_pass_hz"
            ),
            vocal_pocket_carve_db=_as_float(
                raw_iso.get("vocal_pocket_carve_db", 0.0), "vocal_pocket_carve_db"
            ),
        ),
        gain_envelope=tuple(
            GainEnvelopePoint(
                position_beats=_as_float(item["position_beats"], "position_beats"),
                gain_db=_as_float(item["gain_db"], "gain_db"),
            )
            for item in _as_mapping_list(data.get("gain_envelope", ()), "gain_envelope")
        ),
        isolator_envelope=tuple(
            IsolatorEnvelopePoint(
                position_beats=_as_float(item["position_beats"], "position_beats"),
                low_gain_db=_as_float(item["low_gain_db"], "low_gain_db"),
                mid_gain_db=_as_float(item["mid_gain_db"], "mid_gain_db"),
                high_gain_db=_as_float(item["high_gain_db"], "high_gain_db"),
            )
            for item in _as_mapping_list(data.get("isolator_envelope", ()), "isolator_envelope")
        ),
    )


def _cue_to_dict(cue: CueMarker) -> dict[str, object]:
    return {
        "cue_id": cue.cue_id,
        "label": cue.label,
        "position_beats": cue.position_beats,
        "kind": cue.kind.value,
        "color_hex": cue.color_hex,
        "loop_length_beats": cue.loop_length_beats,
    }


def _cue_from_dict(data: Mapping[str, object]) -> CueMarker:
    raw_loop = data.get("loop_length_beats")
    return CueMarker(
        cue_id=_as_str(data["cue_id"], "cue_id"),
        label=_as_str(data["label"], "label"),
        position_beats=_as_float(data["position_beats"], "position_beats"),
        kind=CueKind(_as_str(data.get("kind", CueKind.HOT_CUE.value), "kind")),
        color_hex=_as_str(data.get("color_hex", "#FFFFFF"), "color_hex"),
        loop_length_beats=(
            _as_float(raw_loop, "loop_length_beats") if raw_loop is not None else None
        ),
    )


# ---------------------------------------------------------------------------
# Frozen Subsystem Protocol Interfaces
# ---------------------------------------------------------------------------


@runtime_checkable
class DirectoryProvider(Protocol):
    """Resolves OS-native portable application directories."""

    def resolve(self) -> AppDirectoryLayout: ...


@runtime_checkable
class ProjectManifestStore(Protocol):
    """Persists and loads non-destructive .mashup project manifests."""

    def load(self, path: Path) -> MashupProjectManifest: ...

    def save(self, manifest: MashupProjectManifest, path: Path) -> None: ...


@runtime_checkable
class StemCacheStore(Protocol):
    """Content-addressed storage and zero-copy memory-mapped stem access."""

    def contains(self, key: StemCacheKey) -> bool: ...

    def resolve_path(self, key: StemCacheKey) -> Path: ...

    def put_stem(self, key: StemCacheKey, audio: NDArray[np.float32]) -> Path: ...

    def open_memmap(self, key: StemCacheKey) -> NDArray[np.float32]: ...


@runtime_checkable
class BeatTracker(Protocol):
    """Variable-tempo beat and Bar-1 downbeat analyzer."""

    def analyze_beats(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        preset: BpmRangePreset = BpmRangePreset.BPM_70_140,
    ) -> BeatGrid: ...


@runtime_checkable
class PhraseSegmenter(Protocol):
    """Functional song phrase segmenter consuming pre-separated stems."""

    def segment_phrases(
        self,
        stem_paths: Mapping[StemKind, Path],
        beat_grid: BeatGrid,
    ) -> tuple[PhraseSegment, ...]: ...


@runtime_checkable
class KeyDetector(Protocol):
    """Concert-pitch micro-tuning and electronic-profiled key analyzer."""

    def analyze_key(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        profile: KeyProfile = KeyProfile.EDMA,
    ) -> KeyAnalysis: ...


@runtime_checkable
class TimePitchStretcher(Protocol):
    """Sample-exact constant-pitch tempo warper and formant-preserving pitch shifter."""

    def process_offline(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        time_map: Sequence[WarpAnchor],
        pitch_shift: PitchShiftSpec,
    ) -> NDArray[np.float32]: ...


@runtime_checkable
class MipmapBuilder(Protocol):
    """Multi-resolution 3-band Bessel RGB waveform mipmap pyramid generator."""

    def build_pyramid(
        self,
        audio: NDArray[np.float32],
        *,
        source_digest: str,
        stem_kind: StemKind,
        sample_rate_hz: int,
        dtype: MipmapDType = MipmapDType.FLOAT32,
    ) -> tuple[MipmapPyramidHeader, bytes]: ...


@runtime_checkable
class StemSeparator(Protocol):
    """Subprocess-isolated source separation worker boundary."""

    def separate(
        self,
        source_path: Path,
        source_audio_sha256: str,
        params: StemSeparationParams,
        stems: Sequence[StemKind],
    ) -> Mapping[StemKind, StemCacheKey]: ...


# ---------------------------------------------------------------------------
# Phase 6 Mastering, Stem Container & Export Contracts
# ---------------------------------------------------------------------------

DEFAULT_EXPORT_TARGET_LUFS: Final[float] = -14.0
DEFAULT_CLUB_DJ_TARGET_LUFS: Final[float] = -11.0
DEFAULT_TRUE_PEAK_CEILING_DBTP: Final[float] = -1.0
LUFS_GATE_FLOOR: Final[float] = -70.0


def _require_peak_db(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(
            f"{field_name} must be a finite number or -inf, got {value!r}."
        )
    if value == -math.inf:
        return
    _require_range(value, field_name, high=48.0)


def _require_non_empty_file_path(value: Path, field_name: str) -> None:
    if (
        not isinstance(value, Path)
        or not str(value).strip()
        or not value.name.strip()
        or value.name in (".", "..")
    ):
        raise ContractValidationError(f"{field_name} must be a non-empty file Path.")


class MasteringPreset(StrEnum):
    """Target integrated loudness presets for offline export mastering."""

    STREAMING_14_LUFS = "streaming_-14"
    CLUB_DJ_11_LUFS = "club_-11"
    LOUD_CLUB_9_LUFS = "club_-9"
    CUSTOM = "custom"

    @property
    def target_lufs(self) -> float | None:
        if self is MasteringPreset.STREAMING_14_LUFS:
            return DEFAULT_EXPORT_TARGET_LUFS
        if self is MasteringPreset.CLUB_DJ_11_LUFS:
            return DEFAULT_CLUB_DJ_TARGET_LUFS
        if self is MasteringPreset.LOUD_CLUB_9_LUFS:
            return -9.0
        return None


class ExportAudioFormat(StrEnum):
    """Supported offline master and stem export container formats."""

    WAV_24 = "wav_24"
    FLAC_24 = "flac_24"
    MP3_320_CBR = "mp3_320_cbr"
    STEM_MP4 = "stem_mp4"
    STEM_M4A = "stem_m4a"


class StemMuxCodec(StrEnum):
    """Audio codec used inside Native Instruments 5-track .stem containers."""

    ALAC = "alac"
    AAC = "aac"


class Id3Version(StrEnum):
    """ID3v2 tag revision for exported MP3 files (CDJ/Rekordbox compatibility)."""

    ID3V2_3 = "2.3"
    ID3V2_4 = "2.4"


class KeyTagNotation(StrEnum):
    """Musical key string formatting convention for audio tags and DJ XML."""

    CAMELOT = "camelot"
    STANDARD = "standard"
    OPEN_KEY = "open_key"


@dataclass(frozen=True, slots=True)
class LoudnessMeasurement:
    """ITU-R BS.1770-4 loudness and peak telemetry for an audio buffer."""

    integrated_lufs: float
    loudness_range_lu: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    is_below_gate_floor: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.is_below_gate_floor, bool):
            raise ContractValidationError(
                "is_below_gate_floor must be a bool, "
                f"got {type(self.is_below_gate_floor).__name__}."
            )
        if (
            not isinstance(self.integrated_lufs, bool)
            and isinstance(self.integrated_lufs, (int, float))
            and self.integrated_lufs == -math.inf
        ):
            if not self.is_below_gate_floor:
                raise ContractValidationError(
                    "integrated_lufs may be -inf only when is_below_gate_floor is True."
                )
        else:
            _require_range(
                self.integrated_lufs,
                "integrated_lufs",
                low=LUFS_GATE_FLOOR,
                high=48.0,
            )
            if self.integrated_lufs <= LUFS_GATE_FLOOR and not self.is_below_gate_floor:
                raise ContractValidationError(
                    f"is_below_gate_floor must be True when integrated_lufs <= {LUFS_GATE_FLOOR}."
                )
        _require_range(self.loudness_range_lu, "loudness_range_lu", low=0.0)
        _require_peak_db(self.sample_peak_dbfs, "sample_peak_dbfs")
        _require_peak_db(self.true_peak_dbtp, "true_peak_dbtp")


@dataclass(frozen=True, slots=True)
class MasteringConfig:
    """Configuration for two-pass loudness normalization and true-peak limiting."""

    target_lufs: float = DEFAULT_EXPORT_TARGET_LUFS
    true_peak_ceiling_dbtp: float = DEFAULT_TRUE_PEAK_CEILING_DBTP
    lookahead_ms: float = 5.0
    release_ms: float = 80.0
    oversample_factor: int = 4
    gate_floor_lufs: float = LUFS_GATE_FLOOR
    preset: MasteringPreset = MasteringPreset.STREAMING_14_LUFS

    def __post_init__(self) -> None:
        _require_range(self.target_lufs, "target_lufs", low=-30.0, high=-3.0)
        _require_range(
            self.true_peak_ceiling_dbtp,
            "true_peak_ceiling_dbtp",
            low=-6.0,
            high=0.0,
        )
        _require_range(self.lookahead_ms, "lookahead_ms", low=0.5, high=50.0)
        _require_range(self.release_ms, "release_ms", low=5.0, high=2000.0)
        _require_int(self.oversample_factor, "oversample_factor")
        if self.oversample_factor not in (1, 2, 4, 8):
            raise ContractValidationError(
                f"oversample_factor must be one of (1, 2, 4, 8), got {self.oversample_factor}."
            )
        _require_range(self.gate_floor_lufs, "gate_floor_lufs", low=LUFS_GATE_FLOOR, high=-40.0)
        if not isinstance(self.preset, MasteringPreset):
            raise ContractValidationError(f"preset must be a MasteringPreset, got {self.preset!r}.")


@dataclass(frozen=True, slots=True)
class MasteringReport:
    """Telemetry summary produced by two-pass offline loudness mastering."""

    input_measurement: LoudnessMeasurement
    output_measurement: LoudnessMeasurement
    applied_linear_gain_db: float
    max_limiter_reduction_db: float
    gate_floor_bypassed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.input_measurement, LoudnessMeasurement):
            raise ContractValidationError(
                "input_measurement must be a LoudnessMeasurement, "
                f"got {type(self.input_measurement).__name__}."
            )
        if not isinstance(self.output_measurement, LoudnessMeasurement):
            raise ContractValidationError(
                "output_measurement must be a LoudnessMeasurement, "
                f"got {type(self.output_measurement).__name__}."
            )
        _require_finite_float(self.applied_linear_gain_db, "applied_linear_gain_db")
        _require_range(self.max_limiter_reduction_db, "max_limiter_reduction_db", low=0.0)
        if not isinstance(self.gate_floor_bypassed, bool):
            raise ContractValidationError(
                "gate_floor_bypassed must be a bool, "
                f"got {type(self.gate_floor_bypassed).__name__}."
            )


@dataclass(frozen=True, slots=True)
class StemTrackSpec:
    """Native Instruments Traktor stem slot label and #RRGGBB UI color."""

    name: str
    color_hex: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "name")
        if not isinstance(self.color_hex, str) or not _COLOR_HEX_RE.fullmatch(self.color_hex):
            raise ContractValidationError(
                f"color_hex must be a #RRGGBB hex string, got {self.color_hex!r}."
            )


DEFAULT_NI_STEM_SPECS: Final[tuple[StemTrackSpec, ...]] = (
    StemTrackSpec("Drums", "#fd4a4a"),
    StemTrackSpec("Bass", "#ffff00"),
    StemTrackSpec("Melody", "#00e8e8"),
    StemTrackSpec("Vocals", "#ad65ff"),
)


@dataclass(frozen=True, slots=True)
class StemMuxRequest:
    """Request parameters for muxing a 5-track Native Instruments .stem container."""

    output_path: Path
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    codec: StemMuxCodec = StemMuxCodec.ALAC
    aac_bitrate_kbps: int = 256
    stem_specs: tuple[StemTrackSpec, ...] = DEFAULT_NI_STEM_SPECS
    title: str = ""
    artist: str = ""
    bpm: float | None = None
    key_text: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_file_path(self.output_path, "output_path")
        lower_name = self.output_path.name.lower()
        if not lower_name.endswith((".stem.mp4", ".stem.m4a")) or len(lower_name) <= 9:
            raise ContractValidationError(
                "output_path filename must end with '.stem.mp4' or '.stem.m4a', "
                f"got {self.output_path.name!r}."
            )
        _require_sample_rate(self.sample_rate_hz)
        if not isinstance(self.codec, StemMuxCodec):
            raise ContractValidationError(f"codec must be a StemMuxCodec, got {self.codec!r}.")
        _require_int(self.aac_bitrate_kbps, "aac_bitrate_kbps")
        if not (96 <= self.aac_bitrate_kbps <= 512):
            raise ContractValidationError(
                f"aac_bitrate_kbps must be in [96, 512], got {self.aac_bitrate_kbps}."
            )
        if not isinstance(self.stem_specs, tuple) or len(self.stem_specs) != 4:
            raise ContractValidationError("stem_specs must contain exactly 4 StemTrackSpec items.")
        for idx, spec in enumerate(self.stem_specs):
            if not isinstance(spec, StemTrackSpec):
                raise ContractValidationError(
                    f"stem_specs[{idx}] must be a StemTrackSpec, got {type(spec).__name__}."
                )
        for text_field in ("title", "artist", "key_text"):
            if not isinstance(getattr(self, text_field), str):
                raise ContractValidationError(f"{text_field} must be a string.")
        if self.bpm is not None:
            _require_range(self.bpm, "bpm", low=MIN_BPM, high=MAX_BPM)


@dataclass(frozen=True, slots=True)
class ExportMetadata:
    """Tagging metadata embedded in exported audio files and Rekordbox XML."""

    title: str
    artist: str = ""
    album: str = ""
    bpm: float | None = None
    camelot_key: CamelotKey | None = None
    key_notation: KeyTagNotation = KeyTagNotation.CAMELOT
    comment: str = ""
    id3_version: Id3Version = Id3Version.ID3V2_3

    def __post_init__(self) -> None:
        _require_non_empty_str(self.title, "title")
        for text_field in ("artist", "album", "comment"):
            if not isinstance(getattr(self, text_field), str):
                raise ContractValidationError(f"{text_field} must be a string.")
        if self.bpm is not None:
            _require_range(self.bpm, "bpm", low=MIN_BPM, high=MAX_BPM)
        if self.camelot_key is not None and not isinstance(self.camelot_key, CamelotKey):
            raise ContractValidationError(
                f"camelot_key must be a CamelotKey or None, got {self.camelot_key!r}."
            )
        if not isinstance(self.key_notation, KeyTagNotation):
            raise ContractValidationError(
                f"key_notation must be a KeyTagNotation, got {self.key_notation!r}."
            )
        if not isinstance(self.id3_version, Id3Version):
            raise ContractValidationError(
                f"id3_version must be an Id3Version, got {self.id3_version!r}."
            )

    def formatted_key(self) -> str | None:
        """Format camelot_key per key_notation (<= 3 chars for ID3v2.3 TKEY compliance)."""
        if self.camelot_key is None:
            return None
        if self.key_notation is KeyTagNotation.CAMELOT:
            return self.camelot_key.code
        if self.key_notation is KeyTagNotation.OPEN_KEY:
            return self.camelot_key.open_key
        suffix = "m" if self.camelot_key.mode is MusicalMode.MINOR else ""
        return f"{self.camelot_key.canonical_tonic}{suffix}"


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """End-to-end offline export, mastering, tagging, and Rekordbox XML request."""

    output_path: Path
    audio_format: ExportAudioFormat
    metadata: ExportMetadata
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    mastering: MasteringConfig | None = field(default_factory=MasteringConfig)
    stem_codec: StemMuxCodec = StemMuxCodec.ALAC
    aac_bitrate_kbps: int = 256
    export_rekordbox_xml: bool = False
    rekordbox_xml_path: Path | None = None

    def __post_init__(self) -> None:
        _require_non_empty_file_path(self.output_path, "output_path")
        if not isinstance(self.audio_format, ExportAudioFormat):
            raise ContractValidationError(
                f"audio_format must be an ExportAudioFormat, got {self.audio_format!r}."
            )
        if not isinstance(self.metadata, ExportMetadata):
            raise ContractValidationError(
                f"metadata must be an ExportMetadata, got {type(self.metadata).__name__}."
            )
        _require_sample_rate(self.sample_rate_hz)
        if self.mastering is not None and not isinstance(self.mastering, MasteringConfig):
            raise ContractValidationError(
                f"mastering must be a MasteringConfig or None, got {type(self.mastering).__name__}."
            )
        if not isinstance(self.stem_codec, StemMuxCodec):
            raise ContractValidationError(
                f"stem_codec must be a StemMuxCodec, got {self.stem_codec!r}."
            )
        _require_int(self.aac_bitrate_kbps, "aac_bitrate_kbps")
        if not (96 <= self.aac_bitrate_kbps <= 512):
            raise ContractValidationError(
                f"aac_bitrate_kbps must be in [96, 512], got {self.aac_bitrate_kbps}."
            )
        lower_name = self.output_path.name.lower()
        if self.audio_format is ExportAudioFormat.STEM_MP4 and (
            not lower_name.endswith(".stem.mp4") or len(lower_name) <= 9
        ):
            raise ContractValidationError(
                "output_path must end with '.stem.mp4' when audio_format is STEM_MP4, "
                f"got {self.output_path.name!r}."
            )
        if self.audio_format is ExportAudioFormat.STEM_M4A and (
            not lower_name.endswith(".stem.m4a") or len(lower_name) <= 9
        ):
            raise ContractValidationError(
                "output_path must end with '.stem.m4a' when audio_format is STEM_M4A, "
                f"got {self.output_path.name!r}."
            )
        if not isinstance(self.export_rekordbox_xml, bool):
            raise ContractValidationError(
                "export_rekordbox_xml must be a bool, "
                f"got {type(self.export_rekordbox_xml).__name__}."
            )
        if self.rekordbox_xml_path is not None:
            _require_non_empty_file_path(self.rekordbox_xml_path, "rekordbox_xml_path")


@runtime_checkable
class LoudnessMasterer(Protocol):
    """BS.1770-4 loudness metering, import gain matching, and two-pass mastering."""

    def measure_loudness(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
    ) -> LoudnessMeasurement: ...

    def match_import_gain(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        target_lufs: float = DEFAULT_MIXING_REFERENCE_LUFS,
    ) -> tuple[NDArray[np.float32], float, LoudnessMeasurement]: ...

    def master_two_pass(
        self,
        audio: NDArray[np.float32],
        sample_rate_hz: int,
        *,
        config: MasteringConfig | None = None,
    ) -> tuple[NDArray[np.float32], MasteringReport]: ...


@runtime_checkable
class StemContainerMuxer(Protocol):
    """Native Instruments Traktor 5-track .stem.mp4/.stem.m4a container muxer."""

    def mux_stems(
        self,
        *,
        master: NDArray[np.float32],
        drums: NDArray[np.float32],
        bass: NDArray[np.float32],
        other: NDArray[np.float32],
        vocals: NDArray[np.float32],
        request: StemMuxRequest,
    ) -> Path: ...


__all__ = [
    "DEFAULT_CLUB_DJ_TARGET_LUFS",
    "DEFAULT_CONCERT_PITCH_HZ",
    "DEFAULT_EXPORT_TARGET_LUFS",
    "DEFAULT_ISOLATOR_HIGH_CROSSOVER_HZ",
    "DEFAULT_ISOLATOR_LOW_CROSSOVER_HZ",
    "DEFAULT_MIXING_REFERENCE_LUFS",
    "DEFAULT_NI_STEM_SPECS",
    "DEFAULT_SAMPLE_RATE_HZ",
    "DEFAULT_TONALITY_LIMIT_HZ",
    "DEFAULT_TRUE_PEAK_CEILING_DBTP",
    "DEFAULT_VOCAL_HPF_HZ",
    "EXCLUDED_COPYLEFT_PACKAGES",
    "EXCLUDED_NONCOMMERCIAL_MODELS",
    "LUFS_GATE_FLOOR",
    "MAX_BPM",
    "MAX_GAIN_DB",
    "MAX_SEMITONE_INTERVAL",
    "MIN_BPM",
    "MIN_GAIN_DB",
    "MIN_SEMITONE_INTERVAL",
    "MIPMAP_BAND_HIGH_CROSSOVER_HZ",
    "MIPMAP_BAND_LOW_CROSSOVER_HZ",
    "MIPMAP_DEFAULT_BASE_BUCKET_FRAMES",
    "MIPMAP_DEFAULT_LEVELS",
    "MIPMAP_FORMAT_VERSION",
    "MIPMAP_HEADER_MAGIC",
    "MIPMAP_SUMMARY_CHANNELS",
    "SCHEMA_VERSION",
    "SUPPORTED_PROJECT_SAMPLE_RATES",
    "AppDirectoryLayout",
    "AudioProcessingError",
    "BeatGrid",
    "BeatMarker",
    "BeatTracker",
    "BpmRangePreset",
    "CacheIntegrityError",
    "CamelotKey",
    "CamelotRing",
    "ContractValidationError",
    "CueKind",
    "CueMarker",
    "DirectoryProvider",
    "ExportAudioFormat",
    "ExportMetadata",
    "ExportRequest",
    "GainEnvelopePoint",
    "Id3Version",
    "IsolatorEnvelopePoint",
    "IsolatorSettings",
    "KeyAnalysis",
    "KeyCandidate",
    "KeyDetector",
    "KeyProfile",
    "KeyTagNotation",
    "LicenseComplianceError",
    "LicenseTrack",
    "LoudnessMasterer",
    "LoudnessMeasurement",
    "ManifestSerializationError",
    "MashupProjectManifest",
    "MashupStudioError",
    "MasteringConfig",
    "MasteringPreset",
    "MasteringReport",
    "MipmapBuilder",
    "MipmapDType",
    "MipmapLevelHeader",
    "MipmapPyramidHeader",
    "ModelCheckpointRef",
    "ModelLicenseTier",
    "MusicalMode",
    "PhraseLabel",
    "PhraseSegment",
    "PhraseSegmenter",
    "PitchShiftSpec",
    "ProjectManifestStore",
    "SourceTrackRef",
    "StemCacheKey",
    "StemCacheStore",
    "StemClip",
    "StemContainerMuxer",
    "StemKind",
    "StemMuxCodec",
    "StemMuxRequest",
    "StemSeparationParams",
    "StemSeparator",
    "StemTrackSpec",
    "StretchCacheKey",
    "StretchQualityMode",
    "TempoAutomationPoint",
    "TimePitchStretcher",
    "VocalShiftTier",
    "WarpAnchor",
    "net_semitone_shift",
    "tempo_duration_ratio",
    "tempo_speed_ratio",
    "tuning_offset_cents",
    "validate_sha256",
    "validate_track_b_package",
]
