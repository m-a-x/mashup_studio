"""Licensing Track B SHA-256 model catalog, verification, and download manager.

Implements the AI Model-Weights Licensing Matrix from ``docs/SPEC.md``:

- ``MIT``: Explicit MIT weights (Kim Mel-Band RoFormer, kuielab MDX-Net,
  CPJKU/beat_this ``small0`` and ``final0`` with copyright training-data note).
- ``MIT_ATTRIBUTION``: MIT weights carrying mandatory visible in-app credit
  ``"UVR (Anjok07 & aufr33)"`` (UVR-Team MDX-Net ``Inst_HQ_1..5``,
  ``UVR_MDXNET_KARA_2.onnx``, and VR-Arch ``UVR-DeEcho-DeReverb``).
- ``GPL_EXTERNAL_DATA``: Opt-in only external-data mere-aggregation tier
  (``anvuew Dereverb Mel-Band RoFormer``) accompanied by a GPL-3.0 notice.
- ``UNSTATED_VERIFY``: Opt-in only MIT-inherited/unstated release assets
  (ZFTurbo MSST ``SCNet``, ``SC-Former``, ``BS-RoFormer``) accompanied by a
  commercial verification notice.
- ``NON_COMMERCIAL_EXCLUDED``: Permanently hard-blocked under Track B
  (Meta ``HTDemucs`` / ``htdemucs_ft`` / ``htdemucs_6s``, ``becruily`` RoFormer,
  ``Sucial`` Dereverb, ``DeFormer``, and ``madmom``).

All downloaded checkpoints are stored under ``AppDirectoryLayout.models_dir``
using atomic temp-file writes, streaming SHA-256 digest verification, and
automatic cleanup or quarantine of corrupted files.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

from mashup_studio import __version__
from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    AppDirectoryLayout,
    CacheIntegrityError,
    ContractValidationError,
    LicenseComplianceError,
    MashupStudioError,
    ModelCheckpointRef,
    ModelLicenseTier,
    StemKind,
    validate_sha256,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from http.client import HTTPMessage
    from typing import IO

    from mashup_studio.contracts import DirectoryProvider

# ---------------------------------------------------------------------------
# Licensing Track B Policy Constants
# ---------------------------------------------------------------------------

UVR_MANDATORY_CREDIT: Final[str] = "UVR (Anjok07 & aufr33)"

BEAT_THIS_TRAINING_DATA_NOTE: Final[str] = (
    "MIT weights (CPJKU/beat_this); authors note training audio included "
    "copyrighted songs for user risk assessment."
)

GPL_EXTERNAL_DATA_NOTICE: Final[str] = (
    "GPL-3.0 External Data Notice (Mere Aggregation): This checkpoint is "
    "fetched strictly as a separate external data file under GNU GPL-3.0 and "
    "is not bundled with or linked into Mashup Studio application code. "
    "Full GPL-3.0 license terms apply to redistribution of these weights."
)

UNSTATED_COMMERCIAL_VERIFY_NOTICE: Final[str] = (
    "Commercial Verification Required: Distributed as release assets on an MIT "
    "repository without an explicit separate weights license file; obtain brief "
    "written confirmation from the upstream author before commercial bundling."
)

TRACK_B_EXCLUDED_MODEL_FAMILIES: Final[tuple[str, ...]] = (
    "htdemucs",
    "madmom",
    "becruily",
    "sucial",
    "deformer",
)

DEFAULT_ALLOWED_TIERS: Final[frozenset[ModelLicenseTier]] = frozenset(
    {
        ModelLicenseTier.MIT,
        ModelLicenseTier.MIT_ATTRIBUTION,
    }
)

_SAFE_FILENAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")
_HASH_CHUNK_BYTES: Final[int] = 1_048_576
_DOWNLOAD_CHUNK_BYTES: Final[int] = 262_144
_CUSTOM_REGISTRY_FILENAME: Final[str] = "custom_models.json"
_VERIFIED_RECEIPTS_FILENAME: Final[str] = ".verified_receipts.json"
_VERIFIED_RECEIPTS_LOCK_FILENAME: Final[str] = ".verified_receipts.lock"

_INPROC_RECEIPT_LOCKS_GUARD = threading.Lock()
_INPROC_RECEIPT_LOCKS: dict[Path, threading.Lock] = {}


def _get_inproc_receipt_lock(models_dir: Path) -> threading.Lock:
    resolved = models_dir.resolve()
    with _INPROC_RECEIPT_LOCKS_GUARD:
        lock = _INPROC_RECEIPT_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _INPROC_RECEIPT_LOCKS[resolved] = lock
        return lock


class _FcntlModuleProtocol(Protocol):
    LOCK_EX: int
    LOCK_UN: int

    def flock(self, fd: int, operation: int) -> None: ...


class _MsvcrtModuleProtocol(Protocol):
    LK_NBLCK: int
    LK_UNLCK: int

    def locking(self, fd: int, mode: int, nbytes: int) -> None: ...


@contextlib.contextmanager
def _cross_process_receipt_lock(
    models_dir: Path,
    *,
    create_dir: bool = True,
) -> Generator[None]:
    """Serialize ``.verified_receipts.json`` across threads and processes.

    Tolerates read-only or unavailable directories gracefully by falling back
    to the in-process lock when the lock file cannot be opened or locked.
    """
    thread_lock = _get_inproc_receipt_lock(models_dir)
    with thread_lock:
        if create_dir:
            with contextlib.suppress(OSError):
                models_dir.mkdir(parents=True, exist_ok=True)
        if not models_dir.is_dir():
            yield
            return

        lock_path = models_dir / _VERIFIED_RECEIPTS_LOCK_FILENAME
        fcntl_mod: _FcntlModuleProtocol | None = None
        try:
            fcntl_mod = cast("_FcntlModuleProtocol", importlib.import_module("fcntl"))
        except ImportError:
            fcntl_mod = None

        if fcntl_mod is not None:
            try:
                lock_fh = lock_path.open("a+b")
            except OSError:
                yield
                return
            with lock_fh:
                locked = False
                try:
                    fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_EX)
                    locked = True
                except OSError:
                    pass
                try:
                    yield
                finally:
                    if locked:
                        with contextlib.suppress(OSError):
                            fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_UN)
            return

        try:
            msvcrt_mod = cast("_MsvcrtModuleProtocol", importlib.import_module("msvcrt"))
            lock_fh = lock_path.open("a+b")
        except (ImportError, OSError):
            yield
            return
        with lock_fh:
            locked = False
            try:
                if lock_fh.tell() == 0:
                    lock_fh.write(b"\x00")
                    lock_fh.flush()
                lock_fh.seek(0)
                deadline = time.monotonic() + 30.0
                while True:
                    try:
                        msvcrt_mod.locking(lock_fh.fileno(), msvcrt_mod.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.01)
            except OSError:
                pass
            try:
                yield
            finally:
                if locked:
                    with contextlib.suppress(OSError):
                        lock_fh.seek(0)
                        msvcrt_mod.locking(lock_fh.fileno(), msvcrt_mod.LK_UNLCK, 1)


class ModelDownloadCancelledError(MashupStudioError):
    """Raised when a model checkpoint download is cancelled cooperatively."""


class ModelTask(StrEnum):
    """Functional audio task served by a managed neural checkpoint."""

    VOCAL_SEPARATION = "vocal_separation"
    INSTRUMENTAL_SEPARATION = "instrumental_separation"
    KARAOKE_LEAD_BACKING = "karaoke_lead_backing"
    DEREVERB = "dereverb"
    MULTI_STEM_4 = "multi_stem_4"
    MULTI_STEM_6 = "multi_stem_6"
    BEAT_TRACKING = "beat_tracking"


@dataclass(frozen=True, slots=True)
class ModelInferenceProfile:
    """Architecture-specific DSP/STFT preprocessing parameters for an ONNX checkpoint."""

    model_sample_rate_hz: int | None = None
    n_fft: int | None = None
    hop_length: int | None = None
    segment_frames: int | None = None
    compensate: float = 1.0
    stft_window: str = "hann"
    stft_normalized: bool = False
    stft_standardize: bool = False
    invert_primary_output: bool = False

    def __post_init__(self) -> None:
        if self.model_sample_rate_hz is not None and (
            isinstance(self.model_sample_rate_hz, bool)
            or not isinstance(self.model_sample_rate_hz, int)
            or self.model_sample_rate_hz <= 0
        ):
            raise ContractValidationError(
                f"model_sample_rate_hz must be a positive int, got {self.model_sample_rate_hz!r}."
            )
        if self.n_fft is not None and (
            isinstance(self.n_fft, bool)
            or not isinstance(self.n_fft, int)
            or self.n_fft <= 0
            or (self.n_fft % 2) != 0
        ):
            raise ContractValidationError(f"n_fft must be a positive even int, got {self.n_fft!r}.")
        if self.hop_length is not None and (
            isinstance(self.hop_length, bool)
            or not isinstance(self.hop_length, int)
            or self.hop_length <= 0
        ):
            raise ContractValidationError(
                f"hop_length must be a positive int, got {self.hop_length!r}."
            )
        if self.segment_frames is not None and (
            isinstance(self.segment_frames, bool)
            or not isinstance(self.segment_frames, int)
            or self.segment_frames <= 0
        ):
            raise ContractValidationError(
                f"segment_frames must be a positive int, got {self.segment_frames!r}."
            )
        if (
            isinstance(self.compensate, bool)
            or not isinstance(self.compensate, (int, float))
            or not math.isfinite(self.compensate)
            or self.compensate <= 0.0
        ):
            raise ContractValidationError(
                f"compensate must be a positive finite number, got {self.compensate!r}."
            )
        if self.stft_window not in ("hann", "rect"):
            raise ContractValidationError(
                f"stft_window must be 'hann' or 'rect', got {self.stft_window!r}."
            )


RECOMMENDED_PACK_MODEL_IDS: Final[tuple[str, ...]] = (
    "scnet-4stem-onnx",
    "kim-vocal-2-mdx",
    "uvr-mdx-net-inst-hq-3",
    "uvr-mdxnet-kara-2",
    "cpjku-beat-this-small0",
)


@dataclass(frozen=True, slots=True)
class ModelCatalogEntry:
    """Immutable catalog descriptor pairing a checkpoint ref with Track B policy metadata."""

    checkpoint: ModelCheckpointRef
    display_name: str
    family: str
    task: ModelTask
    output_stems: tuple[StemKind, ...] = ()
    download_url: str | None = None
    compliance_note: str = ""
    license_notice: str | None = None
    approx_size_mb: float | None = None
    inference_profile: ModelInferenceProfile | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint, ModelCheckpointRef):
            raise ContractValidationError("checkpoint must be a ModelCheckpointRef.")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ContractValidationError("display_name must be a non-empty string.")
        if not isinstance(self.family, str) or not self.family.strip():
            raise ContractValidationError("family must be a non-empty string.")
        if not isinstance(self.task, ModelTask):
            raise ContractValidationError(f"task must be a ModelTask, got {self.task!r}.")
        _validate_safe_filename(self.checkpoint.filename)
        if self.approx_size_mb is not None and (
            isinstance(self.approx_size_mb, bool)
            or not isinstance(self.approx_size_mb, (int, float))
            or not math.isfinite(self.approx_size_mb)
            or self.approx_size_mb <= 0.0
        ):
            raise ContractValidationError(
                "approx_size_mb must be a positive finite number when provided, "
                f"got {self.approx_size_mb!r}."
            )

    @property
    def model_id(self) -> str:
        return self.checkpoint.model_id

    @property
    def filename(self) -> str:
        return self.checkpoint.filename

    @property
    def sha256(self) -> str:
        return self.checkpoint.sha256

    @property
    def weights_tier(self) -> ModelLicenseTier:
        return self.checkpoint.weights_tier

    @property
    def attribution(self) -> str | None:
        return self.checkpoint.attribution

    @property
    def is_onnx_runtime_ready(self) -> bool:
        """Return True if this checkpoint is a native ``.onnx`` graph executable by ONNX Runtime."""
        return Path(self.filename).suffix.lower() == ".onnx"

    @property
    def runtime_compatibility(self) -> str:
        """Human-readable runtime execution status for UI display."""
        suffix = Path(self.filename).suffix.lower()
        if suffix == ".onnx":
            return "ONNX Runtime Ready"
        if suffix in {".ckpt", ".pth", ".pt", ".th"}:
            return "Requires ONNX Conversion (.onnx)"
        return f"External Format ({suffix or 'unknown'})"

    @property
    def has_download_url(self) -> bool:
        """Return True if an upstream HTTPS download URL is configured."""
        return bool(self.download_url and self.download_url.strip())


@dataclass(frozen=True, slots=True)
class InstalledModel:
    """Verified on-disk model checkpoint ready for inference activation."""

    entry: ModelCatalogEntry
    path: Path
    sha256: str
    size_bytes: int
    required_credit: str | None
    verified: bool = True

    @property
    def model_id(self) -> str:
        return self.entry.model_id

    @property
    def checkpoint(self) -> ModelCheckpointRef:
        return self.entry.checkpoint


@dataclass(frozen=True, slots=True)
class ModelVerificationResult:
    """Integrity audit outcome for an individual checkpoint in ``models_dir``."""

    model_id: str
    path: Path
    installed: bool
    verified: bool
    expected_sha256: str
    actual_sha256: str | None = None
    error: str | None = None
    quarantined_path: Path | None = None


type ModelDownloader = Callable[[ModelCatalogEntry, Path], object]


# ---------------------------------------------------------------------------
# Validation & Streaming Digest Helpers
# ---------------------------------------------------------------------------


def _placeholder_sha256(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _validate_safe_filename(filename: str) -> str:
    if (
        not isinstance(filename, str)
        or not filename.strip()
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or Path(filename).name != filename
        or _SAFE_FILENAME_RE.fullmatch(filename) is None
    ):
        raise ContractValidationError(
            f"Checkpoint filename {filename!r} must be a safe basename without path separators."
        )
    return filename


_EXCLUDED_SEPARATOR_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("htdemucs", re.compile(r"(?<![a-z0-9])ht[-_.\s]+demucs(?![a-z])")),
    ("htdemucs", re.compile(r"(?<![a-z0-9])demucs[-_.\s]+ht(?![a-z])")),
    ("madmom", re.compile(r"(?<![a-z0-9])mad[-_.\s]+mom(?![a-z])")),
    ("becruily", re.compile(r"(?<![a-z0-9])be[-_.\s]+cruily(?![a-z])")),
    ("deformer", re.compile(r"(?<![a-z0-9])de[-_.\s]+former(?![a-z])")),
)


def _matches_excluded_noncommercial_family(identifier: str) -> str | None:
    normalized = identifier.strip().lower()
    if not normalized:
        return None
    tokens = set(re.split(r"[^a-z0-9]+", normalized))
    for family in TRACK_B_EXCLUDED_MODEL_FAMILIES:
        if family in tokens or family in normalized:
            return family
    for family, pattern in _EXCLUDED_SEPARATOR_PATTERNS:
        if pattern.search(normalized) is not None:
            return family
    return None


def validate_model_identifier(model_id: str, filename: str = "") -> None:
    """Reject identifiers belonging to Track-B excluded non-commercial model families."""
    for label, value in (("model_id", model_id), ("filename", filename)):
        if not value:
            continue
        matched = _matches_excluded_noncommercial_family(value)
        if matched is not None:
            raise LicenseComplianceError(
                f"Model {label}={value!r} matches non-commercial/research-only family "
                f"{matched!r} and is permanently blocked under Licensing Track B."
            )


_EXCLUDED_CODE_LICENSE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![a-z])(?:a?gpl)(?:[-_\s]*v?\d(?:\.\d)?)?(?![a-z])"
    r"|cc[-_\s]*by[-_\s]*nc"
    r"|non[-_\s]*commercial"
    r"|research[-_\s]*only"
)


def _validate_track_b_code_license(code_license: str, model_id: str) -> None:
    """Reject copyleft (GPL/AGPL, excluding LGPL) or non-commercial code licenses."""
    normalized = code_license.strip().lower()
    if _EXCLUDED_CODE_LICENSE_RE.search(normalized) is not None:
        raise LicenseComplianceError(
            f"Model checkpoint {model_id!r} declares disallowed code_license={code_license!r} "
            "under Licensing Track B (permissive / LGPL only)."
        )


def validate_track_b_model(
    checkpoint: ModelCheckpointRef,
    *,
    allow_gpl_external_data: bool = False,
    allow_unstated_verify: bool = False,
) -> None:
    """Enforce Licensing Track B compliance and opt-in tier gates for a checkpoint."""
    if not isinstance(checkpoint, ModelCheckpointRef):
        raise ContractValidationError(
            f"checkpoint must be a ModelCheckpointRef, got {type(checkpoint).__name__}."
        )
    # 1. Enforce frozen contract non-commercial blocklist first.
    checkpoint.assert_track_b_allowed()

    # 2. Enforce copyleft/non-commercial code_license policy (GPL/AGPL excluded; LGPL allowed).
    _validate_track_b_code_license(checkpoint.code_license, checkpoint.model_id)

    # 3. Enforce full SPEC non-commercial/research-only blocklist on ID and filename.
    validate_model_identifier(checkpoint.model_id, checkpoint.filename)

    # 4. Enforce opt-in tier gates.
    tier = checkpoint.weights_tier
    if tier is ModelLicenseTier.NON_COMMERCIAL_EXCLUDED:
        raise LicenseComplianceError(
            f"Model checkpoint {checkpoint.model_id!r} ({tier.value}) is excluded under Track B."
        )
    if tier is ModelLicenseTier.GPL_EXTERNAL_DATA and not allow_gpl_external_data:
        raise LicenseComplianceError(
            f"Model checkpoint {checkpoint.model_id!r} is in tier {tier.value!r} (GPL-3.0 "
            "external data mere-aggregation) and is excluded unless explicitly opted in "
            "(allow_gpl_external_data=True)."
        )
    if tier is ModelLicenseTier.UNSTATED_VERIFY and not allow_unstated_verify:
        raise LicenseComplianceError(
            f"Model checkpoint {checkpoint.model_id!r} is in tier {tier.value!r} "
            "(MIT-inherited/unstated weights) and is excluded unless explicitly opted in "
            "(allow_unstated_verify=True)."
        )


def _compute_streaming_sha256_with_stat(
    path: Path | str,
    *,
    chunk_bytes: int = _HASH_CHUNK_BYTES,
) -> tuple[str, os.stat_result]:
    """Compute SHA-256 hex digest and ``os.fstat`` from the exact same open file descriptor."""
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ContractValidationError(f"chunk_bytes must be a positive int, got {chunk_bytes!r}.")
    file_path = Path(path)
    if not file_path.is_file():
        raise CacheIntegrityError(f"Checkpoint file does not exist: {file_path}")
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as fh:
            while True:
                block = fh.read(chunk_bytes)
                if not block:
                    break
                hasher.update(block)
            stat_result = os.fstat(fh.fileno())
    except OSError as err:
        raise CacheIntegrityError(f"Failed to read checkpoint file {file_path}: {err}") from err
    return validate_sha256(hasher.hexdigest(), field_name="sha256"), stat_result


def compute_streaming_sha256(path: Path | str, *, chunk_bytes: int = _HASH_CHUNK_BYTES) -> str:
    """Compute a file's SHA-256 hex digest using bounded streaming reads."""
    digest, _stat = _compute_streaming_sha256_with_stat(path, chunk_bytes=chunk_bytes)
    return digest


# ---------------------------------------------------------------------------
# Built-In Track B Model Catalog (Aligned with docs/SPEC.md Licensing Matrix)
# ---------------------------------------------------------------------------


_UVR_RELEASE_BASE: Final[str] = (
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models"
)


def _build_builtin_catalog() -> tuple[ModelCatalogEntry, ...]:
    entries: list[ModelCatalogEntry] = [
        # --- Tier: MIT (Explicit MIT Weights — Best-in-Class ONNX Ready) ---
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="scnet-4stem-onnx",
                filename="scnet_cpu.onnx",
                sha256="f2c050b7264d2b2401497beb712c26a50e6162dfb951041060f23f84929d600e",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="starrytong/SCNet & demixr (MIT)",
            ),
            display_name="SCNet 4-Stem (Drums/Bass/Other/Vocals)",
            family="scnet",
            task=ModelTask.MULTI_STEM_4,
            output_stems=(StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS),
            download_url=(
                "https://github.com/demixr/scnet-executorch/releases/download/v0.1.2/scnet_cpu.onnx"
            ),
            compliance_note=(
                "Explicit MIT (starrytong/SCNet + demixr/scnet-executorch ONNX export). "
                "Fast studio-grade 4-stem separation on CPU & GPU."
            ),
            approx_size_mb=52.3,
            inference_profile=ModelInferenceProfile(
                model_sample_rate_hz=44_100,
                n_fft=4_096,
                hop_length=1_024,
                segment_frames=343_980,
                compensate=1.0,
                stft_window="rect",
                stft_normalized=True,
                stft_standardize=True,
            ),
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="kim-mel-band-roformer-vocals",
                filename="melband_roformer_vocals.onnx",
                sha256="64a4f3bee48fbe7d971b23875adc924ed004c3533f49672592641dddc0f6f561",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="KimberlyJensen (MIT)",
            ),
            display_name="Kim Mel-Band RoFormer (Vocals — SOTA)",
            family="mel_band_roformer",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            download_url=(
                "https://huggingface.co/smank/mel-band-roformer-vocals-onnx/"
                "resolve/main/melband_roformer_vocals.onnx"
            ),
            compliance_note=(
                "Explicit MIT (KimberleyJSN Mel-Band RoFormer + smank MIT ONNX conversion, "
                "SDR 10.98 on MUSDB18HQ). Cleared for open-source and commercial apps."
            ),
            approx_size_mb=953.3,
            inference_profile=ModelInferenceProfile(
                model_sample_rate_hz=44_100,
                segment_frames=352_800,
            ),
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="kim-vocal-2-mdx",
                filename="Kim_Vocal_2.onnx",
                sha256="ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="KimberlyJensen (MIT)",
            ),
            display_name="Kim Vocal 2 (Fast MDX-Net Vocals)",
            family="mdx_net",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            download_url=f"{_UVR_RELEASE_BASE}/Kim_Vocal_2.onnx",
            compliance_note=(
                "Author-cleared permissive weights (KimberlyJensen); fast, high-clarity "
                "MDX-Net vocal isolation suitable for CPU and GPU."
            ),
            approx_size_mb=66.8,
            inference_profile=ModelInferenceProfile(
                model_sample_rate_hz=44_100,
                n_fft=7_680,
                hop_length=1_024,
                compensate=1.009,
            ),
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="kuielab-mdx-net-vocals",
                filename="kuielab_a_vocals.onnx",
                sha256="daba83c2ee1afee9139766ad64c9b6808d6b6f092fff04bed3338be50baac721",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="kuielab MDX-Net (MIT)",
            ),
            display_name="kuielab MDX-Net (Vocals)",
            family="mdx_net",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            download_url=f"{_UVR_RELEASE_BASE}/kuielab_a_vocals.onnx",
            compliance_note=(
                "Explicit MIT weights. Cleared for open-source and commercial apps with MIT notice."
            ),
            approx_size_mb=29.7,
            inference_profile=ModelInferenceProfile(
                model_sample_rate_hz=44_100,
                n_fft=6_144,
                hop_length=1_024,
                compensate=1.035,
            ),
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="cpjku-beat-this-small0",
                filename="beat_this_small0.onnx",
                sha256="53fda6e96afae7f44d898fa5f020272eda967a92839306bf7a3d0898fb8a0d9a",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="CPJKU/beat_this (ISMIR 2024, Foscarin et al.)",
            ),
            display_name="CPJKU/beat_this small0 (ONNX)",
            family="beat_this",
            task=ModelTask.BEAT_TRACKING,
            output_stems=(),
            download_url=(
                "https://huggingface.co/nilsbc/beat-this-onnx/resolve/main/beat_this_small0.onnx"
            ),
            compliance_note=BEAT_THIS_TRAINING_DATA_NOTE,
            license_notice=BEAT_THIS_TRAINING_DATA_NOTE,
            approx_size_mb=10.6,
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="cpjku-beat-this-final0",
                filename="beat_this_final0.onnx",
                sha256="a7e2c68b27f9db6a73416017f784ea8551a01373f4955a98db018827760c4a14",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
                attribution="CPJKU/beat_this (ISMIR 2024, Foscarin et al.)",
            ),
            display_name="CPJKU/beat_this final0 (ONNX)",
            family="beat_this",
            task=ModelTask.BEAT_TRACKING,
            output_stems=(),
            download_url=(
                "https://huggingface.co/nilsbc/beat-this-onnx/resolve/main/beat_this_final0.onnx"
            ),
            compliance_note=BEAT_THIS_TRAINING_DATA_NOTE,
            license_notice=BEAT_THIS_TRAINING_DATA_NOTE,
            approx_size_mb=83.2,
        ),
        # --- Tier: MIT_ATTRIBUTION (UVR-Team MDX-Net Voc_FT, Inst_HQ_1..5, KARA_2) ---
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="uvr-mdx-net-voc-ft",
                filename="UVR-MDX-NET-Voc_FT.onnx",
                sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
                attribution=UVR_MANDATORY_CREDIT,
            ),
            display_name="UVR-MDX-NET-Voc_FT (Fine-Tuned Vocals)",
            family="mdx_net",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            download_url=f"{_UVR_RELEASE_BASE}/UVR-MDX-NET-Voc_FT.onnx",
            compliance_note=(
                f"MIT + Mandatory Credit: must display visible in-app credit to "
                f'"{UVR_MANDATORY_CREDIT}".'
            ),
            license_notice=f"Required visible attribution: {UVR_MANDATORY_CREDIT}",
            approx_size_mb=66.8,
            inference_profile=ModelInferenceProfile(
                model_sample_rate_hz=44_100,
                n_fft=7_680,
                hop_length=1_024,
                compensate=1.021,
            ),
        ),
    ]

    # --- Tier: MIT_ATTRIBUTION (UVR-Team MDX-Net Inst_HQ_1..5, KARA_2, DeEcho-DeReverb) ---
    inst_hq_specs: tuple[tuple[int, str, float, int, float], ...] = (
        (
            1,
            "38a045c4ded87e3bf97b609ec5be7910e8a7cecec455f507227ab12b5e29f7f9",
            66.8,
            6_144,
            1.035,
        ),
        (
            2,
            "197f8ab296df850f961e68c595f6649acb7d9e621b5600b460f3458967299112",
            66.8,
            6_144,
            1.033,
        ),
        (
            3,
            "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc",
            66.8,
            6_144,
            1.022,
        ),
        (
            4,
            "3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8",
            59.1,
            5_120,
            1.019,
        ),
        (
            5,
            "811cb24095d865763752310848b7ec86aeede0626cb05749ab35350e46897000",
            59.1,
            5_120,
            1.010,
        ),
    )
    for idx, sha_hex, size_mb, n_fft_val, comp_val in inst_hq_specs:
        entries.append(
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id=f"uvr-mdx-net-inst-hq-{idx}",
                    filename=f"UVR-MDX-NET-Inst_HQ_{idx}.onnx",
                    sha256=sha_hex,
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
                    attribution=UVR_MANDATORY_CREDIT,
                ),
                display_name=f"UVR-MDX-NET-Inst_HQ_{idx}",
                family="mdx_net",
                task=ModelTask.INSTRUMENTAL_SEPARATION,
                output_stems=(StemKind.INSTRUMENTAL, StemKind.VOCALS),
                download_url=f"{_UVR_RELEASE_BASE}/UVR-MDX-NET-Inst_HQ_{idx}.onnx",
                compliance_note=(
                    f"MIT + Mandatory Credit: must display visible in-app credit to "
                    f'"{UVR_MANDATORY_CREDIT}".'
                ),
                license_notice=f"Required visible attribution: {UVR_MANDATORY_CREDIT}",
                approx_size_mb=size_mb,
                inference_profile=ModelInferenceProfile(
                    model_sample_rate_hz=44_100,
                    n_fft=n_fft_val,
                    hop_length=1_024,
                    compensate=comp_val,
                ),
            )
        )

    entries.extend(
        [
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="uvr-mdxnet-kara-2",
                    filename="UVR_MDXNET_KARA_2.onnx",
                    sha256="bf32e15105a09c0f7dddd2b67346146334d6f3ecb399ed7638eba2ab07cbf5f4",
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
                    attribution=UVR_MANDATORY_CREDIT,
                ),
                display_name="UVR MDX-Net Karaoke 2 (Lead/Backing Vocals)",
                family="mdx_net",
                task=ModelTask.KARAOKE_LEAD_BACKING,
                output_stems=(StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS),
                download_url=f"{_UVR_RELEASE_BASE}/UVR_MDXNET_KARA_2.onnx",
                compliance_note=(
                    f"MIT + Mandatory Credit: must display visible in-app credit to "
                    f'"{UVR_MANDATORY_CREDIT}".'
                ),
                license_notice=f"Required visible attribution: {UVR_MANDATORY_CREDIT}",
                approx_size_mb=52.8,
                inference_profile=ModelInferenceProfile(
                    model_sample_rate_hz=44_100,
                    n_fft=5_120,
                    hop_length=1_024,
                    compensate=1.065,
                    invert_primary_output=True,
                ),
            ),
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="uvr-deecho-dereverb",
                    filename="UVR-DeEcho-DeReverb.pth",
                    sha256=_placeholder_sha256("uvr/vr_arch:DeEcho-DeReverb:pth:v1"),
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
                    attribution=UVR_MANDATORY_CREDIT,
                ),
                display_name="UVR VR-Arch DeEcho-DeReverb",
                family="vr_arch",
                task=ModelTask.DEREVERB,
                output_stems=(StemKind.LEAD_VOCALS,),
                compliance_note=(
                    f"MIT + Mandatory Credit: must display visible in-app credit to "
                    f'"{UVR_MANDATORY_CREDIT}".'
                ),
                license_notice=f"Required visible attribution: {UVR_MANDATORY_CREDIT}",
                approx_size_mb=223.7,
            ),
            # --- Tier: GPL_EXTERNAL_DATA (Opt-in Mere Aggregation Only) ---
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="anvuew-dereverb-mel-band-roformer",
                    filename="dereverb_mel_band_roformer_anvuew.ckpt",
                    sha256=_placeholder_sha256("anvuew/dereverb_mel_band_roformer:gpl3:v1"),
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
                    attribution="anvuew (GPL-3.0 external weights)",
                ),
                display_name="anvuew Dereverb Mel-Band RoFormer",
                family="mel_band_roformer",
                task=ModelTask.DEREVERB,
                output_stems=(StemKind.LEAD_VOCALS,),
                compliance_note=(
                    "Opt-in only: fetch strictly as a separate external data file "
                    "(mere aggregation) accompanied by GPL-3.0 license text."
                ),
                license_notice=GPL_EXTERNAL_DATA_NOTICE,
                approx_size_mb=913.0,
            ),
            # --- Tier: UNSTATED_VERIFY (Opt-in with Commercial Verification Notice) ---
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="zfturbo-msst-scnet",
                    filename="scnet_xl_ihf_4stems.ckpt",
                    sha256=_placeholder_sha256("zfturbo/msst:scnet:v1"),
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.UNSTATED_VERIFY,
                    attribution="ZFTurbo / MSST (MIT-inherited/unstated weights)",
                ),
                display_name="ZFTurbo MSST SCNet (4-Stem)",
                family="scnet",
                task=ModelTask.MULTI_STEM_4,
                output_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
                compliance_note=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                license_notice=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                approx_size_mb=164.0,
            ),
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="zfturbo-msst-sc-former",
                    filename="scformer_fp16_4stems.ckpt",
                    sha256=_placeholder_sha256("zfturbo/msst:sc_former:fp16:v1"),
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.UNSTATED_VERIFY,
                    attribution="ZFTurbo / MSST (MIT-inherited/unstated weights)",
                ),
                display_name="ZFTurbo MSST SC-Former FP16 (4-Stem)",
                family="sc_former",
                task=ModelTask.MULTI_STEM_4,
                output_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
                compliance_note=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                license_notice=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                approx_size_mb=38.4,
            ),
            ModelCatalogEntry(
                checkpoint=ModelCheckpointRef(
                    model_id="zfturbo-msst-bs-roformer",
                    filename="bs_roformer_viperx_1297.ckpt",
                    sha256=_placeholder_sha256("zfturbo/msst:bs_roformer:v1"),
                    code_license="MIT",
                    weights_tier=ModelLicenseTier.UNSTATED_VERIFY,
                    attribution="ZFTurbo / MSST (MIT-inherited/unstated weights)",
                ),
                display_name="ZFTurbo MSST BS-RoFormer (Vocals)",
                family="bs_roformer",
                task=ModelTask.VOCAL_SEPARATION,
                output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
                compliance_note=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                license_notice=UNSTATED_COMMERCIAL_VERIFY_NOTICE,
                approx_size_mb=639.0,
            ),
        ]
    )
    return tuple(entries)


def _build_excluded_audit_catalog() -> tuple[ModelCatalogEntry, ...]:
    """Read-only audit records for permanently blocked non-commercial models."""
    return (
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="htdemucs",
                filename="htdemucs.th",
                sha256=_placeholder_sha256("meta/htdemucs:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="Meta Research (Research-Only, Excluded)",
            ),
            display_name="Meta HTDemucs",
            family="htdemucs",
            task=ModelTask.MULTI_STEM_4,
            output_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
            compliance_note="Research-only weights (not MIT); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="htdemucs_ft",
                filename="htdemucs_ft.th",
                sha256=_placeholder_sha256("meta/htdemucs_ft:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="Meta Research (Research-Only, Excluded)",
            ),
            display_name="Meta HTDemucs Fine-Tuned",
            family="htdemucs",
            task=ModelTask.MULTI_STEM_4,
            output_stems=(StemKind.VOCALS, StemKind.DRUMS, StemKind.BASS, StemKind.OTHER),
            compliance_note="Research-only weights (not MIT); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="htdemucs_6s",
                filename="htdemucs_6s.th",
                sha256=_placeholder_sha256("meta/htdemucs_6s:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="Meta Research (Research-Only, Excluded)",
            ),
            display_name="Meta HTDemucs 6-Stem",
            family="htdemucs",
            task=ModelTask.MULTI_STEM_6,
            output_stems=(
                StemKind.VOCALS,
                StemKind.DRUMS,
                StemKind.BASS,
                StemKind.OTHER,
                StemKind.GUITAR,
                StemKind.KEYS,
            ),
            compliance_note="Research-only weights (not MIT); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="becruily-roformer",
                filename="becruily_mel_band_roformer.ckpt",
                sha256=_placeholder_sha256("becruily/roformer:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="becruily (CC-BY-NC, Excluded)",
            ),
            display_name="becruily Mel-Band RoFormer",
            family="becruily",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            compliance_note="Non-commercial (CC-BY-NC); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="sucial-dereverb",
                filename="sucial_dereverb.ckpt",
                sha256=_placeholder_sha256("sucial/dereverb:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="Sucial (CC-BY-NC, Excluded)",
            ),
            display_name="Sucial Dereverb",
            family="sucial",
            task=ModelTask.DEREVERB,
            output_stems=(StemKind.LEAD_VOCALS,),
            compliance_note="Non-commercial (CC-BY-NC); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="deformer",
                filename="deformer.ckpt",
                sha256=_placeholder_sha256("deformer/weights:excluded"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="DeFormer (CC-BY-NC, Excluded)",
            ),
            display_name="DeFormer",
            family="deformer",
            task=ModelTask.VOCAL_SEPARATION,
            output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
            compliance_note="Non-commercial (CC-BY-NC); hard-blocked under Track B.",
        ),
        ModelCatalogEntry(
            checkpoint=ModelCheckpointRef(
                model_id="madmom",
                filename="madmom_downbeats.pkl",
                sha256=_placeholder_sha256("cpjku/madmom:excluded"),
                code_license="BSD-2-Clause",
                weights_tier=ModelLicenseTier.NON_COMMERCIAL_EXCLUDED,
                attribution="madmom (CC BY-NC-SA 4.0, Excluded)",
            ),
            display_name="madmom DBN Beat Tracker",
            family="madmom",
            task=ModelTask.BEAT_TRACKING,
            output_stems=(),
            compliance_note="Non-commercial (CC BY-NC-SA 4.0); hard-blocked under Track B.",
        ),
    )


BUILTIN_MODEL_CATALOG: Final[tuple[ModelCatalogEntry, ...]] = _build_builtin_catalog()
EXCLUDED_MODEL_AUDIT_CATALOG: Final[tuple[ModelCatalogEntry, ...]] = _build_excluded_audit_catalog()


# ---------------------------------------------------------------------------
# Track B SHA-256 Model Manager
# ---------------------------------------------------------------------------


class ModelManager:
    """Track-B compliant SHA-256 model catalog, installer, and credit manager."""

    def __init__(
        self,
        *,
        directory_provider: DirectoryProvider | None = None,
        layout: AppDirectoryLayout | None = None,
        models_dir: Path | None = None,
        allow_gpl_external_data: bool = False,
        allow_unstated_verify: bool = False,
        allow_insecure_schemes: bool = False,
        include_builtin_catalog: bool = True,
    ) -> None:
        if models_dir is not None:
            if not isinstance(models_dir, Path) or not str(models_dir).strip():
                raise ContractValidationError("models_dir must be a non-empty Path.")
            self._layout: AppDirectoryLayout | None = layout
            self._models_dir = models_dir
        elif layout is not None:
            if not isinstance(layout, AppDirectoryLayout):
                raise ContractValidationError("layout must be an AppDirectoryLayout.")
            self._layout = layout
            self._models_dir = layout.models_dir
        else:
            provider: DirectoryProvider = (
                PlatformDirectoryProvider() if directory_provider is None else directory_provider
            )
            resolved = provider.resolve()
            self._layout = resolved
            self._models_dir = resolved.models_dir

        self._allow_gpl_external_data = bool(allow_gpl_external_data)
        self._allow_unstated_verify = bool(allow_unstated_verify)
        self._allow_insecure_schemes = bool(allow_insecure_schemes)
        self._catalog: dict[str, ModelCatalogEntry] = {}
        self._unloaded_custom_entries: list[dict[str, object]] = []
        self._receipt_lock = threading.Lock()
        self._verified_receipts: dict[str, dict[str, int | str]] = {}
        self._receipts_file_sig: tuple[int, int, int] | None = None

        if include_builtin_catalog:
            for entry in BUILTIN_MODEL_CATALOG:
                self._catalog[entry.model_id] = entry
        self._load_persisted_custom_models()
        self.reload_verified_receipts()

    @property
    def custom_registry_path(self) -> Path:
        return self._models_dir / _CUSTOM_REGISTRY_FILENAME

    @property
    def verified_receipts_path(self) -> Path:
        return self._models_dir / _VERIFIED_RECEIPTS_FILENAME

    @staticmethod
    def _parse_verified_receipts_payload(raw: object) -> dict[str, dict[str, int | str]]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, dict[str, int | str]] = {}
        for fname, rec in raw.items():
            if not isinstance(fname, str) or not isinstance(rec, dict):
                continue
            size = rec.get("size")
            mtime_ns = rec.get("mtime_ns")
            sha = rec.get("sha256")
            if (
                isinstance(size, int)
                and not isinstance(size, bool)
                and size > 0
                and isinstance(mtime_ns, int)
                and not isinstance(mtime_ns, bool)
                and isinstance(sha, str)
                and len(sha) == 64
            ):
                parsed[fname] = {"size": size, "mtime_ns": mtime_ns, "sha256": sha}
        return parsed

    def _current_receipts_file_sig(self) -> tuple[int, int, int] | None:
        receipt_path = self.verified_receipts_path
        try:
            st = receipt_path.stat()
        except OSError:
            return None
        return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))

    def _read_verified_receipts_from_disk_locked(
        self,
    ) -> tuple[dict[str, dict[str, int | str]], tuple[int, int, int] | None]:
        receipt_path = self.verified_receipts_path
        try:
            with receipt_path.open("r", encoding="utf-8") as fh:
                st = os.fstat(fh.fileno())
                content = fh.read()
        except OSError:
            return {}, None
        sig = (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            return {}, sig
        return self._parse_verified_receipts_payload(raw), sig

    def _write_verified_receipts_atomic_locked(
        self,
        receipts: dict[str, dict[str, int | str]],
    ) -> tuple[int, int, int] | None:
        receipt_path = self.verified_receipts_path
        tmp_path = (
            self._models_dir
            / f".{_VERIFIED_RECEIPTS_FILENAME}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            self._models_dir.mkdir(parents=True, exist_ok=True)
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(json.dumps(receipts, indent=2, sort_keys=True))
                fh.flush()
                os.fsync(fh.fileno())
                st = os.fstat(fh.fileno())
            os.replace(tmp_path, receipt_path)
            return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            return None

    def reload_verified_receipts(self) -> None:
        """Reload ``.verified_receipts.json`` from disk with thread and cross-process locking."""
        receipt_path = self.verified_receipts_path
        lock_path = self._models_dir / _VERIFIED_RECEIPTS_LOCK_FILENAME
        if not receipt_path.is_file() and not lock_path.is_file():
            with self._receipt_lock, _get_inproc_receipt_lock(self._models_dir):
                if not receipt_path.is_file():
                    self._verified_receipts = {}
                    self._receipts_file_sig = None
                    return
        with self._receipt_lock, _cross_process_receipt_lock(self._models_dir, create_dir=False):
            parsed, sig = self._read_verified_receipts_from_disk_locked()
            self._verified_receipts = parsed
            self._receipts_file_sig = sig

    def _load_verified_receipts(self) -> None:
        self.reload_verified_receipts()

    def _save_verified_receipts(self) -> None:
        with self._receipt_lock, _cross_process_receipt_lock(self._models_dir, create_dir=True):
            snapshot = dict(self._verified_receipts)
            sig = self._write_verified_receipts_atomic_locked(snapshot)
            if sig is not None:
                self._receipts_file_sig = sig

    def _record_verified_receipt(
        self,
        entry: ModelCatalogEntry,
        path: Path,
        *,
        stat_result: os.stat_result | None = None,
    ) -> None:
        if stat_result is not None:
            st = stat_result
        else:
            try:
                st = path.stat()
            except OSError:
                return
        if st.st_size <= 0:
            return
        new_rec: dict[str, int | str] = {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": entry.sha256,
        }
        with self._receipt_lock, _cross_process_receipt_lock(self._models_dir, create_dir=True):
            disk_receipts, _disk_sig = self._read_verified_receipts_from_disk_locked()
            disk_receipts[entry.filename] = new_rec
            new_sig = self._write_verified_receipts_atomic_locked(disk_receipts)
            if new_sig is not None:
                self._verified_receipts = disk_receipts
                self._receipts_file_sig = new_sig
            else:
                self._verified_receipts[entry.filename] = new_rec

    def _clear_verified_receipt(
        self,
        filename: str,
        *,
        keep_if_sha256: str | None = None,
    ) -> None:
        def _should_remove(rec: object) -> bool:
            if keep_if_sha256 is None:
                return True
            return not (isinstance(rec, dict) and rec.get("sha256") == keep_if_sha256)

        if not self._models_dir.is_dir():
            with self._receipt_lock:
                if filename in self._verified_receipts and _should_remove(
                    self._verified_receipts[filename]
                ):
                    self._verified_receipts.pop(filename, None)
                return
        with self._receipt_lock, _cross_process_receipt_lock(self._models_dir, create_dir=False):
            disk_receipts, disk_sig = self._read_verified_receipts_from_disk_locked()
            if filename in disk_receipts and _should_remove(disk_receipts[filename]):
                disk_receipts.pop(filename, None)
                new_sig = self._write_verified_receipts_atomic_locked(disk_receipts)
                if new_sig is not None:
                    self._verified_receipts = disk_receipts
                    self._receipts_file_sig = new_sig
                else:
                    self._verified_receipts.pop(filename, None)
            else:
                if disk_sig is not None:
                    self._verified_receipts = disk_receipts
                    self._receipts_file_sig = disk_sig
                elif filename in self._verified_receipts and _should_remove(
                    self._verified_receipts[filename]
                ):
                    self._verified_receipts.pop(filename, None)

    def has_valid_verification_receipt(self, model_id: str) -> bool:
        """Return True iff ``model_id`` is permitted, on disk, and has a valid verified receipt."""
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        entry = self._catalog.get(model_id)
        if entry is None:
            return False
        try:
            self._assert_entry_permitted(entry)
        except MashupStudioError:
            return False
        current_sig = self._current_receipts_file_sig()
        needs_reload = False
        with self._receipt_lock:
            if current_sig != self._receipts_file_sig:
                needs_reload = True
        if needs_reload:
            self.reload_verified_receipts()
        with self._receipt_lock:
            rec = self._verified_receipts.get(entry.filename)
        if rec is None or rec.get("sha256") != entry.sha256:
            return False
        dest = self._models_dir / entry.filename
        try:
            if not dest.is_file():
                return False
            st = dest.stat()
        except OSError:
            return False
        return (
            st.st_size > 0
            and int(st.st_size) == rec.get("size")
            and int(st.st_mtime_ns) == rec.get("mtime_ns")
        )

    def recommended_pack_status(self) -> tuple[int, int]:
        """Return ``(installed_nonempty_count, total_pack_count)`` for the recommended pack."""
        installed = 0
        for mid in RECOMMENDED_PACK_MODEL_IDS:
            entry = self._catalog.get(mid)
            if entry is None:
                continue
            dest = self._models_dir / entry.filename
            try:
                if dest.is_file() and dest.stat().st_size > 0:
                    installed += 1
            except OSError:
                continue
        return (installed, len(RECOMMENDED_PACK_MODEL_IDS))

    def _load_persisted_custom_models(self) -> None:
        reg_path = self.custom_registry_path
        if not reg_path.is_file():
            return
        try:
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(raw, list):
            return
        builtin_ids = {e.model_id for e in BUILTIN_MODEL_CATALOG}
        unloaded_ids: set[str] = set()
        unloaded_filenames_lower: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                ref = ModelCheckpointRef(
                    model_id=str(item["model_id"]),
                    filename=str(item["filename"]),
                    sha256=str(item["sha256"]),
                    code_license=str(item.get("code_license", "MIT")),
                    weights_tier=ModelLicenseTier(str(item.get("weights_tier", "mit"))),
                    attribution=(
                        str(item["attribution"]) if item.get("attribution") is not None else None
                    ),
                )
                stems = tuple(StemKind(str(s)) for s in item.get("output_stems", ()))
                entry = ModelCatalogEntry(
                    checkpoint=ref,
                    display_name=str(item.get("display_name", ref.model_id)),
                    family=str(item.get("family", "custom_onnx")),
                    task=ModelTask(str(item.get("task", ModelTask.VOCAL_SEPARATION.value))),
                    output_stems=stems,
                    download_url=(
                        str(item["download_url"]) if item.get("download_url") is not None else None
                    ),
                    compliance_note=str(item.get("compliance_note", "")),
                    license_notice=(
                        str(item["license_notice"])
                        if item.get("license_notice") is not None
                        else None
                    ),
                    approx_size_mb=(
                        float(item["approx_size_mb"])
                        if item.get("approx_size_mb") is not None
                        else None
                    ),
                )
            except (KeyError, TypeError, ValueError, MashupStudioError):
                continue

            # Never allow persisted custom entries to override built-in catalog IDs
            # or collide (case-insensitively) with any already-loaded catalog filename.
            fname_lower = entry.filename.lower()
            if (
                entry.model_id in builtin_ids
                or entry.model_id in self._catalog
                or entry.model_id in unloaded_ids
                or fname_lower in unloaded_filenames_lower
                or any(
                    existing.filename.lower() == fname_lower for existing in self._catalog.values()
                )
            ):
                continue

            try:
                self.register_model(entry, overwrite=False)
            except LicenseComplianceError:
                # Preserve valid opt-in custom entries (GPL_EXTERNAL_DATA / UNSTATED_VERIFY)
                # that are only disabled in this session, without preserving hard-blocked entries.
                try:
                    validate_track_b_model(
                        entry.checkpoint,
                        allow_gpl_external_data=True,
                        allow_unstated_verify=True,
                    )
                    validate_model_identifier(entry.family, entry.display_name)
                except MashupStudioError:
                    continue
                self._unloaded_custom_entries.append(dict(item))
                unloaded_ids.add(entry.model_id)
                unloaded_filenames_lower.add(fname_lower)
                continue
            except MashupStudioError:
                continue

    def _save_persisted_custom_models(self) -> None:
        builtin_ids = {entry.model_id for entry in BUILTIN_MODEL_CATALOG}
        custom_entries = [
            entry
            for entry in self._catalog.values()
            if entry.model_id not in builtin_ids and entry.family == "custom_onnx"
        ]
        active_ids = {entry.model_id for entry in custom_entries} | builtin_ids
        preserved_unloaded = [
            dict(raw_entry)
            for raw_entry in self._unloaded_custom_entries
            if str(raw_entry.get("model_id", "")) not in active_ids
        ]
        if not custom_entries and not preserved_unloaded:
            return
        self._models_dir.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, object]] = [
            {
                "model_id": e.model_id,
                "filename": e.filename,
                "sha256": e.sha256,
                "code_license": e.checkpoint.code_license,
                "weights_tier": e.weights_tier.value,
                "attribution": e.attribution,
                "display_name": e.display_name,
                "family": e.family,
                "task": e.task.value,
                "output_stems": [s.value for s in e.output_stems],
                "download_url": e.download_url,
                "compliance_note": e.compliance_note,
                "license_notice": e.license_notice,
                "approx_size_mb": e.approx_size_mb,
            }
            for e in custom_entries
        ]
        payload.extend(preserved_unloaded)
        reg_path = self.custom_registry_path
        tmp_path = reg_path.with_name(f".{reg_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, reg_path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def quarantine_dir(self) -> Path:
        return self._models_dir / ".quarantine"

    @property
    def layout(self) -> AppDirectoryLayout | None:
        return self._layout

    @property
    def allow_gpl_external_data(self) -> bool:
        return self._allow_gpl_external_data

    @property
    def allow_unstated_verify(self) -> bool:
        return self._allow_unstated_verify

    @property
    def allow_insecure_schemes(self) -> bool:
        return self._allow_insecure_schemes

    @property
    def allowed_tiers(self) -> frozenset[ModelLicenseTier]:
        tiers = set(DEFAULT_ALLOWED_TIERS)
        if self._allow_gpl_external_data:
            tiers.add(ModelLicenseTier.GPL_EXTERNAL_DATA)
        if self._allow_unstated_verify:
            tiers.add(ModelLicenseTier.UNSTATED_VERIFY)
        return frozenset(tiers)

    def _assert_entry_permitted(self, entry: ModelCatalogEntry) -> None:
        validate_track_b_model(
            entry.checkpoint,
            allow_gpl_external_data=self._allow_gpl_external_data,
            allow_unstated_verify=self._allow_unstated_verify,
        )
        validate_model_identifier(entry.family, entry.display_name)

    def register_model(
        self,
        entry_or_ref: ModelCatalogEntry | ModelCheckpointRef,
        *,
        display_name: str | None = None,
        family: str = "custom_onnx",
        task: ModelTask = ModelTask.VOCAL_SEPARATION,
        output_stems: Sequence[StemKind] = (StemKind.VOCALS, StemKind.INSTRUMENTAL),
        download_url: str | None = None,
        compliance_note: str = "",
        license_notice: str | None = None,
        overwrite: bool = False,
    ) -> ModelCatalogEntry:
        """Validate Track B compliance and register a model checkpoint in the catalog."""
        if isinstance(entry_or_ref, ModelCatalogEntry):
            entry = entry_or_ref
        elif isinstance(entry_or_ref, ModelCheckpointRef):
            entry = ModelCatalogEntry(
                checkpoint=entry_or_ref,
                display_name=display_name or entry_or_ref.model_id,
                family=family,
                task=task,
                output_stems=tuple(output_stems),
                download_url=download_url,
                compliance_note=compliance_note,
                license_notice=license_notice,
            )
        else:
            raise ContractValidationError(
                "entry_or_ref must be a ModelCatalogEntry or ModelCheckpointRef."
            )

        self._assert_entry_permitted(entry)
        prev_entry = self._catalog.get(entry.model_id)
        if not overwrite and prev_entry is not None:
            raise ContractValidationError(f"Model {entry.model_id!r} is already registered.")
        target_fname_lower = entry.filename.lower()
        for existing_id, existing_entry in self._catalog.items():
            if (
                existing_id != entry.model_id
                and existing_entry.filename.lower() == target_fname_lower
            ):
                raise ContractValidationError(
                    f"Model {entry.model_id!r} filename {entry.filename!r} collides with "
                    f"existing catalog model {existing_id!r} ({existing_entry.filename!r})."
                )
        self._catalog[entry.model_id] = entry
        if prev_entry is not None and (
            prev_entry.filename != entry.filename or prev_entry.sha256 != entry.sha256
        ):
            if prev_entry.filename != entry.filename:
                self._clear_verified_receipt(prev_entry.filename)
                self._clear_verified_receipt(entry.filename, keep_if_sha256=entry.sha256)
            else:
                self._clear_verified_receipt(entry.filename, keep_if_sha256=entry.sha256)
        return entry

    def get_entry(self, model_id: str) -> ModelCatalogEntry:
        """Retrieve a Track-B permitted catalog entry, rejecting blocked or non-opted-in models."""
        if not isinstance(model_id, str) or not model_id.strip():
            raise ContractValidationError("model_id must be a non-empty string.")
        validate_model_identifier(model_id)
        entry = self._catalog.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model_id {model_id!r}.")
        self._assert_entry_permitted(entry)
        return entry

    def list_models(
        self,
        *,
        tiers: Sequence[ModelLicenseTier] | None = None,
        task: ModelTask | None = None,
        include_unavailable_opt_in: bool = False,
    ) -> tuple[ModelCatalogEntry, ...]:
        """List catalog entries filtered by Track B policy, optional tiers, and task.

        Never returns ``NON_COMMERCIAL_EXCLUDED`` checkpoints.
        """
        permitted = self.allowed_tiers
        requested_tiers: frozenset[ModelLicenseTier] | None = (
            frozenset(tiers) if tiers is not None else None
        )
        if (
            requested_tiers is not None
            and ModelLicenseTier.NON_COMMERCIAL_EXCLUDED in requested_tiers
        ):
            raise LicenseComplianceError(
                "Cannot list NON_COMMERCIAL_EXCLUDED models as selectable Track B checkpoints; "
                "use audit_excluded_models() for read-only compliance inspection."
            )

        results: list[ModelCatalogEntry] = []
        for entry in self._catalog.values():
            tier = entry.weights_tier
            if tier is ModelLicenseTier.NON_COMMERCIAL_EXCLUDED:
                continue
            if not include_unavailable_opt_in and tier not in permitted:
                continue
            if requested_tiers is not None and tier not in requested_tiers:
                continue
            if task is not None and entry.task is not task:
                continue
            results.append(entry)
        return tuple(results)

    @staticmethod
    def audit_excluded_models() -> tuple[ModelCatalogEntry, ...]:
        """Return read-only audit records of all Track-B permanently excluded models."""
        return EXCLUDED_MODEL_AUDIT_CATALOG

    def checkpoint_path(self, model_id: str) -> Path:
        """Return the safe destination path inside ``models_dir`` for a permitted model."""
        entry = self.get_entry(model_id)
        _validate_safe_filename(entry.filename)
        dest = self._models_dir / entry.filename
        if dest.parent != self._models_dir:
            raise ContractValidationError(
                f"Resolved checkpoint path {dest} escapes models_dir {self._models_dir}."
            )
        return dest

    def is_installed(self, model_id: str) -> bool:
        """Return True if a permitted model checkpoint file exists on disk."""
        path = self.checkpoint_path(model_id)
        return path.is_file() and path.stat().st_size > 0

    def _quarantine_or_unlink(
        self,
        corrupt_path: Path,
        *,
        filename: str,
        actual_sha256: str | None,
        quarantine: bool,
    ) -> Path | None:
        if not corrupt_path.exists():
            return None
        if quarantine:
            self.quarantine_dir.mkdir(parents=True, exist_ok=True)
            tag = actual_sha256[:12] if actual_sha256 else "empty"
            q_name = f"{filename}.{tag}.{uuid.uuid4().hex[:8]}.corrupt"
            q_path = self.quarantine_dir / q_name
            os.replace(corrupt_path, q_path)
            return q_path
        corrupt_path.unlink(missing_ok=True)
        return None

    def _write_gpl_external_data_notice(
        self, entry: ModelCatalogEntry, model_path: Path
    ) -> Path | None:
        if entry.weights_tier is not ModelLicenseTier.GPL_EXTERNAL_DATA:
            return None
        notice_path = model_path.with_name(f"{model_path.name}.GPL-3.0-NOTICE.txt")
        tmp_notice = model_path.with_name(
            f".{notice_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        notice_text = (
            f"Model: {entry.display_name} ({entry.model_id})\n"
            f"Filename: {entry.filename}\n"
            f"SHA-256: {entry.sha256}\n\n"
            f"{entry.license_notice or GPL_EXTERNAL_DATA_NOTICE}\n"
        )
        try:
            with tmp_notice.open("wb") as fh:
                fh.write(notice_text.encode("utf-8"))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_notice, notice_path)
            return notice_path
        finally:
            tmp_notice.unlink(missing_ok=True)

    @staticmethod
    def _validate_download_url(
        url: str,
        *,
        model_id: str,
        allowed_schemes: frozenset[str],
        context: str = "download",
    ) -> urllib.parse.ParseResult:
        try:
            parsed = urllib.parse.urlparse(url)
            hostname = parsed.hostname
            _ = parsed.port
        except ValueError as err:
            raise ContractValidationError(
                f"Invalid {context} URL {url!r} for model {model_id!r}: {err}"
            ) from err
        scheme = parsed.scheme.lower()
        if scheme not in allowed_schemes:
            raise ContractValidationError(
                f"Unsupported or insecure {context} URL scheme {parsed.scheme!r} for model "
                f"{model_id!r}; only {sorted(allowed_schemes)} permitted "
                "(use install_from_file for local paths or pass allow_insecure_schemes=True)."
            )
        if scheme in {"http", "https"} and not (hostname and hostname.strip()):
            raise ContractValidationError(
                f"Invalid {context} URL {url!r} for model {model_id!r}: missing host/netloc."
            )
        return parsed

    @classmethod
    def _build_url_opener(
        cls,
        *,
        model_id: str,
        allowed_schemes: frozenset[str],
        allow_insecure_schemes: bool,
    ) -> urllib.request.OpenerDirector:
        validate_url = cls._validate_download_url

        class _StrictSchemeRedirectHandler(urllib.request.HTTPRedirectHandler):
            def _assert_redirect_target(self, req: urllib.request.Request, newurl: str) -> str:
                try:
                    raw_parsed = urllib.parse.urlsplit(newurl)
                except ValueError as err:
                    raise ContractValidationError(
                        f"Invalid redirect URL {newurl!r} for model {model_id!r}: {err}"
                    ) from err
                if raw_parsed.scheme:
                    validate_url(
                        newurl,
                        model_id=model_id,
                        allowed_schemes=allowed_schemes,
                        context="redirect",
                    )
                try:
                    resolved = urllib.parse.urljoin(req.full_url, newurl)
                except ValueError as err:
                    raise ContractValidationError(
                        f"Invalid redirect URL {newurl!r} for model {model_id!r}: {err}"
                    ) from err
                validate_url(
                    resolved,
                    model_id=model_id,
                    allowed_schemes=allowed_schemes,
                    context="redirect",
                )
                return resolved

            def redirect_request(
                self,
                req: urllib.request.Request,
                fp: IO[bytes],
                code: int,
                msg: str,
                headers: HTTPMessage,
                newurl: str,
            ) -> urllib.request.Request | None:
                resolved = self._assert_redirect_target(req, newurl)
                return super().redirect_request(req, fp, code, msg, headers, resolved)

            def http_error_302(
                self,
                req: urllib.request.Request,
                fp: IO[bytes],
                code: int,
                msg: str,
                headers: HTTPMessage,
            ) -> IO[bytes] | None:
                location = headers.get("location") or headers.get("uri")
                if isinstance(location, str) and location.strip():
                    self._assert_redirect_target(req, location.strip())
                return super().http_error_302(req, fp, code, msg, headers)

            http_error_301 = http_error_302
            http_error_303 = http_error_302
            http_error_307 = http_error_302
            http_error_308 = http_error_302

        opener = urllib.request.OpenerDirector()
        opener.add_handler(urllib.request.HTTPSHandler())
        if allow_insecure_schemes:
            opener.add_handler(urllib.request.HTTPHandler())
            opener.add_handler(urllib.request.FileHandler())
        opener.add_handler(_StrictSchemeRedirectHandler())
        opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
        opener.add_handler(urllib.request.HTTPErrorProcessor())
        return opener

    def _default_url_download(
        self,
        entry: ModelCatalogEntry,
        tmp_dest: Path,
        *,
        allow_insecure_schemes: bool = False,
        progress_callback: Callable[[int, int | None], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        url = entry.download_url
        if not url:
            raise CacheIntegrityError(
                f"No download_url configured for model {entry.model_id!r}; pass source_path or "
                "a custom downloader callable."
            )
        allowed_schemes = (
            frozenset({"https", "http", "file"}) if allow_insecure_schemes else frozenset({"https"})
        )
        self._validate_download_url(
            url,
            model_id=entry.model_id,
            allowed_schemes=allowed_schemes,
            context="download",
        )
        if cancel_check is not None and cancel_check():
            raise ModelDownloadCancelledError(
                f"Download cancelled for model {entry.model_id!r} before transfer started."
            )
        req = urllib.request.Request(
            url,
            headers={"User-Agent": f"MashupStudio/{__version__}"},
        )
        opener = self._build_url_opener(
            model_id=entry.model_id,
            allowed_schemes=allowed_schemes,
            allow_insecure_schemes=allow_insecure_schemes,
        )
        try:
            with opener.open(req, timeout=30.0) as response, tmp_dest.open("wb") as fh:
                raw_len = response.headers.get("Content-Length") if response.headers else None
                total_bytes: int | None = None
                if raw_len is not None:
                    with contextlib.suppress(ValueError):
                        parsed_len = int(raw_len)
                        if parsed_len > 0:
                            total_bytes = parsed_len
                downloaded = 0
                while True:
                    if cancel_check is not None and cancel_check():
                        raise ModelDownloadCancelledError(
                            f"Download cancelled for model {entry.model_id!r} "
                            f"at {downloaded} bytes."
                        )
                    chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_callback is not None:
                        progress_callback(downloaded, total_bytes)
        except MashupStudioError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise MashupStudioError(
                f"Failed to download model {entry.model_id!r} from {url}: {err}"
            ) from err

    @staticmethod
    def _infer_task_from_filename(filename: str) -> ModelTask:
        """Infer the default :class:`ModelTask` from a local ONNX checkpoint filename."""
        lower = filename.lower()
        if "kara" in lower:
            return ModelTask.KARAOKE_LEAD_BACKING
        if "dereverb" in lower or "deecho" in lower or "reverb" in lower:
            return ModelTask.DEREVERB
        if "beat_this" in lower or "beat-this" in lower or "beatthis" in lower:
            return ModelTask.BEAT_TRACKING
        if "6stem" in lower or "6_stem" in lower or "6-stem" in lower:
            return ModelTask.MULTI_STEM_6
        if "4stem" in lower or "4_stem" in lower or "4-stem" in lower:
            return ModelTask.MULTI_STEM_4
        if "inst" in lower and "vocal" not in lower:
            return ModelTask.INSTRUMENTAL_SEPARATION
        return ModelTask.VOCAL_SEPARATION

    @staticmethod
    def _infer_custom_onnx_license_policy(
        filename: str,
        resolved_id: str,
    ) -> tuple[ModelLicenseTier | None, str | None, str | None]:
        """Detect required Track-B tier/attribution/notice from catalog or known model names."""
        stem_lower = Path(filename).stem.lower()
        combined = f"{resolved_id.lower()} {filename.lower()}"
        combined_norm = re.sub(r"[^a-z0-9]+", "_", combined)

        # 1. Exact stem match against BUILTIN_MODEL_CATALOG (e.g. .ckpt/.pth converted to .onnx)
        for builtin in BUILTIN_MODEL_CATALOG:
            if Path(builtin.filename).stem.lower() == stem_lower:
                return (builtin.weights_tier, builtin.attribution, builtin.license_notice)

        # 2. Known GPL external-data models (anvuew dereverb)
        if "anvuew" in combined_norm:
            return (
                ModelLicenseTier.GPL_EXTERNAL_DATA,
                "anvuew (GPL-3.0 external weights)",
                GPL_EXTERNAL_DATA_NOTICE,
            )

        # 3. Known UNSTATED_VERIFY models (ZFTurbo MSST SCNet / SC-Former / ViperX BS-RoFormer)
        if any(
            token in combined_norm
            for token in (
                "zfturbo",
                "viperx",
                "scnet_xl",
                "scformer",
                "sc_former",
                "bs_roformer",
            )
        ):
            return (
                ModelLicenseTier.UNSTATED_VERIFY,
                "ZFTurbo / MSST (MIT-inherited/unstated weights)",
                UNSTATED_COMMERCIAL_VERIFY_NOTICE,
            )

        # 4. Known UVR checkpoints requiring mandatory attribution
        if re.search(r"(?<![a-z0-9])uvr(?![a-z0-9])", combined) is not None or any(
            token in combined_norm
            for token in (
                "mdxnet_kara",
                "mdx_net_kara",
                "mdxnet_inst_hq",
                "mdx_net_inst_hq",
                "deecho_dereverb",
            )
        ):
            return (
                ModelLicenseTier.MIT_ATTRIBUTION,
                UVR_MANDATORY_CREDIT,
                f"Required visible attribution: {UVR_MANDATORY_CREDIT}",
            )

        # 5. CPJKU/beat_this training-data note
        if "beat_this" in combined_norm:
            return (
                ModelLicenseTier.MIT,
                "CPJKU/beat_this (ISMIR 2024, Foscarin et al.)",
                BEAT_THIS_TRAINING_DATA_NOTE,
            )

        return (None, None, None)

    @staticmethod
    def _fsync_and_stat_path(path: Path) -> os.stat_result:
        with path.open("r+b") as fh:
            os.fsync(fh.fileno())
            return os.fstat(fh.fileno())

    @staticmethod
    def _fsync_hash_and_stat_path(
        path: Path,
        *,
        chunk_bytes: int = _HASH_CHUNK_BYTES,
    ) -> tuple[str, os.stat_result]:
        """Fsync, stream-hash SHA-256, and ``os.fstat`` on one writable ``r+b`` descriptor."""
        if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
            raise ContractValidationError(
                f"chunk_bytes must be a positive int, got {chunk_bytes!r}."
            )
        hasher = hashlib.sha256()
        try:
            with path.open("r+b") as fh:
                os.fsync(fh.fileno())
                while True:
                    block = fh.read(chunk_bytes)
                    if not block:
                        break
                    hasher.update(block)
                stat_result = os.fstat(fh.fileno())
        except OSError as err:
            raise CacheIntegrityError(
                f"Failed to fsync/read checkpoint file {path}: {err}"
            ) from err
        return validate_sha256(hasher.hexdigest(), field_name="sha256"), stat_result

    @staticmethod
    def _fsync_path(path: Path) -> None:
        ModelManager._fsync_and_stat_path(path)

    def install_custom_onnx(
        self,
        source_path: Path | str,
        *,
        model_id: str | None = None,
        display_name: str | None = None,
        task: ModelTask | None = None,
        output_stems: Sequence[StemKind] | None = None,
        code_license: str = "MIT",
        weights_tier: ModelLicenseTier | None = None,
        attribution: str | None = None,
        overwrite: bool = True,
        persist: bool = True,
    ) -> InstalledModel:
        """Register and verify a user-supplied local ``.onnx`` checkpoint under Track B."""
        src = Path(source_path)
        if not src.is_file():
            raise CacheIntegrityError(f"Local ONNX checkpoint does not exist: {src}")
        if src.suffix.lower() != ".onnx":
            raise ContractValidationError(
                f"Custom ONNX installation requires a '.onnx' file, got {src.name!r}."
            )
        if src.stat().st_size <= 0:
            raise CacheIntegrityError(f"Local ONNX checkpoint {src} is empty (0 bytes).")

        safe_filename = re.sub(r"[^A-Za-z0-9._-]+", "_", src.name).strip("._") or "custom.onnx"
        if not safe_filename.lower().endswith(".onnx"):
            safe_filename = f"{safe_filename}.onnx"
        _validate_safe_filename(safe_filename)

        if model_id is None:
            stem_slug = re.sub(r"[^a-z0-9]+", "-", src.stem.lower()).strip("-") or "custom"
            resolved_id = f"custom-{stem_slug}"
        else:
            resolved_id = model_id.strip()

        validate_model_identifier(resolved_id, safe_filename)

        builtin_ids = {entry.model_id for entry in BUILTIN_MODEL_CATALOG}
        if resolved_id in builtin_ids:
            raise ContractValidationError(
                f"Cannot override built-in catalog model_id {resolved_id!r} via "
                "install_custom_onnx; use a distinct custom model_id."
            )

        unloaded_ids = {str(raw.get("model_id", "")) for raw in self._unloaded_custom_entries}
        if not overwrite and (resolved_id in self._catalog or resolved_id in unloaded_ids):
            raise ContractValidationError(f"Model {resolved_id!r} is already registered.")

        # Enforce mandatory attribution / opt-in tiers for recognized UVR, GPL external-data,
        # and unstated-verify checkpoints so Track-B gates can never be bypassed silently.
        policy_tier, policy_attr, policy_notice = self._infer_custom_onnx_license_policy(
            src.name, resolved_id
        )
        if policy_tier is ModelLicenseTier.GPL_EXTERNAL_DATA:
            if weights_tier is not None and weights_tier is not ModelLicenseTier.GPL_EXTERNAL_DATA:
                raise LicenseComplianceError(
                    f"Checkpoint {src.name!r} requires weights_tier=GPL_EXTERNAL_DATA "
                    "and cannot be downgraded."
                )
            resolved_tier = ModelLicenseTier.GPL_EXTERNAL_DATA
        elif policy_tier is ModelLicenseTier.UNSTATED_VERIFY:
            if weights_tier is not None and weights_tier is not ModelLicenseTier.UNSTATED_VERIFY:
                raise LicenseComplianceError(
                    f"Checkpoint {src.name!r} requires weights_tier=UNSTATED_VERIFY "
                    "and cannot be downgraded."
                )
            resolved_tier = ModelLicenseTier.UNSTATED_VERIFY
        elif policy_tier is ModelLicenseTier.MIT_ATTRIBUTION:
            if weights_tier is ModelLicenseTier.MIT:
                raise LicenseComplianceError(
                    f"UVR checkpoint {src.name!r} requires weights_tier=MIT_ATTRIBUTION "
                    "and cannot be downgraded to MIT."
                )
            resolved_tier = (
                ModelLicenseTier.MIT_ATTRIBUTION if weights_tier is None else weights_tier
            )
        else:
            resolved_tier = ModelLicenseTier.MIT if weights_tier is None else weights_tier

        if policy_tier is ModelLicenseTier.MIT_ATTRIBUTION:
            if attribution is not None and UVR_MANDATORY_CREDIT not in attribution:
                raise LicenseComplianceError(
                    f"UVR checkpoint {src.name!r} requires mandatory credit "
                    f'"{UVR_MANDATORY_CREDIT}".'
                )
            resolved_attribution: str | None = (
                attribution if attribution is not None else UVR_MANDATORY_CREDIT
            )
        elif attribution is not None:
            resolved_attribution = attribution
        elif policy_attr is not None:
            resolved_attribution = policy_attr
        elif resolved_tier is ModelLicenseTier.MIT_ATTRIBUTION:
            resolved_attribution = UVR_MANDATORY_CREDIT
        else:
            resolved_attribution = "Local User ONNX Checkpoint"

        # Prevent custom ONNX checkpoints from colliding on disk with any other catalog entry's
        # filename (e.g. a built-in placeholder entry with the same basename), which would cause
        # verify_all_installed() to flag/quarantine the user's real model!
        colliding_filenames = {
            e.filename.lower() for mid, e in self._catalog.items() if mid != resolved_id
        } | {
            str(raw_entry.get("filename", "")).lower()
            for raw_entry in self._unloaded_custom_entries
            if str(raw_entry.get("model_id", "")) != resolved_id and raw_entry.get("filename")
        }
        stored_filename = safe_filename
        if stored_filename.lower() in colliding_filenames:
            id_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved_id).strip("._") or "custom"
            stored_filename = f"{id_prefix}__{safe_filename}"
            suffix_idx = 2
            while stored_filename.lower() in colliding_filenames:
                stored_filename = f"{id_prefix}_{suffix_idx}__{safe_filename}"
                suffix_idx += 1
            _validate_safe_filename(stored_filename)

        resolved_task = self._infer_task_from_filename(src.name) if task is None else task

        if output_stems is None:
            if resolved_task is ModelTask.MULTI_STEM_6:
                resolved_stems: tuple[StemKind, ...] = (
                    StemKind.VOCALS,
                    StemKind.DRUMS,
                    StemKind.BASS,
                    StemKind.OTHER,
                    StemKind.GUITAR,
                    StemKind.KEYS,
                )
            elif resolved_task is ModelTask.MULTI_STEM_4:
                resolved_stems = (
                    StemKind.VOCALS,
                    StemKind.DRUMS,
                    StemKind.BASS,
                    StemKind.OTHER,
                )
            elif resolved_task is ModelTask.KARAOKE_LEAD_BACKING:
                resolved_stems = (StemKind.LEAD_VOCALS, StemKind.BACKING_VOCALS)
            elif resolved_task is ModelTask.DEREVERB:
                resolved_stems = (StemKind.LEAD_VOCALS,)
            elif resolved_task is ModelTask.INSTRUMENTAL_SEPARATION:
                resolved_stems = (StemKind.INSTRUMENTAL, StemKind.VOCALS)
            elif resolved_task is ModelTask.BEAT_TRACKING:
                resolved_stems = ()
            else:
                resolved_stems = (StemKind.VOCALS, StemKind.INSTRUMENTAL)
        else:
            resolved_stems = tuple(output_stems)

        # Validate Track-B compliance BEFORE staging any bytes on disk (using placeholder digest)
        preflight_ref = ModelCheckpointRef(
            model_id=resolved_id,
            filename=stored_filename,
            sha256=_placeholder_sha256(f"preflight:{resolved_id}"),
            code_license=code_license,
            weights_tier=resolved_tier,
            attribution=resolved_attribution,
        )
        preflight_entry = ModelCatalogEntry(
            checkpoint=preflight_ref,
            display_name=display_name or f"{src.stem} (Local ONNX)",
            family="custom_onnx",
            task=resolved_task,
            output_stems=resolved_stems,
            compliance_note="User-installed local ONNX checkpoint verified by SHA-256.",
            license_notice=policy_notice,
        )
        self._assert_entry_permitted(preflight_entry)

        # Copy and stream-hash into a staged temp file in a single pass (zero TOCTOU)
        self._models_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self._models_dir / stored_filename
        if dest_path.parent != self._models_dir:
            raise ContractValidationError(
                f"Resolved checkpoint path {dest_path} escapes models_dir {self._models_dir}."
            )
        tmp_path = self._models_dir / f".{stored_filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        prev_entry = self._catalog.get(resolved_id)
        prev_unloaded = list(self._unloaded_custom_entries)
        written_notice: Path | None = None
        dest_existed_before = dest_path.is_file()
        try:
            hasher = hashlib.sha256()
            copied_bytes = 0
            with src.open("rb") as in_fh, tmp_path.open("wb") as out_fh:
                while True:
                    block = in_fh.read(_HASH_CHUNK_BYTES)
                    if not block:
                        break
                    out_fh.write(block)
                    hasher.update(block)
                    copied_bytes += len(block)
                out_fh.flush()
                os.fsync(out_fh.fileno())
                staged_stat = os.fstat(out_fh.fileno())

            if copied_bytes <= 0:
                raise CacheIntegrityError(f"Local ONNX checkpoint {src} is empty (0 bytes).")

            digest = validate_sha256(hasher.hexdigest(), field_name="sha256")
            checkpoint = ModelCheckpointRef(
                model_id=resolved_id,
                filename=stored_filename,
                sha256=digest,
                code_license=code_license,
                weights_tier=resolved_tier,
                attribution=resolved_attribution,
            )
            entry = ModelCatalogEntry(
                checkpoint=checkpoint,
                display_name=display_name or f"{src.stem} (Local ONNX)",
                family="custom_onnx",
                task=resolved_task,
                output_stems=resolved_stems,
                compliance_note="User-installed local ONNX checkpoint verified by SHA-256.",
                license_notice=policy_notice,
                approx_size_mb=max(0.01, round(copied_bytes / (1024.0 * 1024.0), 2)),
            )

            # Write GPL external-data notice BEFORE publishing the checkpoint
            written_notice = self._write_gpl_external_data_notice(entry, dest_path)
            os.replace(tmp_path, dest_path)

            # Commit catalog mutation ONLY after atomic file publication succeeds
            self.register_model(entry, overwrite=overwrite)
            if overwrite:
                self._unloaded_custom_entries = [
                    raw
                    for raw in self._unloaded_custom_entries
                    if str(raw.get("model_id", "")) != resolved_id
                ]
            superseded_filenames: set[str] = set()
            if prev_entry is not None and prev_entry.filename != entry.filename:
                superseded_filenames.add(prev_entry.filename)
            if overwrite:
                for raw in prev_unloaded:
                    if str(raw.get("model_id", "")) == resolved_id:
                        old_raw_fname = raw.get("filename")
                        if isinstance(old_raw_fname, str) and old_raw_fname != entry.filename:
                            superseded_filenames.add(old_raw_fname)
            for old_filename in superseded_filenames:
                self._clear_verified_receipt(old_filename)
                old_fname_lower = old_filename.lower()
                still_referenced = any(
                    e.filename.lower() == old_fname_lower for e in self._catalog.values()
                ) or any(
                    str(raw.get("filename", "")).lower() == old_fname_lower
                    for raw in self._unloaded_custom_entries
                )
                if not still_referenced:
                    old_path = self._models_dir / old_filename
                    if old_path.parent == self._models_dir and old_path.suffix.lower() == ".onnx":
                        with contextlib.suppress(OSError):
                            old_path.unlink(missing_ok=True)
            if persist:
                self._save_persisted_custom_models()
            self._record_verified_receipt(entry, dest_path, stat_result=staged_stat)
            return InstalledModel(
                entry=entry,
                path=dest_path,
                sha256=digest,
                size_bytes=copied_bytes,
                required_credit=entry.attribution,
                verified=True,
            )
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            if written_notice is not None and not dest_existed_before and not dest_path.is_file():
                written_notice.unlink(missing_ok=True)
            if prev_entry is None:
                self._catalog.pop(resolved_id, None)
            else:
                self._catalog[resolved_id] = prev_entry
            self._unloaded_custom_entries = prev_unloaded
            raise

    def install_from_file(
        self,
        model_id: str,
        source_path: Path | str,
        *,
        overwrite: bool = False,
        quarantine_corrupted: bool = False,
    ) -> InstalledModel:
        """Atomically copy and SHA-256-verify a local checkpoint into ``models_dir``."""
        src = Path(source_path)
        if not src.is_file():
            raise CacheIntegrityError(f"Source checkpoint file does not exist: {src}")

        def _copy_local(_entry: ModelCatalogEntry, tmp_dest: Path) -> None:
            with src.open("rb") as in_fh, tmp_dest.open("wb") as out_fh:
                shutil.copyfileobj(in_fh, out_fh, length=_HASH_CHUNK_BYTES)

        return self.download_model(
            model_id,
            downloader=_copy_local,
            overwrite=overwrite,
            quarantine_corrupted=quarantine_corrupted,
        )

    def download_model(
        self,
        model_id: str,
        *,
        downloader: ModelDownloader | None = None,
        source_path: Path | str | None = None,
        overwrite: bool = False,
        quarantine_corrupted: bool = False,
        allow_insecure_schemes: bool | None = None,
        progress_callback: Callable[[int, int | None], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> InstalledModel:
        """Atomically download/install a Track-B checkpoint with streaming SHA-256 verification."""
        if downloader is not None and source_path is not None:
            raise ContractValidationError("Specify at most one of downloader or source_path.")
        if source_path is not None:
            return self.install_from_file(
                model_id,
                source_path,
                overwrite=overwrite,
                quarantine_corrupted=quarantine_corrupted,
            )

        entry = self.get_entry(model_id)
        dest_path = self.checkpoint_path(model_id)
        self._models_dir.mkdir(parents=True, exist_ok=True)

        if not overwrite and dest_path.is_file():
            existing_digest, existing_stat = _compute_streaming_sha256_with_stat(dest_path)
            if existing_stat.st_size > 0:
                if existing_digest == entry.sha256:
                    self._write_gpl_external_data_notice(entry, dest_path)
                    self._record_verified_receipt(entry, dest_path, stat_result=existing_stat)
                    return InstalledModel(
                        entry=entry,
                        path=dest_path,
                        sha256=existing_digest,
                        size_bytes=int(existing_stat.st_size),
                        required_credit=entry.attribution,
                        verified=True,
                    )
                self._clear_verified_receipt(entry.filename)
                self._quarantine_or_unlink(
                    dest_path,
                    filename=entry.filename,
                    actual_sha256=existing_digest,
                    quarantine=quarantine_corrupted,
                )
            else:
                self._clear_verified_receipt(entry.filename)
                self._quarantine_or_unlink(
                    dest_path,
                    filename=entry.filename,
                    actual_sha256=None,
                    quarantine=quarantine_corrupted,
                )

        tmp_path = self._models_dir / f".{entry.filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        insecure_ok = (
            self._allow_insecure_schemes
            if allow_insecure_schemes is None
            else bool(allow_insecure_schemes)
        )
        fetch: ModelDownloader = (
            (
                lambda e, dst: self._default_url_download(
                    e,
                    dst,
                    allow_insecure_schemes=insecure_ok,
                    progress_callback=progress_callback,
                    cancel_check=cancel_check,
                )
            )
            if downloader is None
            else downloader
        )

        dest_existed_before = dest_path.is_file()
        written_notice: Path | None = None
        try:
            fetch(entry, tmp_path)
            if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
                self._quarantine_or_unlink(
                    tmp_path,
                    filename=entry.filename,
                    actual_sha256=None,
                    quarantine=quarantine_corrupted,
                )
                raise CacheIntegrityError(
                    f"Downloaded checkpoint for {entry.model_id!r} is missing or empty (0 bytes)."
                )

            # Fsync, stream-hash SHA-256, and fstat from one writable "r+b" descriptor
            # before os.replace (Windows-safe FlushFileBuffers + exact inode receipt).
            actual_digest, staged_stat = self._fsync_hash_and_stat_path(tmp_path)
            if staged_stat.st_size == 0:
                self._quarantine_or_unlink(
                    tmp_path,
                    filename=entry.filename,
                    actual_sha256=None,
                    quarantine=quarantine_corrupted,
                )
                raise CacheIntegrityError(
                    f"Downloaded checkpoint for {entry.model_id!r} is missing or empty (0 bytes)."
                )
            if actual_digest != entry.sha256:
                q_path = self._quarantine_or_unlink(
                    tmp_path,
                    filename=entry.filename,
                    actual_sha256=actual_digest,
                    quarantine=quarantine_corrupted,
                )
                detail = (
                    f" Quarantined to {q_path}." if q_path is not None else " Temp file removed."
                )
                raise CacheIntegrityError(
                    f"SHA-256 mismatch while installing {entry.model_id!r}: "
                    f"expected {entry.sha256}, got {actual_digest}.{detail}"
                )

            # Publish required GPL-3.0 notice BEFORE atomically publishing dest_path.
            written_notice = self._write_gpl_external_data_notice(entry, dest_path)
            os.replace(tmp_path, dest_path)
            size_bytes = int(staged_stat.st_size)
            self._record_verified_receipt(entry, dest_path, stat_result=staged_stat)
            return InstalledModel(
                entry=entry,
                path=dest_path,
                sha256=actual_digest,
                size_bytes=size_bytes,
                required_credit=entry.attribution,
                verified=True,
            )
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            if written_notice is not None and not dest_existed_before and not dest_path.is_file():
                written_notice.unlink(missing_ok=True)
            raise

    def verify_installed(
        self,
        model_id: str,
        *,
        remove_corrupted: bool = True,
        quarantine_corrupted: bool = False,
    ) -> Path:
        """Verify an installed model checkpoint's streaming SHA-256 digest on disk."""
        entry = self.get_entry(model_id)
        dest_path = self.checkpoint_path(model_id)
        if not dest_path.is_file():
            self._clear_verified_receipt(entry.filename)
            raise CacheIntegrityError(
                f"Model {entry.model_id!r} is not installed at expected path {dest_path}."
            )

        actual_digest, verified_stat = _compute_streaming_sha256_with_stat(dest_path)
        if verified_stat.st_size == 0:
            self._clear_verified_receipt(entry.filename)
            if remove_corrupted or quarantine_corrupted:
                self._quarantine_or_unlink(
                    dest_path,
                    filename=entry.filename,
                    actual_sha256=None,
                    quarantine=quarantine_corrupted,
                )
            raise CacheIntegrityError(
                f"Installed checkpoint {dest_path} for {entry.model_id!r} is empty (0 bytes)."
            )

        if actual_digest != entry.sha256:
            self._clear_verified_receipt(entry.filename)
            q_path: Path | None = None
            if remove_corrupted or quarantine_corrupted:
                q_path = self._quarantine_or_unlink(
                    dest_path,
                    filename=entry.filename,
                    actual_sha256=actual_digest,
                    quarantine=quarantine_corrupted,
                )
            extra = (
                f" Quarantined to {q_path}."
                if q_path is not None
                else (" Corrupted file removed." if remove_corrupted else "")
            )
            raise CacheIntegrityError(
                f"SHA-256 mismatch for installed model {entry.model_id!r} ({dest_path}): "
                f"expected {entry.sha256}, got {actual_digest}.{extra}"
            )
        self._record_verified_receipt(entry, dest_path, stat_result=verified_stat)
        return dest_path

    def verify_all_installed(
        self,
        *,
        remove_corrupted: bool = False,
        quarantine_corrupted: bool = False,
    ) -> dict[str, ModelVerificationResult]:
        """Audit integrity of every permitted catalog model currently present in ``models_dir``."""
        results: dict[str, ModelVerificationResult] = {}
        for entry in self.list_models():
            dest_path = self._models_dir / entry.filename
            if not dest_path.is_file():
                self._clear_verified_receipt(entry.filename)
                continue

            actual, verified_stat = _compute_streaming_sha256_with_stat(dest_path)
            if verified_stat.st_size == 0:
                self._clear_verified_receipt(entry.filename)
                q_path = (
                    self._quarantine_or_unlink(
                        dest_path,
                        filename=entry.filename,
                        actual_sha256=None,
                        quarantine=quarantine_corrupted,
                    )
                    if (remove_corrupted or quarantine_corrupted)
                    else None
                )
                results[entry.model_id] = ModelVerificationResult(
                    model_id=entry.model_id,
                    path=dest_path,
                    installed=True,
                    verified=False,
                    expected_sha256=entry.sha256,
                    actual_sha256=None,
                    error="Checkpoint file is empty (0 bytes).",
                    quarantined_path=q_path,
                )
                continue

            if actual == entry.sha256:
                self._record_verified_receipt(entry, dest_path, stat_result=verified_stat)
                results[entry.model_id] = ModelVerificationResult(
                    model_id=entry.model_id,
                    path=dest_path,
                    installed=True,
                    verified=True,
                    expected_sha256=entry.sha256,
                    actual_sha256=actual,
                )
            else:
                self._clear_verified_receipt(entry.filename)
                q_path = (
                    self._quarantine_or_unlink(
                        dest_path,
                        filename=entry.filename,
                        actual_sha256=actual,
                        quarantine=quarantine_corrupted,
                    )
                    if (remove_corrupted or quarantine_corrupted)
                    else None
                )
                results[entry.model_id] = ModelVerificationResult(
                    model_id=entry.model_id,
                    path=dest_path,
                    installed=True,
                    verified=False,
                    expected_sha256=entry.sha256,
                    actual_sha256=actual,
                    error=f"SHA-256 mismatch: expected {entry.sha256}, got {actual}.",
                    quarantined_path=q_path,
                )
        return results

    def activate_model(
        self,
        model_id: str,
        *,
        remove_corrupted: bool = True,
        quarantine_corrupted: bool = False,
    ) -> InstalledModel:
        """Enforce Track B compliance and SHA-256 integrity before activating a model."""
        entry = self.get_entry(model_id)
        verified_path = self.verify_installed(
            model_id,
            remove_corrupted=remove_corrupted,
            quarantine_corrupted=quarantine_corrupted,
        )
        return InstalledModel(
            entry=entry,
            path=verified_path,
            sha256=entry.sha256,
            size_bytes=verified_path.stat().st_size,
            required_credit=entry.attribution,
            verified=True,
        )

    def _select_credit_entries(
        self,
        model_ids: Sequence[str] | None,
        *,
        installed_only: bool,
    ) -> tuple[ModelCatalogEntry, ...]:
        if model_ids is not None:
            selected = [self.get_entry(mid) for mid in model_ids]
        else:
            selected = list(self.list_models())
        if installed_only:
            selected = [e for e in selected if (self._models_dir / e.filename).is_file()]
        return tuple(selected)

    def required_credits(
        self,
        model_ids: Sequence[str] | None = None,
        *,
        installed_only: bool = False,
    ) -> tuple[str, ...]:
        """Return deduplicated visible attribution credits required for selected models."""
        entries = self._select_credit_entries(model_ids, installed_only=installed_only)
        credits: list[str] = []
        seen: set[str] = set()
        for entry in entries:
            credit = entry.attribution
            if credit is None or not credit.strip():
                continue
            normalized = credit.strip()
            if normalized not in seen:
                seen.add(normalized)
                credits.append(normalized)
        return tuple(credits)

    def format_credits_notice(
        self,
        model_ids: Sequence[str] | None = None,
        *,
        installed_only: bool = False,
    ) -> str:
        """Format visible in-app model attribution and licensing compliance notices."""
        entries = self._select_credit_entries(model_ids, installed_only=installed_only)
        if not entries:
            return "No active neural model checkpoints requiring attribution."

        lines: list[str] = ["Model Checkpoints Attribution & Licensing Notices (Track B):"]
        seen_credits: set[str] = set()
        for entry in entries:
            if entry.attribution and entry.attribution not in seen_credits:
                seen_credits.add(entry.attribution)
                tier_tag = (
                    "MANDATORY CREDIT"
                    if entry.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
                    else entry.weights_tier.value.upper()
                )
                lines.append(f"- [{tier_tag}] {entry.attribution}")

        seen_notices: set[str] = set()
        for entry in entries:
            notice = entry.license_notice
            if notice and notice not in seen_notices:
                if entry.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION:
                    continue
                seen_notices.add(notice)
                lines.append(f"  Note ({entry.model_id}): {notice}")

        return "\n".join(lines)


__all__ = [
    "BEAT_THIS_TRAINING_DATA_NOTE",
    "BUILTIN_MODEL_CATALOG",
    "DEFAULT_ALLOWED_TIERS",
    "EXCLUDED_MODEL_AUDIT_CATALOG",
    "GPL_EXTERNAL_DATA_NOTICE",
    "RECOMMENDED_PACK_MODEL_IDS",
    "TRACK_B_EXCLUDED_MODEL_FAMILIES",
    "UNSTATED_COMMERCIAL_VERIFY_NOTICE",
    "UVR_MANDATORY_CREDIT",
    "InstalledModel",
    "ModelCatalogEntry",
    "ModelDownloadCancelledError",
    "ModelDownloader",
    "ModelInferenceProfile",
    "ModelManager",
    "ModelTask",
    "ModelVerificationResult",
    "compute_streaming_sha256",
    "validate_model_identifier",
    "validate_track_b_model",
]
