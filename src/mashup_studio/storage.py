"""Portable platformdirs-backed SQLite persistence for per-track MIR analysis records.

Stores lossless BeatGrid, PhraseSegment, KeyAnalysis, and SourceTrackRef metadata in
``AppDirectoryLayout.analysis_db_path`` (``user_data_dir/track_analysis.sqlite3``)
using SQLite WAL mode, explicit schema versioning, and parameterized queries.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

if TYPE_CHECKING:
    from collections.abc import Generator

from mashup_studio.app import PlatformDirectoryProvider
from mashup_studio.contracts import (
    MAX_BPM,
    MIN_BPM,
    BeatGrid,
    BeatMarker,
    BpmRangePreset,
    CacheIntegrityError,
    CamelotKey,
    ContractValidationError,
    DirectoryProvider,
    KeyAnalysis,
    KeyCandidate,
    KeyProfile,
    MusicalMode,
    PhraseLabel,
    PhraseSegment,
    SourceTrackRef,
    validate_sha256,
)
from mashup_studio.mir_harmony import parse_musical_key

STORAGE_SCHEMA_VERSION: Final[int] = 2


class _UnsetType:
    """Sentinel type distinguishing omitted keyword arguments from explicit None."""


_UNSET: Final[_UnsetType] = _UnsetType()


@dataclass(frozen=True, slots=True)
class TrackAnalysisRecord:
    """Persisted track analysis snapshot paired with UTC audit timestamps."""

    track: SourceTrackRef
    created_at_utc: str
    updated_at_utc: str

    @property
    def audio_sha256(self) -> str:
        return self.track.audio_sha256

    @property
    def beat_grid(self) -> BeatGrid | None:
        return self.track.beat_grid

    @property
    def phrases(self) -> tuple[PhraseSegment, ...]:
        return self.track.phrases

    @property
    def key_analysis(self) -> KeyAnalysis | None:
        return self.track.key_analysis


# ---------------------------------------------------------------------------
# Strict JSON Serialization / Deserialization for Frozen Contract Types
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _as_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise CacheIntegrityError(f"{field_name} must be str, got {type(value).__name__}.")
    return value


def _as_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise CacheIntegrityError(f"{field_name} must be bool, got {type(value).__name__}.")
    return value


def _as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CacheIntegrityError(f"{field_name} must be int, got {type(value).__name__}.")
    return value


def _as_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CacheIntegrityError(f"{field_name} must be float, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise CacheIntegrityError(f"{field_name} must be finite, got {value!r}.")
    return result


def _as_lufs(value: object, field_name: str) -> float:
    if value is None:
        return -math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CacheIntegrityError(f"{field_name} must be float, got {type(value).__name__}.")
    result = float(value)
    if result == -math.inf:
        return result
    if not math.isfinite(result):
        raise CacheIntegrityError(f"{field_name} must be finite or -inf, got {value!r}.")
    return result


def _as_mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CacheIntegrityError(f"{field_name} must be an object, got {type(value).__name__}.")
    return value


def _as_mapping_list(value: object, field_name: str) -> list[Mapping[str, object]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise CacheIntegrityError(f"{field_name} must be a list, got {type(value).__name__}.")
    return [_as_mapping(item, f"{field_name}[{idx}]") for idx, item in enumerate(value)]


def _dumps_strict(payload: object) -> str:
    try:
        return json.dumps(payload, allow_nan=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError) as err:
        raise CacheIntegrityError(f"Failed to serialize track analysis JSON: {err}") from err


def _loads_strict(raw: str, field_name: str) -> object:
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError) as err:
        raise CacheIntegrityError(f"Corrupted JSON in {field_name}: {err}") from err


def _serialize_beat_grid(grid: BeatGrid) -> str:
    payload: dict[str, object] = {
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
                "time_seconds": beat.time_seconds,
                "sample_frame": beat.sample_frame,
                "beat_in_bar": beat.beat_in_bar,
                "bar_index": beat.bar_index,
                "is_downbeat": beat.is_downbeat,
                "confidence": beat.confidence,
            }
            for beat in grid.beats
        ],
    }
    return _dumps_strict(payload)


def _deserialize_beat_grid(raw: str) -> BeatGrid:
    data = _as_mapping(_loads_strict(raw, "beat_grid_json"), "beat_grid_json")
    try:
        beats = tuple(
            BeatMarker(
                time_seconds=_as_float(item["time_seconds"], "time_seconds"),
                sample_frame=_as_int(item["sample_frame"], "sample_frame"),
                beat_in_bar=_as_int(item["beat_in_bar"], "beat_in_bar"),
                bar_index=_as_int(item["bar_index"], "bar_index"),
                is_downbeat=_as_bool(item["is_downbeat"], "is_downbeat"),
                confidence=_as_float(item["confidence"], "confidence"),
            )
            for item in _as_mapping_list(data["beats"], "beats")
        )
        return BeatGrid(
            sample_rate_hz=_as_int(data["sample_rate_hz"], "sample_rate_hz"),
            total_frames=_as_int(data["total_frames"], "total_frames"),
            nominal_bpm=_as_float(data["nominal_bpm"], "nominal_bpm"),
            beats=beats,
            beats_per_bar=_as_int(data["beats_per_bar"], "beats_per_bar"),
            first_downbeat_frame=_as_int(data["first_downbeat_frame"], "first_downbeat_frame"),
            slip_offset_frames=_as_int(data["slip_offset_frames"], "slip_offset_frames"),
            range_preset=BpmRangePreset(_as_str(data["range_preset"], "range_preset")),
            is_variable_tempo=_as_bool(data["is_variable_tempo"], "is_variable_tempo"),
        )
    except (KeyError, ValueError, ContractValidationError) as err:
        raise CacheIntegrityError(f"Invalid stored BeatGrid payload: {err}") from err


def _serialize_phrases(phrases: Sequence[PhraseSegment]) -> str:
    payload: list[dict[str, object]] = [
        {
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
        for phrase in phrases
    ]
    return _dumps_strict(payload)


def _deserialize_phrases(raw: str) -> tuple[PhraseSegment, ...]:
    items = _as_mapping_list(_loads_strict(raw, "phrases_json"), "phrases_json")
    try:
        return tuple(
            PhraseSegment(
                label=PhraseLabel(_as_str(item["label"], "label")),
                start_seconds=_as_float(item["start_seconds"], "start_seconds"),
                end_seconds=_as_float(item["end_seconds"], "end_seconds"),
                start_frame=_as_int(item["start_frame"], "start_frame"),
                end_frame=_as_int(item["end_frame"], "end_frame"),
                start_bar=_as_int(item["start_bar"], "start_bar"),
                end_bar=_as_int(item["end_bar"], "end_bar"),
                confidence=_as_float(item["confidence"], "confidence"),
                snapped_to_downbeat=_as_bool(item["snapped_to_downbeat"], "snapped_to_downbeat"),
            )
            for item in items
        )
    except (KeyError, ValueError, ContractValidationError) as err:
        raise CacheIntegrityError(f"Invalid stored PhraseSegment payload: {err}") from err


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


def _serialize_key_analysis(analysis: KeyAnalysis) -> str:
    payload: dict[str, object] = {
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
    return _dumps_strict(payload)


def _deserialize_key_analysis(raw: str) -> KeyAnalysis:
    data = _as_mapping(_loads_strict(raw, "key_analysis_json"), "key_analysis_json")
    try:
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
    except (KeyError, ValueError, ContractValidationError) as err:
        raise CacheIntegrityError(f"Invalid stored KeyAnalysis payload: {err}") from err


def _row_to_record(row: sqlite3.Row) -> TrackAnalysisRecord:
    try:
        beat_grid_raw = row["beat_grid_json"]
        key_analysis_raw = row["key_analysis_json"]
        beat_grid = (
            _deserialize_beat_grid(_as_str(beat_grid_raw, "beat_grid_json"))
            if beat_grid_raw is not None
            else None
        )
        phrases = _deserialize_phrases(_as_str(row["phrases_json"], "phrases_json"))
        key_analysis = (
            _deserialize_key_analysis(_as_str(key_analysis_raw, "key_analysis_json"))
            if key_analysis_raw is not None
            else None
        )
        source_path_raw = row["source_path"] if "source_path" in tuple(row.keys()) else None
        source_path = (
            _as_str(source_path_raw, "source_path") if source_path_raw is not None else None
        )
        track = SourceTrackRef(
            track_id=_as_str(row["track_id"], "track_id"),
            audio_sha256=validate_sha256(_as_str(row["audio_sha256"], "audio_sha256")),
            original_filename=_as_str(row["original_filename"], "original_filename"),
            duration_frames=_as_int(row["duration_frames"], "duration_frames"),
            sample_rate_hz=_as_int(row["sample_rate_hz"], "sample_rate_hz"),
            channels=_as_int(row["channels"], "channels"),
            integrated_lufs=_as_lufs(row["integrated_lufs"], "integrated_lufs"),
            loudness_range_lu=_as_float(row["loudness_range_lu"], "loudness_range_lu"),
            beat_grid=beat_grid,
            phrases=phrases,
            key_analysis=key_analysis,
            source_path=source_path,
        )
        return TrackAnalysisRecord(
            track=track,
            created_at_utc=_as_str(row["created_at_utc"], "created_at_utc"),
            updated_at_utc=_as_str(row["updated_at_utc"], "updated_at_utc"),
        )
    except (KeyError, IndexError, ContractValidationError) as err:
        raise CacheIntegrityError(f"Corrupted track_analyses database row: {err}") from err


def _validate_bpm_bound(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not (MIN_BPM <= float(value) <= MAX_BPM)
    ):
        raise ContractValidationError(
            f"{field_name} must be in [{MIN_BPM}, {MAX_BPM}], got {value!r}."
        )
    return float(value)


# ---------------------------------------------------------------------------
# SQLite Track-Analysis Store
# ---------------------------------------------------------------------------


class TrackAnalysisStore:
    """SQLite WAL store for per-track MIR analysis records keyed by audio SHA-256."""

    def __init__(
        self,
        *,
        directory_provider: DirectoryProvider | None = None,
        db_path: Path | None = None,
        busy_timeout_ms: int = 5_000,
    ) -> None:
        if directory_provider is not None and db_path is not None:
            raise ContractValidationError("Specify either directory_provider or db_path, not both.")
        if isinstance(busy_timeout_ms, bool) or not isinstance(busy_timeout_ms, int):
            raise ContractValidationError(
                f"busy_timeout_ms must be an integer, got {type(busy_timeout_ms).__name__}."
            )
        if busy_timeout_ms < 0:
            raise ContractValidationError(f"busy_timeout_ms must be >= 0, got {busy_timeout_ms}.")

        if db_path is not None:
            if not isinstance(db_path, Path) or not str(db_path).strip():
                raise ContractValidationError("db_path must be a non-empty Path.")
            resolved_path = db_path
        else:
            if directory_provider is not None and not isinstance(
                directory_provider, DirectoryProvider
            ):
                raise ContractValidationError(
                    "directory_provider must implement DirectoryProvider, "
                    f"got {type(directory_provider).__name__}."
                )
            provider: DirectoryProvider = (
                directory_provider
                if directory_provider is not None
                else PlatformDirectoryProvider()
            )
            layout = provider.resolve()
            resolved_path = layout.analysis_db_path

        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = resolved_path
        self._busy_timeout_ms = busy_timeout_ms
        self._closed = False
        self._in_transaction = False
        self._savepoint_depth = 0

        conn = sqlite3.connect(
            str(self._db_path),
            isolation_level=None,
            timeout=max(0.0, busy_timeout_ms / 1_000.0),
        )
        conn.row_factory = sqlite3.Row
        self._conn: sqlite3.Connection | None = conn

        try:
            self._configure_pragmas(conn, busy_timeout_ms=busy_timeout_ms)
            self._initialize_schema()
        except BaseException:
            self.close()
            raise

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def journal_mode(self) -> str:
        conn = self._require_connection()
        row = conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row is not None else ""

    @property
    def schema_version(self) -> int:
        conn = self._require_connection()
        row = conn.execute("SELECT MAX(version) FROM schema_migrations;").fetchone()
        if row is None or row[0] is None:
            return 0
        try:
            return int(row[0])
        except (TypeError, ValueError) as err:
            raise CacheIntegrityError(f"Corrupted schema_migrations.version: {row[0]!r}") from err

    def _require_connection(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise CacheIntegrityError("TrackAnalysisStore connection is already closed.")
        return self._conn

    @staticmethod
    def _configure_pragmas(conn: sqlite3.Connection, *, busy_timeout_ms: int = 5_000) -> None:
        conn.execute(f"PRAGMA busy_timeout = {busy_timeout_ms};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection]:
        """Run a block inside an explicit SQLite IMMEDIATE transaction (with nested savepoints)."""
        conn = self._require_connection()
        if self._in_transaction:
            savepoint = f"sp_{self._savepoint_depth}"
            conn.execute(f"SAVEPOINT {savepoint};")
            self._savepoint_depth += 1
            try:
                yield conn
            except BaseException:
                if conn.in_transaction:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint};")
                    if conn.in_transaction:
                        conn.execute(f"RELEASE SAVEPOINT {savepoint};")
                raise
            else:
                if conn.in_transaction:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint};")
            finally:
                self._savepoint_depth -= 1
            return

        conn.execute("BEGIN IMMEDIATE;")
        self._in_transaction = True
        try:
            yield conn
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        else:
            if conn.in_transaction:
                try:
                    conn.execute("COMMIT;")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    raise
        finally:
            self._in_transaction = False

    def _initialize_schema(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at_utc TEXT NOT NULL,
                    description TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT MAX(version) FROM schema_migrations;").fetchone()
            if row is None or row[0] is None:
                current_version = 0
            else:
                try:
                    current_version = int(row[0])
                except (TypeError, ValueError) as err:
                    raise CacheIntegrityError(
                        f"Corrupted schema_migrations.version value: {row[0]!r}"
                    ) from err

            if current_version > STORAGE_SCHEMA_VERSION:
                raise CacheIntegrityError(
                    f"Database schema version {current_version} is newer than supported "
                    f"version {STORAGE_SCHEMA_VERSION}."
                )

            if current_version < 1:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS track_analyses (
                        audio_sha256 TEXT PRIMARY KEY,
                        track_id TEXT NOT NULL,
                        original_filename TEXT NOT NULL,
                        duration_frames INTEGER NOT NULL,
                        sample_rate_hz INTEGER NOT NULL,
                        channels INTEGER NOT NULL,
                        integrated_lufs REAL NOT NULL,
                        loudness_range_lu REAL NOT NULL,
                        nominal_bpm REAL,
                        camelot_code TEXT,
                        camelot_number INTEGER,
                        camelot_ring TEXT,
                        tuning_frequency_hz REAL,
                        beat_grid_json TEXT,
                        phrases_json TEXT NOT NULL,
                        key_analysis_json TEXT,
                        created_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_track_analyses_camelot
                    ON track_analyses (camelot_number, camelot_ring, camelot_code);
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_track_analyses_bpm
                    ON track_analyses (nominal_bpm);
                    """
                )
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version, applied_at_utc, description)
                    VALUES (?, ?, ?);
                    """,
                    (
                        1,
                        _utc_now_iso(),
                        "Initial track_analyses table with BeatGrid, phrases, and KeyAnalysis",
                    ),
                )

            if current_version < 2:
                cols = {
                    str(col_row["name"])
                    for col_row in conn.execute("PRAGMA table_info(track_analyses);").fetchall()
                }
                if "source_path" not in cols:
                    conn.execute("ALTER TABLE track_analyses ADD COLUMN source_path TEXT;")
                conn.execute(
                    """
                    INSERT INTO schema_migrations (version, applied_at_utc, description)
                    VALUES (?, ?, ?);
                    """,
                    (
                        2,
                        _utc_now_iso(),
                        "Add optional source_path column to track_analyses",
                    ),
                )

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        if not self._closed and self._conn is not None:
            self._conn.close()
            self._conn = None
            self._closed = True

    def __enter__(self) -> Self:
        self._require_connection()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def upsert_track(self, track: SourceTrackRef) -> TrackAnalysisRecord:
        """Insert or overwrite a SourceTrackRef and its MIR analysis payload atomically."""
        if not isinstance(track, SourceTrackRef):
            raise ContractValidationError(
                f"track must be a SourceTrackRef, got {type(track).__name__}."
            )
        digest = validate_sha256(track.audio_sha256, field_name="audio_sha256")
        now_utc = _utc_now_iso()

        nominal_bpm = track.beat_grid.nominal_bpm if track.beat_grid is not None else None
        camelot_code = track.key_analysis.camelot.code if track.key_analysis is not None else None
        camelot_number = (
            track.key_analysis.camelot.number if track.key_analysis is not None else None
        )
        camelot_ring = (
            track.key_analysis.camelot.ring.value if track.key_analysis is not None else None
        )
        tuning_hz = (
            track.key_analysis.tuning_frequency_hz if track.key_analysis is not None else None
        )
        beat_grid_json = (
            _serialize_beat_grid(track.beat_grid) if track.beat_grid is not None else None
        )
        phrases_json = _serialize_phrases(track.phrases)
        key_analysis_json = (
            _serialize_key_analysis(track.key_analysis) if track.key_analysis is not None else None
        )

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO track_analyses (
                    audio_sha256,
                    track_id,
                    original_filename,
                    source_path,
                    duration_frames,
                    sample_rate_hz,
                    channels,
                    integrated_lufs,
                    loudness_range_lu,
                    nominal_bpm,
                    camelot_code,
                    camelot_number,
                    camelot_ring,
                    tuning_frequency_hz,
                    beat_grid_json,
                    phrases_json,
                    key_analysis_json,
                    created_at_utc,
                    updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(audio_sha256) DO UPDATE SET
                    track_id = excluded.track_id,
                    original_filename = excluded.original_filename,
                    source_path = excluded.source_path,
                    duration_frames = excluded.duration_frames,
                    sample_rate_hz = excluded.sample_rate_hz,
                    channels = excluded.channels,
                    integrated_lufs = excluded.integrated_lufs,
                    loudness_range_lu = excluded.loudness_range_lu,
                    nominal_bpm = excluded.nominal_bpm,
                    camelot_code = excluded.camelot_code,
                    camelot_number = excluded.camelot_number,
                    camelot_ring = excluded.camelot_ring,
                    tuning_frequency_hz = excluded.tuning_frequency_hz,
                    beat_grid_json = excluded.beat_grid_json,
                    phrases_json = excluded.phrases_json,
                    key_analysis_json = excluded.key_analysis_json,
                    updated_at_utc = excluded.updated_at_utc;
                """,
                (
                    digest,
                    track.track_id,
                    track.original_filename,
                    track.source_path,
                    track.duration_frames,
                    track.sample_rate_hz,
                    track.channels,
                    track.integrated_lufs,
                    track.loudness_range_lu,
                    nominal_bpm,
                    camelot_code,
                    camelot_number,
                    camelot_ring,
                    tuning_hz,
                    beat_grid_json,
                    phrases_json,
                    key_analysis_json,
                    now_utc,
                    now_utc,
                ),
            )
            row = conn.execute(
                "SELECT * FROM track_analyses WHERE audio_sha256 = ?;",
                (digest,),
            ).fetchone()
        if row is None:
            raise CacheIntegrityError(f"Failed to read back upserted track {digest!r}.")
        return _row_to_record(row)

    def update_analysis(
        self,
        audio_sha256: str,
        *,
        beat_grid: BeatGrid | _UnsetType | None = _UNSET,
        phrases: Sequence[PhraseSegment] | _UnsetType = _UNSET,
        key_analysis: KeyAnalysis | _UnsetType | None = _UNSET,
        source_path: str | _UnsetType | None = _UNSET,
    ) -> TrackAnalysisRecord | None:
        """Atomically update MIR fields on an existing stored track, returning None if absent."""
        if (
            not isinstance(beat_grid, _UnsetType)
            and beat_grid is not None
            and not isinstance(beat_grid, BeatGrid)
        ):
            raise ContractValidationError(
                f"beat_grid must be a BeatGrid or None, got {type(beat_grid).__name__}."
            )
        if not isinstance(phrases, _UnsetType):
            raw_phrases: object = phrases
            if isinstance(raw_phrases, (str, bytes)) or not isinstance(raw_phrases, Sequence):
                raise ContractValidationError(
                    f"phrases must be a sequence of PhraseSegment, got {type(phrases).__name__}."
                )
            for idx, phrase in enumerate(phrases):
                if not isinstance(phrase, PhraseSegment):
                    raise ContractValidationError(
                        f"phrases[{idx}] must be a PhraseSegment, got {type(phrase).__name__}."
                    )
        if (
            not isinstance(key_analysis, _UnsetType)
            and key_analysis is not None
            and not isinstance(key_analysis, KeyAnalysis)
        ):
            raise ContractValidationError(
                f"key_analysis must be a KeyAnalysis or None, got {type(key_analysis).__name__}."
            )
        if (
            not isinstance(source_path, _UnsetType)
            and source_path is not None
            and (not isinstance(source_path, str) or not source_path.strip())
        ):
            raise ContractValidationError("source_path must be a non-empty string or None.")

        digest = validate_sha256(audio_sha256, field_name="audio_sha256")
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM track_analyses WHERE audio_sha256 = ?;",
                (digest,),
            ).fetchone()
            if row is None:
                return None
            existing = _row_to_record(row).track

            next_beat_grid = existing.beat_grid if isinstance(beat_grid, _UnsetType) else beat_grid
            next_phrases = existing.phrases if isinstance(phrases, _UnsetType) else tuple(phrases)
            next_key_analysis = (
                existing.key_analysis if isinstance(key_analysis, _UnsetType) else key_analysis
            )
            next_source_path = (
                existing.source_path if isinstance(source_path, _UnsetType) else source_path
            )

            updated_track = SourceTrackRef(
                track_id=existing.track_id,
                audio_sha256=existing.audio_sha256,
                original_filename=existing.original_filename,
                duration_frames=existing.duration_frames,
                sample_rate_hz=existing.sample_rate_hz,
                channels=existing.channels,
                integrated_lufs=existing.integrated_lufs,
                loudness_range_lu=existing.loudness_range_lu,
                beat_grid=next_beat_grid,
                phrases=next_phrases,
                key_analysis=next_key_analysis,
                source_path=next_source_path,
            )
            return self.upsert_track(updated_track)

    def get_record(self, audio_sha256: str) -> TrackAnalysisRecord | None:
        """Fetch a persisted TrackAnalysisRecord by SHA-256 digest, or None if missing."""
        digest = validate_sha256(audio_sha256, field_name="audio_sha256")
        conn = self._require_connection()
        row = conn.execute(
            "SELECT * FROM track_analyses WHERE audio_sha256 = ?;",
            (digest,),
        ).fetchone()
        if row is None:
            return None
        return _row_to_record(row)

    def get_track(self, audio_sha256: str) -> SourceTrackRef | None:
        """Fetch a persisted SourceTrackRef by SHA-256 digest, or None if missing."""
        record = self.get_record(audio_sha256)
        return record.track if record is not None else None

    def delete_track(self, audio_sha256: str) -> bool:
        """Delete a track analysis record by SHA-256 digest; return True if deleted."""
        digest = validate_sha256(audio_sha256, field_name="audio_sha256")
        with self.transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM track_analyses WHERE audio_sha256 = ?;",
                (digest,),
            )
            return cursor.rowcount > 0

    def count_tracks(self) -> int:
        """Return the total number of stored track analysis records."""
        conn = self._require_connection()
        row = conn.execute("SELECT COUNT(*) FROM track_analyses;").fetchone()
        return int(row[0]) if row is not None else 0

    def list_tracks(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[SourceTrackRef, ...]:
        """List stored SourceTrackRef records ordered by most recently updated."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ContractValidationError(f"offset must be a non-negative int, got {offset!r}.")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ContractValidationError(f"limit must be a non-negative int, got {limit!r}.")

        conn = self._require_connection()
        if limit is not None:
            rows = conn.execute(
                """
                SELECT * FROM track_analyses
                ORDER BY updated_at_utc DESC, audio_sha256 ASC
                LIMIT ? OFFSET ?;
                """,
                (limit, offset),
            ).fetchall()
        elif offset > 0:
            rows = conn.execute(
                """
                SELECT * FROM track_analyses
                ORDER BY updated_at_utc DESC, audio_sha256 ASC
                LIMIT -1 OFFSET ?;
                """,
                (offset,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM track_analyses
                ORDER BY updated_at_utc DESC, audio_sha256 ASC;
                """
            ).fetchall()
        return tuple(_row_to_record(row).track for row in rows)

    def find_tracks(
        self,
        *,
        camelot: CamelotKey | str | None = None,
        compatible_with: CamelotKey | str | None = None,
        min_bpm: float | None = None,
        max_bpm: float | None = None,
        include_half_double_bpm: bool = False,
    ) -> tuple[SourceTrackRef, ...]:
        """Query tracks by exact/compatible Camelot key and/or BPM range (with optional 0.5x/2x)."""
        if camelot is not None and compatible_with is not None:
            raise ContractValidationError("Specify either camelot or compatible_with, not both.")

        clauses: list[str] = []
        params: list[object] = []

        if camelot is not None:
            resolved_key = parse_musical_key(camelot)
            clauses.append("camelot_code = ?")
            params.append(resolved_key.code)
        elif compatible_with is not None:
            target_key = parse_musical_key(compatible_with)
            prev_num = ((target_key.number - 2) % 12) + 1
            next_num = (target_key.number % 12) + 1
            clauses.append(
                "(camelot_number = ? OR (camelot_ring = ? AND camelot_number IN (?, ?)))"
            )
            params.extend((target_key.number, target_key.ring.value, prev_num, next_num))

        if min_bpm is not None or max_bpm is not None:
            lo = MIN_BPM if min_bpm is None else _validate_bpm_bound(min_bpm, "min_bpm")
            hi = MAX_BPM if max_bpm is None else _validate_bpm_bound(max_bpm, "max_bpm")
            if lo > hi:
                raise ContractValidationError(f"min_bpm ({lo}) must be <= max_bpm ({hi}).")
            if include_half_double_bpm:
                clauses.append(
                    "("
                    "(nominal_bpm >= ? AND nominal_bpm <= ?) "
                    "OR (nominal_bpm * 2.0 >= ? AND nominal_bpm * 2.0 <= ?) "
                    "OR (nominal_bpm * 0.5 >= ? AND nominal_bpm * 0.5 <= ?)"
                    ")"
                )
                params.extend((lo, hi, lo, hi, lo, hi))
            else:
                clauses.append("(nominal_bpm >= ? AND nominal_bpm <= ?)")
                params.extend((lo, hi))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            f"SELECT * FROM track_analyses {where_sql} "
            "ORDER BY updated_at_utc DESC, audio_sha256 ASC;"
        )
        conn = self._require_connection()
        rows = conn.execute(query, tuple(params)).fetchall()
        return tuple(_row_to_record(row).track for row in rows)

    def find_by_camelot(
        self,
        key: CamelotKey | str,
        *,
        include_compatible: bool = False,
    ) -> tuple[SourceTrackRef, ...]:
        """Find tracks matching a Camelot key (or its +/-1 & relative compatible zone)."""
        if include_compatible:
            return self.find_tracks(compatible_with=key)
        return self.find_tracks(camelot=key)

    def find_by_bpm_range(
        self,
        min_bpm: float,
        max_bpm: float,
        *,
        include_half_double: bool = False,
    ) -> tuple[SourceTrackRef, ...]:
        """Find tracks whose nominal BPM falls within [min_bpm, max_bpm]."""
        return self.find_tracks(
            min_bpm=min_bpm,
            max_bpm=max_bpm,
            include_half_double_bpm=include_half_double,
        )


__all__ = [
    "STORAGE_SCHEMA_VERSION",
    "TrackAnalysisRecord",
    "TrackAnalysisStore",
]
