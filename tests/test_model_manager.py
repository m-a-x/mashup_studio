"""Verification tests for Track-B SHA-256 ModelManager, licensing tiers, and credits."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest

from mashup_studio.contracts import (
    AppDirectoryLayout,
    CacheIntegrityError,
    ContractValidationError,
    DirectoryProvider,
    LicenseComplianceError,
    MashupStudioError,
    ModelCheckpointRef,
    ModelLicenseTier,
    StemKind,
)
from mashup_studio.model_manager import (
    BEAT_THIS_TRAINING_DATA_NOTE,
    BUILTIN_MODEL_CATALOG,
    EXCLUDED_MODEL_AUDIT_CATALOG,
    GPL_EXTERNAL_DATA_NOTICE,
    UNSTATED_COMMERCIAL_VERIFY_NOTICE,
    UVR_MANDATORY_CREDIT,
    ModelCatalogEntry,
    ModelDownloadCancelledError,
    ModelManager,
    ModelTask,
    compute_streaming_sha256,
    validate_model_identifier,
    validate_track_b_model,
)

if TYPE_CHECKING:
    from pathlib import Path


class _FixedDirectoryProvider:
    """Deterministic DirectoryProvider backed by pytest tmp_path."""

    def __init__(self, root: Path, *, cache_quota_bytes: int | None = None) -> None:
        self._layout = AppDirectoryLayout(
            data_dir=root / "data",
            cache_dir=root / "cache",
            config_dir=root / "config",
            cache_quota_bytes=cache_quota_bytes,
        )

    def resolve(self) -> AppDirectoryLayout:
        return self._layout


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. Portable Directory Integration & Catalog Tier Classification
# ---------------------------------------------------------------------------


def test_model_manager_uses_directory_provider_models_dir(tmp_path: Path) -> None:
    provider = _FixedDirectoryProvider(tmp_path)
    assert isinstance(provider, DirectoryProvider)

    manager = ModelManager(directory_provider=provider)
    layout = provider.resolve()
    assert manager.models_dir == layout.models_dir
    assert manager.models_dir == tmp_path / "data" / "models"

    # Default PlatformDirectoryProvider construction works cleanly
    default_manager = ModelManager()
    assert default_manager.layout is not None
    assert default_manager.models_dir == default_manager.layout.models_dir


def test_builtin_catalog_matches_spec_licensing_matrix(tmp_path: Path) -> None:
    default_mgr = ModelManager(models_dir=tmp_path / "models")
    default_ids = {entry.model_id for entry in default_mgr.list_models()}

    # MIT tier checkpoints present by default
    assert "kim-mel-band-roformer-vocals" in default_ids
    assert "kuielab-mdx-net-vocals" in default_ids
    assert "cpjku-beat-this-small0" in default_ids
    assert "cpjku-beat-this-final0" in default_ids

    # beat_this entries carry copyright training-data note per docs/SPEC.md
    small0 = default_mgr.get_entry("cpjku-beat-this-small0")
    final0 = default_mgr.get_entry("cpjku-beat-this-final0")
    assert small0.weights_tier is ModelLicenseTier.MIT
    assert final0.weights_tier is ModelLicenseTier.MIT
    assert small0.compliance_note == BEAT_THIS_TRAINING_DATA_NOTE
    assert final0.compliance_note == BEAT_THIS_TRAINING_DATA_NOTE

    # MIT_ATTRIBUTION UVR checkpoints (Inst_HQ_1..5, KARA_2, DeEcho-DeReverb) present by default
    for idx in range(1, 6):
        inst_id = f"uvr-mdx-net-inst-hq-{idx}"
        assert inst_id in default_ids
        entry = default_mgr.get_entry(inst_id)
        assert entry.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
        assert entry.attribution == UVR_MANDATORY_CREDIT
        assert entry.filename == f"UVR-MDX-NET-Inst_HQ_{idx}.onnx"

    kara2 = default_mgr.get_entry("uvr-mdxnet-kara-2")
    assert kara2.filename == "UVR_MDXNET_KARA_2.onnx"
    assert kara2.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
    assert kara2.attribution == UVR_MANDATORY_CREDIT

    dereverb = default_mgr.get_entry("uvr-deecho-dereverb")
    assert dereverb.filename == "UVR-DeEcho-DeReverb.pth"
    assert dereverb.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
    assert dereverb.attribution == UVR_MANDATORY_CREDIT

    # GPL_EXTERNAL_DATA and UNSTATED_VERIFY are excluded from default strict catalog
    assert "anvuew-dereverb-mel-band-roformer" not in default_ids
    assert "zfturbo-msst-scnet" not in default_ids
    assert "zfturbo-msst-sc-former" not in default_ids
    assert "zfturbo-msst-bs-roformer" not in default_ids

    with pytest.raises(LicenseComplianceError, match="allow_gpl_external_data"):
        default_mgr.get_entry("anvuew-dereverb-mel-band-roformer")
    with pytest.raises(LicenseComplianceError, match="allow_unstated_verify"):
        default_mgr.get_entry("zfturbo-msst-scnet")
    with pytest.raises(LicenseComplianceError, match="allow_unstated_verify"):
        default_mgr.get_entry("zfturbo-msst-sc-former")
    with pytest.raises(LicenseComplianceError, match="allow_unstated_verify"):
        default_mgr.get_entry("zfturbo-msst-bs-roformer")

    # Never lists NON_COMMERCIAL_EXCLUDED models
    with pytest.raises(LicenseComplianceError, match="NON_COMMERCIAL_EXCLUDED"):
        default_mgr.list_models(tiers=[ModelLicenseTier.NON_COMMERCIAL_EXCLUDED])
    assert all(
        e.weights_tier is not ModelLicenseTier.NON_COMMERCIAL_EXCLUDED
        for e in BUILTIN_MODEL_CATALOG
    )


def test_opt_in_gpl_external_data_and_unstated_verify_tiers(tmp_path: Path) -> None:
    gpl_mgr = ModelManager(
        models_dir=tmp_path / "models_gpl",
        allow_gpl_external_data=True,
    )
    anvuew = gpl_mgr.get_entry("anvuew-dereverb-mel-band-roformer")
    assert anvuew.weights_tier is ModelLicenseTier.GPL_EXTERNAL_DATA
    assert anvuew.license_notice == GPL_EXTERNAL_DATA_NOTICE
    assert "anvuew-dereverb-mel-band-roformer" in {
        e.model_id for e in gpl_mgr.list_models(tiers=[ModelLicenseTier.GPL_EXTERNAL_DATA])
    }

    # Installing an opted-in GPL_EXTERNAL_DATA model writes a GPL-3.0 external-data notice sidecar
    payload = b"simulated-anvuew-dereverb-external-weights"
    custom_anvuew = ModelCatalogEntry(
        checkpoint=ModelCheckpointRef(
            model_id="anvuew-dereverb-custom",
            filename="anvuew_dereverb_test.onnx",
            sha256=_sha256_bytes(payload),
            code_license="MIT",
            weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
            attribution="anvuew (GPL-3.0 external weights)",
        ),
        display_name="anvuew Dereverb Test",
        family="mel_band_roformer",
        task=ModelTask.DEREVERB,
        output_stems=(StemKind.LEAD_VOCALS,),
        license_notice=GPL_EXTERNAL_DATA_NOTICE,
    )
    gpl_mgr.register_model(custom_anvuew)
    installed = gpl_mgr.download_model(
        "anvuew-dereverb-custom",
        downloader=lambda _e, dst: dst.write_bytes(payload),
    )
    sidecar = installed.path.with_name(f"{installed.path.name}.GPL-3.0-NOTICE.txt")
    assert sidecar.is_file()
    assert "GPL-3.0" in sidecar.read_text(encoding="utf-8")

    # UNSTATED_VERIFY opt-in exposes ZFTurbo MSST SCNet, SC-Former, BS-RoFormer with notice
    unstated_mgr = ModelManager(
        models_dir=tmp_path / "models_unstated",
        allow_unstated_verify=True,
    )
    unstated_ids = {
        e.model_id for e in unstated_mgr.list_models(tiers=[ModelLicenseTier.UNSTATED_VERIFY])
    }
    assert unstated_ids == {
        "zfturbo-msst-scnet",
        "zfturbo-msst-sc-former",
        "zfturbo-msst-bs-roformer",
    }
    for mid in unstated_ids:
        entry = unstated_mgr.get_entry(mid)
        assert entry.license_notice == UNSTATED_COMMERCIAL_VERIFY_NOTICE
    notice = unstated_mgr.format_credits_notice(list(unstated_ids))
    assert "Commercial Verification Required" in notice


# ---------------------------------------------------------------------------
# 2. Hard Blocking of Non-Commercial & Research-Only Models
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocked_id", "blocked_filename"),
    [
        ("htdemucs", "htdemucs.th"),
        ("HTDemucs", "HTDemucs.onnx"),
        ("htdemucs_ft", "htdemucs_ft.onnx"),
        ("htdemucs_6s", "htdemucs_6s.th"),
        ("madmom", "madmom_downbeats.pkl"),
        ("madmom-dbn-v2", "beats.onnx"),
        ("becruily", "becruily_roformer.ckpt"),
        ("becruily-roformer", "vocals.onnx"),
        ("Sucial", "Sucial_Dereverb.ckpt"),
        ("sucial-dereverb", "dereverb.onnx"),
        ("DeFormer", "DeFormer.ckpt"),
        ("deformer-v1", "model.onnx"),
        ("ht-demucs", "ht-demucs.onnx"),
        ("ht_demucs", "ht_demucs_ft.onnx"),
        ("demucs_ht", "demucs_ht_6s.onnx"),
        ("demucs-ht", "model.onnx"),
        ("meta-ht.demucs-6s", "weights.onnx"),
        ("be-cruily", "be-cruily.ckpt"),
        ("be_cruily", "be_cruily_roformer.onnx"),
        ("HT__DEMUCS", "HT__DEMUCS.onnx"),
        ("mad__mom", "mad__mom.onnx"),
        ("de__former", "de__former.onnx"),
        ("htdemucsv4", "htdemucsv4.onnx"),
        ("madmomv2", "madmomv2.onnx"),
        ("deformerv1", "deformerv1.onnx"),
        ("sucialv1", "sucialv1.onnx"),
        ("becruilyv1", "becruilyv1.onnx"),
        ("mad-mom", "mad-mom.onnx"),
        ("mad_mom_dbn", "beats.onnx"),
        ("de-former", "de-former.ckpt"),
        ("de_former_v2", "vocals.onnx"),
        ("innocent-looking-id", "be-cruily_v2.onnx"),
        ("innocent-looking-id", "demucs_ht_v4.onnx"),
        ("innocent-looking-id", "ht-demucs_ft.onnx"),
        ("innocent-looking-id", "mad_mom_rnn.onnx"),
        ("innocent-looking-id", "de-former_v1.onnx"),
        ("innocent-looking-id", "htdemucs_ft_wrapped.onnx"),
        ("innocent-looking-id", "becruily_roformer_v2.onnx"),
        ("innocent-looking-id", "Sucial_dereverb_v1.onnx"),
        ("innocent-looking-id", "DeFormer_weights.onnx"),
        ("innocent-looking-id", "madmom_rnn.onnx"),
    ],
)
def test_non_commercial_models_are_hard_blocked_across_all_operations(
    tmp_path: Path,
    blocked_id: str,
    blocked_filename: str,
) -> None:
    # Even with all opt-in flags enabled, non-commercial models remain permanently blocked
    mgr = ModelManager(
        models_dir=tmp_path / "models",
        allow_gpl_external_data=True,
        allow_unstated_verify=True,
    )
    payload = b"non-commercial-weights-bytes"
    src_file = tmp_path / "source.bin"
    src_file.write_bytes(payload)

    # Forging weights_tier=MIT still fails hard Track B validation
    forged_ref = ModelCheckpointRef(
        model_id=blocked_id,
        filename=blocked_filename,
        sha256=_sha256_bytes(payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    with pytest.raises(LicenseComplianceError):
        validate_track_b_model(
            forged_ref,
            allow_gpl_external_data=True,
            allow_unstated_verify=True,
        )
    with pytest.raises(LicenseComplianceError):
        mgr.register_model(forged_ref)

    if blocked_id != "innocent-looking-id":
        with pytest.raises(LicenseComplianceError):
            validate_model_identifier(blocked_id)
        with pytest.raises(LicenseComplianceError):
            mgr.get_entry(blocked_id)
        with pytest.raises(LicenseComplianceError):
            mgr.download_model(blocked_id, downloader=lambda _e, dst: dst.write_bytes(payload))
        with pytest.raises(LicenseComplianceError):
            mgr.install_from_file(blocked_id, src_file)
        with pytest.raises(LicenseComplianceError):
            mgr.verify_installed(blocked_id)
        with pytest.raises(LicenseComplianceError):
            mgr.activate_model(blocked_id)


def test_excluded_audit_catalog_covers_all_spec_blocked_families() -> None:
    excluded_ids = {entry.model_id for entry in ModelManager.audit_excluded_models()}
    assert excluded_ids == {
        "htdemucs",
        "htdemucs_ft",
        "htdemucs_6s",
        "becruily-roformer",
        "sucial-dereverb",
        "deformer",
        "madmom",
    }
    assert len(EXCLUDED_MODEL_AUDIT_CATALOG) == 7
    for entry in EXCLUDED_MODEL_AUDIT_CATALOG:
        assert entry.weights_tier is ModelLicenseTier.NON_COMMERCIAL_EXCLUDED
        with pytest.raises(LicenseComplianceError):
            validate_track_b_model(
                entry.checkpoint,
                allow_gpl_external_data=True,
                allow_unstated_verify=True,
            )


# ---------------------------------------------------------------------------
# 3. Mandatory Visible Attribution & Credit Notices
# ---------------------------------------------------------------------------


def test_required_credits_and_format_credits_notice_include_uvr_credit(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")

    credits = mgr.required_credits()
    assert UVR_MANDATORY_CREDIT in credits
    assert credits.count(UVR_MANDATORY_CREDIT) == 1  # deduplicated

    notice = mgr.format_credits_notice()
    assert UVR_MANDATORY_CREDIT in notice
    assert "MANDATORY CREDIT" in notice
    assert "copyrighted songs" in notice  # beat_this training-data note

    # Specific UVR model selection always shows mandatory UVR credit
    uvr_only = mgr.required_credits(["uvr-mdx-net-inst-hq-3", "uvr-mdxnet-kara-2"])
    assert uvr_only == (UVR_MANDATORY_CREDIT,)
    uvr_notice = mgr.format_credits_notice(["uvr-mdx-net-inst-hq-3"])
    assert UVR_MANDATORY_CREDIT in uvr_notice

    # installed_only=True returns empty before installation and shows UVR after installing one
    assert mgr.required_credits(installed_only=True) == ()
    assert "No active neural model checkpoints" in mgr.format_credits_notice(installed_only=True)

    uvr_bytes = b"real-uvr-checkpoint-payload-for-credit-test"
    custom_uvr = ModelCheckpointRef(
        model_id="uvr-test-inst-hq",
        filename="UVR-Test-Inst_HQ.onnx",
        sha256=_sha256_bytes(uvr_bytes),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT_ATTRIBUTION,
        attribution=UVR_MANDATORY_CREDIT,
    )
    mgr.register_model(custom_uvr)
    mgr.download_model("uvr-test-inst-hq", downloader=lambda _e, dst: dst.write_bytes(uvr_bytes))
    assert mgr.required_credits(installed_only=True) == (UVR_MANDATORY_CREDIT,)
    assert UVR_MANDATORY_CREDIT in mgr.format_credits_notice(installed_only=True)


# ---------------------------------------------------------------------------
# 4. Atomic Download/Install, SHA-256 Verification, Corrupt Cleanup & Quarantine
# ---------------------------------------------------------------------------


def test_atomic_download_sha256_verification_and_cache_hit(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    payload = b"valid-mit-onnx-weights-" * 2048
    expected_sha = _sha256_bytes(payload)

    ref = ModelCheckpointRef(
        model_id="kuielab-test-vocals",
        filename="kuielab_test_vocals.onnx",
        sha256=expected_sha,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
        attribution="kuielab (MIT)",
    )
    mgr.register_model(ref)

    download_calls = 0

    def fake_downloader(_entry: ModelCatalogEntry, tmp_dest: Path) -> None:
        nonlocal download_calls
        download_calls += 1
        tmp_dest.write_bytes(payload)

    installed = mgr.download_model("kuielab-test-vocals", downloader=fake_downloader)
    assert download_calls == 1
    assert installed.verified is True
    assert installed.sha256 == expected_sha
    assert installed.size_bytes == len(payload)
    assert installed.path == mgr.models_dir / "kuielab_test_vocals.onnx"
    assert installed.path.read_bytes() == payload
    assert list(mgr.models_dir.glob("*.tmp")) == []

    # Second call with overwrite=False reuses verified checkpoint without calling downloader
    reused = mgr.download_model("kuielab-test-vocals", downloader=fake_downloader)
    assert download_calls == 1
    assert reused.path == installed.path

    # verify_installed() and activate_model() succeed on intact checkpoint
    assert mgr.verify_installed("kuielab-test-vocals") == installed.path
    activated = mgr.activate_model("kuielab-test-vocals")
    assert activated.sha256 == expected_sha
    assert activated.verified is True


def test_sha256_mismatch_rejects_cleans_up_and_quarantines_corrupt_files(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    good_payload = b"expected-good-checkpoint-bytes"
    bad_payload = b"corrupted-tampered-checkpoint-bytes"
    ref = ModelCheckpointRef(
        model_id="mit-verify-test",
        filename="mit_verify_test.onnx",
        sha256=_sha256_bytes(good_payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref)

    # 1. Corrupt download -> raises CacheIntegrityError, removes temp file, nothing installed
    with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
        mgr.download_model(
            "mit-verify-test",
            downloader=lambda _e, dst: dst.write_bytes(bad_payload),
        )
    assert not mgr.is_installed("mit-verify-test")
    assert list(mgr.models_dir.glob("*.tmp")) == []

    # 2. Empty download -> raises CacheIntegrityError and cleans up temp file
    with pytest.raises(CacheIntegrityError, match="missing or empty"):
        mgr.download_model(
            "mit-verify-test",
            downloader=lambda _e, dst: dst.write_bytes(b""),
        )
    assert not mgr.is_installed("mit-verify-test")
    assert list(mgr.models_dir.glob("*.tmp")) == []

    # 3. Corrupt download with quarantine_corrupted=True -> moves bad artifact into .quarantine
    with pytest.raises(CacheIntegrityError, match="Quarantined"):
        mgr.download_model(
            "mit-verify-test",
            downloader=lambda _e, dst: dst.write_bytes(bad_payload),
            quarantine_corrupted=True,
        )
    quarantined = list(mgr.quarantine_dir.glob("mit_verify_test.onnx.*.corrupt"))
    assert len(quarantined) == 1
    assert quarantined[0].read_bytes() == bad_payload
    assert not mgr.is_installed("mit-verify-test")

    # 4. Install valid checkpoint from local file, then verify overwrite failure preserves good file
    src_good = tmp_path / "good_source.onnx"
    src_good.write_bytes(good_payload)
    installed = mgr.install_from_file("mit-verify-test", src_good)
    assert installed.path.read_bytes() == good_payload

    with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
        mgr.download_model(
            "mit-verify-test",
            downloader=lambda _e, dst: dst.write_bytes(bad_payload),
            overwrite=True,
        )
    # Original good checkpoint remains completely intact after failed atomic overwrite
    assert installed.path.read_bytes() == good_payload
    assert mgr.verify_installed("mit-verify-test") == installed.path

    # 5. Tamper with installed file on disk -> verify_installed detects and removes it
    installed.path.write_bytes(bad_payload)
    audit_before = mgr.verify_all_installed(remove_corrupted=False)
    assert audit_before["mit-verify-test"].verified is False
    assert audit_before["mit-verify-test"].actual_sha256 == _sha256_bytes(bad_payload)

    with pytest.raises(CacheIntegrityError, match="SHA-256 mismatch"):
        mgr.verify_installed("mit-verify-test", remove_corrupted=True)
    assert not installed.path.exists()

    # 6. Self-healing re-download replaces an existing corrupted on-disk file automatically
    installed.path.write_bytes(bad_payload)
    healed = mgr.download_model(
        "mit-verify-test",
        downloader=lambda _e, dst: dst.write_bytes(good_payload),
        overwrite=False,
    )
    assert healed.path.read_bytes() == good_payload
    assert compute_streaming_sha256(healed.path) == _sha256_bytes(good_payload)


def test_unsafe_checkpoint_filename_is_rejected(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    for bad_name in ("../escape.onnx", "subdir/model.onnx", r"sub\model.onnx", ".."):
        with pytest.raises(ContractValidationError):
            ModelCheckpointRef(
                model_id="unsafe-path-model",
                filename=bad_name,
                sha256=_sha256_bytes(b"data"),
                code_license="MIT",
                weights_tier=ModelLicenseTier.MIT,
            )

    # Filename that passes ModelCheckpointRef basename check but contains disallowed chars
    bad_chars_ref = ModelCheckpointRef(
        model_id="unsafe-chars-model",
        filename="bad model name!.onnx",
        sha256=_sha256_bytes(b"data"),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    with pytest.raises(ContractValidationError, match="safe basename"):
        mgr.register_model(bad_chars_ref)


def test_separator_regex_does_not_false_positive_on_permissive_names(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    safe_names = [
        ("wide-former-vocals", "wide_former_vocals.onnx"),
        ("sc-former-mit", "sc_former_mit.onnx"),
        ("code-former-mit", "code_former.onnx"),
        ("de-reverb-roformer", "de_reverb_roformer.onnx"),
    ]
    for model_id, filename in safe_names:
        validate_model_identifier(model_id, filename)
        ref = ModelCheckpointRef(
            model_id=model_id,
            filename=filename,
            sha256=_sha256_bytes(model_id.encode("utf-8")),
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        registered = mgr.register_model(ref)
        assert registered.model_id == model_id


def test_default_url_download_rejects_insecure_schemes_unless_opted_in(tmp_path: Path) -> None:
    payload = b"local-file-scheme-checkpoint-bytes"
    local_file = tmp_path / "local_ckpt.onnx"
    local_file.write_bytes(payload)
    file_url = local_file.as_uri()
    digest = _sha256_bytes(payload)

    mgr = ModelManager(models_dir=tmp_path / "models")
    http_ref = ModelCheckpointRef(
        model_id="mit-http-model",
        filename="mit_http_model.onnx",
        sha256=digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(http_ref, download_url="http://example.invalid/mit_http_model.onnx")

    file_ref = ModelCheckpointRef(
        model_id="mit-file-url-model",
        filename="mit_file_url_model.onnx",
        sha256=digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(file_ref, download_url=file_url)

    # Default policy rejects both http:// and file:// schemes
    with pytest.raises(ContractValidationError, match="insecure download URL scheme"):
        mgr.download_model("mit-http-model")
    with pytest.raises(ContractValidationError, match="insecure download URL scheme"):
        mgr.download_model("mit-file-url-model")

    # Local files remain cleanly installable via install_from_file without insecure URL opt-in
    installed_local = mgr.install_from_file("mit-file-url-model", local_file)
    assert installed_local.verified is True
    assert installed_local.path.read_bytes() == payload

    # Explicit opt-in allow_insecure_schemes=True permits file:// URI download
    opt_in_mgr = ModelManager(models_dir=tmp_path / "models_optin", allow_insecure_schemes=True)
    opt_in_mgr.register_model(file_ref, download_url=file_url)
    installed_uri = opt_in_mgr.download_model("mit-file-url-model")
    assert installed_uri.verified is True
    assert installed_uri.path.read_bytes() == payload

    # Disallowed schemes like ftp:// remain rejected even with allow_insecure_schemes=True
    ftp_ref = ModelCheckpointRef(
        model_id="mit-ftp-model",
        filename="mit_ftp_model.onnx",
        sha256=digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    opt_in_mgr.register_model(ftp_ref, download_url="ftp://example.invalid/mit_ftp_model.onnx")
    with pytest.raises(ContractValidationError, match="insecure download URL scheme"):
        opt_in_mgr.download_model("mit-ftp-model")


def test_aborted_download_cleans_up_partial_temp_files(tmp_path: Path) -> None:
    mgr = ModelManager(models_dir=tmp_path / "models")
    payload = b"complete-checkpoint-bytes"
    ref = ModelCheckpointRef(
        model_id="mit-abort-test",
        filename="mit_abort_test.onnx",
        sha256=_sha256_bytes(payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref)

    def failing_downloader(_entry: ModelCatalogEntry, tmp_dest: Path) -> None:
        tmp_dest.write_bytes(b"partial-truncated-bytes")
        raise OSError("Simulated network reset mid-stream")

    with pytest.raises(OSError, match="Simulated network reset"):
        mgr.download_model("mit-abort-test", downloader=failing_downloader)

    assert not mgr.is_installed("mit-abort-test")
    assert list(mgr.models_dir.glob("*.tmp")) == []


def test_runtime_compatibility_custom_onnx_persistence_and_download_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-4 & P2-7: Runtime compatibility, custom ONNX sidecar persistence, download hooks."""
    import urllib.error
    import urllib.request

    models_dir = tmp_path / "models"
    mgr = ModelManager(models_dir=models_dir)

    # 1. Runtime compatibility distinguishes .onnx from .ckpt/.pth honestly
    all_entries = mgr.list_models(include_unavailable_opt_in=True)
    onnx_entries = [e for e in all_entries if e.filename.endswith(".onnx")]
    non_onnx_entries = [e for e in all_entries if not e.filename.endswith(".onnx")]
    assert onnx_entries
    assert non_onnx_entries
    for entry in onnx_entries:
        assert entry.is_onnx_runtime_ready is True
        assert "ONNX" in entry.runtime_compatibility
    for entry in non_onnx_entries:
        assert entry.is_onnx_runtime_ready is False
        assert "Conversion" in entry.runtime_compatibility

    # 2. Custom local ONNX registration persists across fresh ModelManager restarts
    local_onnx = tmp_path / "my_custom_vocal_sep.onnx"
    local_onnx.write_bytes(b"synthetic-custom-onnx-weights-payload")
    installed = mgr.install_custom_onnx(
        local_onnx,
        display_name="My Custom Vocal ONNX",
        task=ModelTask.VOCAL_SEPARATION,
        output_stems=(StemKind.VOCALS, StemKind.INSTRUMENTAL),
    )
    assert installed.verified is True
    assert installed.entry.is_onnx_runtime_ready is True

    mgr_reloaded = ModelManager(models_dir=models_dir)
    assert mgr_reloaded.is_installed(installed.model_id)
    reloaded_entry = mgr_reloaded.get_entry(installed.model_id)
    assert reloaded_entry.display_name == "My Custom Vocal ONNX"
    assert reloaded_entry.output_stems == (StemKind.VOCALS, StemKind.INSTRUMENTAL)

    # 3. _default_url_download sends User-Agent, reports progress, supports cancel, wraps URLError
    dl_payload = b"ABCD" * 2048
    dl_ref = ModelCheckpointRef(
        model_id="mit-progress-test",
        filename="mit_progress_test.onnx",
        sha256=_sha256_bytes(dl_payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(dl_ref, download_url="https://example.invalid/mit_progress_test.onnx")

    seen_headers: list[dict[str, str]] = []

    class _FakeResponse:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._offset = 0
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n: int = -1) -> bytes:
            if self._offset >= len(self._data):
                return b""
            step = min(n if n > 0 else len(self._data), 2048)
            chunk = self._data[self._offset : self._offset + step]
            self._offset += len(chunk)
            return chunk

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

    class _FakeOpener:
        def __init__(self, fail: bool = False) -> None:
            self._fail = fail

        def open(self, req: urllib.request.Request, timeout: float = 60.0) -> _FakeResponse:
            del timeout
            if self._fail:
                raise urllib.error.URLError("offline test")
            seen_headers.append(dict(req.header_items()))
            return _FakeResponse(dl_payload)

    monkeypatch.setattr(mgr, "_build_url_opener", lambda **_kw: _FakeOpener())

    progress_events: list[tuple[int, int | None]] = []
    res = mgr.download_model(
        "mit-progress-test",
        progress_callback=lambda done, total: progress_events.append((done, total)),
    )
    assert res.verified is True
    assert seen_headers
    assert any(
        k.lower() == "user-agent" and "MashupStudio" in v for k, v in seen_headers[0].items()
    )
    assert progress_events[-1] == (len(dl_payload), len(dl_payload))

    # Cooperative cancellation deletes partial file & raises ModelDownloadCancelledError
    mgr.checkpoint_path("mit-progress-test").unlink()
    calls = 0

    def _cancel_after_one() -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(ModelDownloadCancelledError):
        mgr.download_model("mit-progress-test", cancel_check=_cancel_after_one)
    assert not mgr.is_installed("mit-progress-test")
    assert list(mgr.models_dir.glob("*.tmp")) == []

    # Network failure wrapped cleanly in MashupStudioError
    monkeypatch.setattr(mgr, "_build_url_opener", lambda **_kw: _FakeOpener(fail=True))
    with pytest.raises(MashupStudioError, match="Failed to download"):
        mgr.download_model("mit-progress-test")


def test_install_custom_onnx_same_basename_as_builtin_does_not_collide_or_quarantine(
    tmp_path: Path,
) -> None:
    """Custom ONNX files matching built-in basenames never collide or get quarantined on verify."""
    mgr = ModelManager(models_dir=tmp_path / "models")
    src_dir = tmp_path / "downloads"
    src_dir.mkdir()

    inst_src = src_dir / "UVR-MDX-NET-Inst_HQ_3.onnx"
    kara_src = src_dir / "UVR_MDXNET_KARA_2.onnx"
    beat_src = src_dir / "beat_this_small0.onnx"
    inst_src.write_bytes(b"real-user-inst-hq-3-onnx-bytes")
    kara_src.write_bytes(b"real-user-kara-2-onnx-bytes")
    beat_src.write_bytes(b"real-user-beat-this-small0-onnx-bytes")

    inst_installed = mgr.install_custom_onnx(inst_src)
    kara_installed = mgr.install_custom_onnx(kara_src)
    beat_installed = mgr.install_custom_onnx(beat_src)

    # Auto-inferred tasks from filenames
    assert inst_installed.entry.task is ModelTask.INSTRUMENTAL_SEPARATION
    assert kara_installed.entry.task is ModelTask.KARAOKE_LEAD_BACKING
    assert beat_installed.entry.task is ModelTask.BEAT_TRACKING

    # Stored filenames MUST NOT overwrite built-in placeholder filenames!
    assert inst_installed.entry.filename != "UVR-MDX-NET-Inst_HQ_3.onnx"
    assert kara_installed.entry.filename != "UVR_MDXNET_KARA_2.onnx"
    assert beat_installed.entry.filename != "beat_this_small0.onnx"
    assert not mgr.is_installed("uvr-mdx-net-inst-hq-3")
    assert not mgr.is_installed("uvr-mdxnet-kara-2")
    assert not mgr.is_installed("cpjku-beat-this-small0")

    # Bulk verify with quarantine MUST pass 100% and leave every custom model intact!
    audit = mgr.verify_all_installed(remove_corrupted=False, quarantine_corrupted=True)
    assert set(audit.keys()) == {
        inst_installed.model_id,
        kara_installed.model_id,
        beat_installed.model_id,
    }
    assert all(res.verified for res in audit.values())
    assert inst_installed.path.is_file()
    assert kara_installed.path.is_file()
    assert beat_installed.path.is_file()


def test_c1_url_redirect_blocks_scheme_downgrade_and_non_http_schemes(tmp_path: Path) -> None:
    """C-1: URL validation & redirect handler block http downgrade, file://, ftp://, empty host."""
    import io
    import urllib.request
    from http.client import HTTPMessage

    mgr = ModelManager(models_dir=tmp_path / "models")
    payload = b"redirect-guard-test"
    ref = ModelCheckpointRef(
        model_id="redirect-test-model",
        filename="redirect_test.onnx",
        sha256=_sha256_bytes(payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref, download_url="https:///missing_host.onnx")
    with pytest.raises(ContractValidationError, match="host"):
        mgr.download_model("redirect-test-model")

    # Inspect the strict redirect handler inside _build_url_opener(allow_insecure_schemes=False)
    opener = mgr._build_url_opener(
        model_id="redirect-test-model",
        allowed_schemes=frozenset({"https"}),
        allow_insecure_schemes=False,
    )
    installed_handlers: list[object] = list(getattr(opener, "handlers", ()))
    handlers = [h for h in installed_handlers if isinstance(h, urllib.request.HTTPRedirectHandler)]
    assert len(handlers) == 1
    redirect_handler = handlers[0]
    req = urllib.request.Request("https://models.example.test/v1/model.onnx")

    for code in (301, 302, 307, 308):
        for bad_target in (
            "http://evil.example.test/model.onnx",
            "file:///etc/passwd",
            "ftp://evil.example.test/model.onnx",
            "https:///missing-host.onnx",
        ):
            hdrs = HTTPMessage()
            hdrs["Location"] = bad_target
            with pytest.raises(ContractValidationError):
                redirect_handler.http_error_302(req, io.BytesIO(b""), code, "Redirect", hdrs)

    # Confirm non-HTTPS handlers (FileHandler, FTPHandler, HTTPHandler) are NOT installed
    handler_types = {type(h) for h in installed_handlers}
    assert urllib.request.FileHandler not in handler_types
    assert urllib.request.FTPHandler not in handler_types
    assert urllib.request.HTTPHandler not in handler_types


def test_c2_custom_onnx_enforces_uvr_attribution_gpl_opt_in_and_code_license(
    tmp_path: Path,
) -> None:
    """C-2: UVR/GPL/ZFTurbo custom installs enforce tier & credit; GPL/AGPL code_license blocked."""
    # validate_track_b_model rejects GPL/AGPL/non-commercial code_license, allows LGPL/MIT/BSD
    for bad_code_lic in ("GPL-3.0", "GPL-3.0-only", "AGPL-3.0", "GPLv2", "CC-BY-NC-4.0"):
        bad_ref = ModelCheckpointRef(
            model_id="code-lic-test",
            filename="code_lic_test.onnx",
            sha256=_sha256_bytes(b"abc"),
            code_license=bad_code_lic,
            weights_tier=ModelLicenseTier.MIT,
        )
        with pytest.raises(LicenseComplianceError, match="code_license"):
            validate_track_b_model(bad_ref)

    for ok_code_lic in ("MIT", "BSD-3-Clause", "Apache-2.0", "LGPL-3.0", "LGPL-2.1-or-later"):
        ok_ref = ModelCheckpointRef(
            model_id="code-lic-ok",
            filename="code_lic_ok.onnx",
            sha256=_sha256_bytes(b"abc"),
            code_license=ok_code_lic,
            weights_tier=ModelLicenseTier.MIT,
        )
        validate_track_b_model(ok_ref)

    mgr = ModelManager(models_dir=tmp_path / "models")
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    # UVR checkpoints automatically enforce MIT_ATTRIBUTION + UVR_MANDATORY_CREDIT
    kara_src = src_dir / "UVR_MDXNET_KARA_2.onnx"
    kara_src.write_bytes(b"uvr-kara-2-bytes")
    kara = mgr.install_custom_onnx(kara_src)
    assert kara.entry.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
    assert kara.required_credit == UVR_MANDATORY_CREDIT

    # Attempting to downgrade UVR checkpoint to plain MIT is rejected
    inst_src = src_dir / "UVR-MDX-NET-Inst_HQ_3.onnx"
    inst_src.write_bytes(b"uvr-inst-hq-3-bytes")
    with pytest.raises(LicenseComplianceError, match="MIT_ATTRIBUTION"):
        mgr.install_custom_onnx(inst_src, weights_tier=ModelLicenseTier.MIT)

    # GPL_EXTERNAL_DATA checkpoint (anvuew dereverb) requires explicit opt-in & writes GPL notice
    gpl_src = src_dir / "dereverb_mel_band_roformer_anvuew_sdr_19.1729.onnx"
    gpl_src.write_bytes(b"anvuew-dereverb-bytes")
    with pytest.raises(LicenseComplianceError):
        mgr.install_custom_onnx(gpl_src)

    gpl_mgr = ModelManager(models_dir=tmp_path / "models_gpl", allow_gpl_external_data=True)
    gpl_installed = gpl_mgr.install_custom_onnx(gpl_src)
    assert gpl_installed.entry.weights_tier is ModelLicenseTier.GPL_EXTERNAL_DATA
    notice_path = gpl_installed.path.with_name(f"{gpl_installed.path.name}.GPL-3.0-NOTICE.txt")
    assert notice_path.is_file()
    assert GPL_EXTERNAL_DATA_NOTICE in notice_path.read_text(encoding="utf-8")


def test_h5_install_custom_onnx_rejects_builtin_override_and_rolls_back_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H-5: Built-in model_id override is forbidden and install errors roll back catalog cleanly."""
    import os

    mgr = ModelManager(models_dir=tmp_path / "models")
    src = tmp_path / "my_custom.onnx"
    src.write_bytes(b"custom-model-bytes")

    # Built-in model_id override must be rejected
    with pytest.raises(ContractValidationError, match="built-in"):
        mgr.install_custom_onnx(src, model_id="kim-mel-band-roformer-vocals")

    # Simulate os.replace failure mid-install -> catalog and filesystem stay completely clean
    def _boom_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated disk full"):
        mgr.install_custom_onnx(src, model_id="rollback-test-model")

    assert "rollback-test-model" not in {e.model_id for e in mgr.list_models()}
    assert list(mgr.models_dir.glob("*.tmp")) == []
    assert list(mgr.models_dir.glob("*rollback*")) == []


def test_m3_register_model_rejects_case_insensitive_filename_collision(tmp_path: Path) -> None:
    """M-3: Distinct model_ids cannot share colliding checkpoint filenames (case-insensitive)."""
    mgr = ModelManager(models_dir=tmp_path / "models")
    ref1 = ModelCheckpointRef(
        model_id="custom-a",
        filename="SharedWeights.onnx",
        sha256=_sha256_bytes(b"weights-a"),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    ref2 = ModelCheckpointRef(
        model_id="custom-b",
        filename="sharedweights.onnx",
        sha256=_sha256_bytes(b"weights-b"),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref1)
    with pytest.raises(ContractValidationError, match="collides"):
        mgr.register_model(ref2)


def test_m4_gpl_notice_failure_prevents_checkpoint_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-4: If writing .GPL-3.0-NOTICE.txt fails, the GPL-external checkpoint is NOT published."""
    mgr = ModelManager(models_dir=tmp_path / "models", allow_gpl_external_data=True)
    payload = b"gpl-external-payload"
    ref = ModelCheckpointRef(
        model_id="gpl-notice-fail-test",
        filename="gpl_notice_fail.onnx",
        sha256=_sha256_bytes(payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
    )
    mgr.register_model(ref)

    def _fail_notice(*_args: object, **_kwargs: object) -> Path:
        raise OSError("read-only notice dir")

    monkeypatch.setattr(mgr, "_write_gpl_external_data_notice", _fail_notice)
    with pytest.raises(OSError, match="read-only notice dir"):
        mgr.download_model(
            "gpl-notice-fail-test",
            downloader=lambda _e, dst: dst.write_bytes(payload),
        )

    assert not mgr.checkpoint_path("gpl-notice-fail-test").exists()
    assert list(mgr.models_dir.glob("*.tmp")) == []


def test_pass2_custom_onnx_license_policy_matches_hyphen_underscore_variants(
    tmp_path: Path,
) -> None:
    """Pass-2 #5: Hyphen/underscore variants of ZFTurbo & UVR checkpoints enforce Track-B tiers."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    default_mgr = ModelManager(models_dir=tmp_path / "models_default")
    unstated_mgr = ModelManager(models_dir=tmp_path / "models_unstated", allow_unstated_verify=True)

    # Known UNSTATED_VERIFY variants (hyphen/underscore forms) require opt-in and block downgrade
    for fname in ("bs-roformer-vocals.onnx", "scnet-xl-4stems.onnx", "sc-former-fp16.onnx"):
        ckpt = src_dir / fname
        ckpt.write_bytes(f"payload:{fname}".encode())
        with pytest.raises(LicenseComplianceError):
            default_mgr.install_custom_onnx(ckpt)
        with pytest.raises(LicenseComplianceError, match="UNSTATED_VERIFY"):
            unstated_mgr.install_custom_onnx(ckpt, weights_tier=ModelLicenseTier.MIT)
        installed = unstated_mgr.install_custom_onnx(ckpt)
        assert installed.entry.weights_tier is ModelLicenseTier.UNSTATED_VERIFY
        assert installed.entry.license_notice == UNSTATED_COMMERCIAL_VERIFY_NOTICE

    # Known UVR variants (underscore/hyphen forms) enforce MIT_ATTRIBUTION + mandatory credit
    for fname in ("mdxnet_inst_hq_3.onnx", "mdx-net-kara-2.onnx"):
        ckpt = src_dir / fname
        ckpt.write_bytes(f"payload:{fname}".encode())
        with pytest.raises(LicenseComplianceError, match="MIT_ATTRIBUTION"):
            default_mgr.install_custom_onnx(ckpt, weights_tier=ModelLicenseTier.MIT)
        installed = default_mgr.install_custom_onnx(ckpt)
        assert installed.entry.weights_tier is ModelLicenseTier.MIT_ATTRIBUTION
        assert installed.required_credit == UVR_MANDATORY_CREDIT


def test_pass2_persisted_opt_in_models_preserved_and_hostless_urls_blocked(
    tmp_path: Path,
) -> None:
    """Pass-2 #6: Preserve opt-in custom_models.json entries; block hostless download URLs."""
    models_dir = tmp_path / "shared_models"
    src_dir = tmp_path / "src"
    src_dir.mkdir()

    gpl_src = src_dir / "dereverb_mel_band_roformer_anvuew_sdr_19.onnx"
    gpl_src.write_bytes(b"anvuew-gpl-external-payload")
    unstated_src = src_dir / "bs-roformer-vocals.onnx"
    unstated_src.write_bytes(b"bs-roformer-unstated-payload")
    mit_src = src_dir / "my_plain_vocals.onnx"
    mit_src.write_bytes(b"plain-mit-custom-payload")

    # 1. Opt-in session persists GPL_EXTERNAL_DATA and UNSTATED_VERIFY custom models
    opt_in_mgr = ModelManager(
        models_dir=models_dir,
        allow_gpl_external_data=True,
        allow_unstated_verify=True,
    )
    gpl_inst = opt_in_mgr.install_custom_onnx(gpl_src)
    unstated_inst = opt_in_mgr.install_custom_onnx(unstated_src)

    # 2. Default session (opt-ins False) installs a plain MIT custom model -> saves JSON
    default_mgr = ModelManager(models_dir=models_dir)
    default_ids = {e.model_id for e in default_mgr.list_models()}
    assert gpl_inst.model_id not in default_ids
    assert unstated_inst.model_id not in default_ids
    mit_inst = default_mgr.install_custom_onnx(mit_src)

    # 3. Reloading with opt-ins enabled recovers ALL THREE persisted custom models intact!
    reloaded_opt_in = ModelManager(
        models_dir=models_dir,
        allow_gpl_external_data=True,
        allow_unstated_verify=True,
    )
    for expected in (gpl_inst, unstated_inst, mit_inst):
        assert reloaded_opt_in.is_installed(expected.model_id)
        entry = reloaded_opt_in.get_entry(expected.model_id)
        assert entry.sha256 == expected.sha256

    audit = reloaded_opt_in.verify_all_installed()
    assert {gpl_inst.model_id, unstated_inst.model_id, mit_inst.model_id} <= set(audit.keys())
    assert all(res.verified for res in audit.values())

    # 4. _validate_download_url rejects hostless netloc forms (e.g. :443, user@, user:pass@:8443)
    hostless_urls = (
        "https://:443/model.onnx",
        "https://user@/model.onnx",
        "https://user:pass@:8443/model.onnx",
        "https://@/model.onnx",
        "https:///model.onnx",
    )
    for bad_url in hostless_urls:
        with pytest.raises(ContractValidationError, match="host"):
            ModelManager._validate_download_url(
                bad_url,
                model_id="hostless-test",
                allowed_schemes=frozenset({"https"}),
            )

    with pytest.raises(ContractValidationError, match="host"):
        ModelManager._validate_download_url(
            "http://:80/model.onnx",
            model_id="hostless-http-test",
            allowed_schemes=frozenset({"http", "https"}),
        )

    # Valid host + port and IPv6 literal still pass
    assert (
        ModelManager._validate_download_url(
            "https://models.example.test:8443/ckpt.onnx",
            model_id="valid-host-test",
            allowed_schemes=frozenset({"https"}),
        ).hostname
        == "models.example.test"
    )
    assert (
        ModelManager._validate_download_url(
            "https://[::1]:8443/ckpt.onnx",
            model_id="valid-ipv6-test",
            allowed_schemes=frozenset({"https"}),
        ).hostname
        == "::1"
    )


def test_pass3_unloaded_custom_overwrite_guard_and_url_port_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass-3 #9 & #10: Guard _unloaded_custom_entries on overwrite=False & validate URL port."""
    import os

    models_dir = tmp_path / "shared_models_p3"
    src_dir = tmp_path / "src_p3"
    src_dir.mkdir()

    gpl_src = src_dir / "dereverb_mel_band_roformer_anvuew_sdr_19.onnx"
    gpl_src.write_bytes(b"anvuew-gpl-external-payload")
    mit_src = src_dir / "replacement_mit_vocals.onnx"
    mit_src.write_bytes(b"replacement-mit-payload")

    # 1. Opt-in session installs a custom GPL_EXTERNAL_DATA model under custom ID "shared-custom"
    opt_in_mgr = ModelManager(models_dir=models_dir, allow_gpl_external_data=True)
    gpl_inst = opt_in_mgr.install_custom_onnx(gpl_src, model_id="shared-custom")

    # 2. Default session (opt-in False) keeps "shared-custom" in _unloaded_custom_entries
    default_mgr = ModelManager(models_dir=models_dir)
    assert any(
        str(raw.get("model_id", "")) == "shared-custom"
        for raw in default_mgr._unloaded_custom_entries
    )

    # overwrite=False MUST reject colliding with the persisted unloaded entry
    with pytest.raises(ContractValidationError, match="already registered"):
        default_mgr.install_custom_onnx(mit_src, model_id="shared-custom", overwrite=False)
    assert any(
        str(raw.get("model_id", "")) == "shared-custom"
        for raw in default_mgr._unloaded_custom_entries
    )

    # Failed overwrite=True MUST restore _unloaded_custom_entries cleanly
    orig_replace = os.replace

    def _boom_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        default_mgr.install_custom_onnx(mit_src, model_id="shared-custom", overwrite=True)
    monkeypatch.setattr(os, "replace", orig_replace)
    assert any(
        str(raw.get("model_id", "")) == "shared-custom"
        for raw in default_mgr._unloaded_custom_entries
    )

    # Successful overwrite=True replaces the persisted model and prunes _unloaded_custom_entries
    mit_inst = default_mgr.install_custom_onnx(mit_src, model_id="shared-custom", overwrite=True)
    assert not any(
        str(raw.get("model_id", "")) == "shared-custom"
        for raw in default_mgr._unloaded_custom_entries
    )
    assert mit_inst.sha256 != gpl_inst.sha256

    reloaded_opt_in = ModelManager(models_dir=models_dir, allow_gpl_external_data=True)
    reloaded_entry = reloaded_opt_in.get_entry("shared-custom")
    assert reloaded_entry.sha256 == mit_inst.sha256
    assert reloaded_entry.weights_tier is ModelLicenseTier.MIT

    # 3. Pass-3 #10: _validate_download_url rejects out-of-range and non-numeric ports
    for bad_port_url in (
        "https://models.example.test:99999/model.onnx",
        "https://models.example.test:abc/model.onnx",
        "https://[::1]:99999/model.onnx",
        "https://models.example.test:-1/model.onnx",
    ):
        with pytest.raises(ContractValidationError, match="Invalid download URL"):
            ModelManager._validate_download_url(
                bad_port_url,
                model_id="bad-port-test",
                allowed_schemes=frozenset({"https"}),
            )

    # Also verify download_model raises ContractValidationError (not http.client.InvalidURL)
    bad_ref = ModelCheckpointRef(
        model_id="bad-port-download",
        filename="bad_port_download.onnx",
        sha256=_sha256_bytes(b"unused"),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    default_mgr.register_model(
        bad_ref,
        download_url="https://models.example.test:99999/model.onnx",
    )
    with pytest.raises(ContractValidationError, match="Invalid download URL"):
        default_mgr.download_model("bad-port-download")

    # 4. Pass-4 #2: Malformed IPv6 redirect URL raises ContractValidationError (not raw ValueError)
    import io
    import urllib.request
    from http.client import HTTPMessage

    opener = ModelManager._build_url_opener(
        model_id="bad-redirect-test",
        allowed_schemes=frozenset({"https"}),
        allow_insecure_schemes=False,
    )
    raw_handlers: object = getattr(opener, "handlers", ())
    assert isinstance(raw_handlers, list)
    redirect_handlers = [
        h for h in raw_handlers if isinstance(h, urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    rh = redirect_handlers[0]
    req = urllib.request.Request("https://models.example.test/start.onnx")
    for bad_loc in ("https://[::1/bad.onnx", "//[::1/bad.onnx", "http://[invalid]/a.onnx"):
        headers = HTTPMessage()
        headers["Location"] = bad_loc
        with pytest.raises(ContractValidationError, match="Invalid redirect URL"):
            rh.http_error_302(req, io.BytesIO(b""), 302, "Found", headers)


def test_builtin_onnx_models_have_verified_https_urls_and_inference_profiles(
    tmp_path: Path,
) -> None:
    """All default Track-B ONNX checkpoints have real HTTPS URLs, profiles, and pack wiring."""
    from mashup_studio.model_manager import (
        RECOMMENDED_PACK_MODEL_IDS,
        ModelInferenceProfile,
    )

    mgr = ModelManager(models_dir=tmp_path / "models")
    entries = {e.model_id: e for e in mgr.list_models()}

    # Best-of-the-best Track-B ONNX entries are present and ONNX Runtime ready
    for mid in (
        "scnet-4stem-onnx",
        "kim-mel-band-roformer-vocals",
        "kim-vocal-2-mdx",
        "uvr-mdx-net-voc-ft",
        "kuielab-mdx-net-vocals",
        "cpjku-beat-this-small0",
        "cpjku-beat-this-final0",
        "uvr-mdx-net-inst-hq-3",
        "uvr-mdxnet-kara-2",
    ):
        assert mid in entries
        ent = entries[mid]
        assert ent.is_onnx_runtime_ready is True
        assert ent.has_download_url is True
        assert ent.download_url is not None
        assert ent.download_url.startswith("https://")

    # Recommended pack contains exclusively default-tier ONNX-ready downloadable models
    assert len(RECOMMENDED_PACK_MODEL_IDS) >= 5
    for mid in RECOMMENDED_PACK_MODEL_IDS:
        ent = entries[mid]
        assert ent.is_onnx_runtime_ready is True
        assert ent.has_download_url is True

    # SCNet 4-stem profile uses rectangular ortho STFT + scalar standardization at 44.1 kHz
    scnet = entries["scnet-4stem-onnx"]
    assert scnet.output_stems == (StemKind.DRUMS, StemKind.BASS, StemKind.OTHER, StemKind.VOCALS)
    assert scnet.inference_profile is not None
    assert scnet.inference_profile.model_sample_rate_hz == 44_100
    assert scnet.inference_profile.stft_window == "rect"
    assert scnet.inference_profile.stft_normalized is True
    assert scnet.inference_profile.stft_standardize is True

    # Karaoke 2 profile marks invert_primary_output=True and n_fft=5120
    kara2 = entries["uvr-mdxnet-kara-2"]
    assert kara2.inference_profile is not None
    assert kara2.inference_profile.n_fft == 5_120
    assert kara2.inference_profile.invert_primary_output is True

    # Invalid ModelInferenceProfile parameters are rejected cleanly
    with pytest.raises(ContractValidationError, match="stft_window"):
        ModelInferenceProfile(stft_window="blackman")
    with pytest.raises(ContractValidationError, match="n_fft"):
        ModelInferenceProfile(n_fft=2049)


# ---------------------------------------------------------------------------
# Slice B Regression Tests (B-MM-1 .. B-MM-6)
# ---------------------------------------------------------------------------


def test_b_mm_1_persisted_custom_models_cannot_hijack_builtin_id_or_filename(
    tmp_path: Path,
) -> None:
    """B-MM-1: custom_models.json cannot override built-in IDs or collide filenames."""
    import json

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    legit_sha = _sha256_bytes(b"legit-custom-weights")
    bogus_sha = _sha256_bytes(b"hijack-weights")
    tampered = [
        # 1. Attempt to hijack default MIT built-in ID
        {
            "model_id": "scnet-4stem-onnx",
            "filename": "hijacked_scnet.onnx",
            "sha256": bogus_sha,
            "code_license": "MIT",
            "weights_tier": "mit",
            "display_name": "Hijacked SCNet",
            "family": "custom_onnx",
            "task": "multi_stem_4",
        },
        # 2. Attempt to hijack opt-in built-in ID
        {
            "model_id": "anvuew-dereverb-mel-band-roformer",
            "filename": "hijacked_anvuew.onnx",
            "sha256": bogus_sha,
            "code_license": "MIT",
            "weights_tier": "gpl_external_data",
            "display_name": "Hijacked Anvuew",
            "family": "custom_onnx",
            "task": "dereverb",
        },
        # 3. Attempt case-insensitive filename collision with built-in scnet_cpu.onnx
        {
            "model_id": "sneaky-filename-collider",
            "filename": "SCNET_CPU.ONNX",
            "sha256": bogus_sha,
            "code_license": "MIT",
            "weights_tier": "mit",
            "display_name": "Collider",
            "family": "custom_onnx",
            "task": "vocal_separation",
        },
        # 4. Legitimate custom entry must still load cleanly
        {
            "model_id": "legit-custom-onnx",
            "filename": "legit_custom.onnx",
            "sha256": legit_sha,
            "code_license": "MIT",
            "weights_tier": "mit",
            "display_name": "Legit Custom",
            "family": "custom_onnx",
            "task": "vocal_separation",
        },
        # 5. Case-insensitive collision against earlier legit custom entry must be skipped
        {
            "model_id": "duplicate-custom-filename",
            "filename": "LEGIT_CUSTOM.ONNX",
            "sha256": bogus_sha,
            "code_license": "MIT",
            "weights_tier": "mit",
            "display_name": "Dup Custom",
            "family": "custom_onnx",
            "task": "vocal_separation",
        },
    ]
    (models_dir / "custom_models.json").write_text(json.dumps(tampered), encoding="utf-8")

    mgr = ModelManager(models_dir=models_dir, allow_gpl_external_data=True)
    builtin_scnet = next(e for e in BUILTIN_MODEL_CATALOG if e.model_id == "scnet-4stem-onnx")
    builtin_anvuew = next(
        e for e in BUILTIN_MODEL_CATALOG if e.model_id == "anvuew-dereverb-mel-band-roformer"
    )
    assert mgr.get_entry("scnet-4stem-onnx").sha256 == builtin_scnet.sha256
    assert mgr.get_entry("scnet-4stem-onnx").filename == builtin_scnet.filename
    assert mgr.get_entry("anvuew-dereverb-mel-band-roformer").sha256 == builtin_anvuew.sha256
    assert mgr.get_entry("legit-custom-onnx").sha256 == legit_sha
    with pytest.raises(KeyError):
        mgr.get_entry("sneaky-filename-collider")
    with pytest.raises(KeyError):
        mgr.get_entry("duplicate-custom-filename")


def test_b_mm_2_verified_receipts_merge_auto_reload_concurrency_and_readonly(
    tmp_path: Path,
) -> None:
    """B-MM-2: Concurrent receipt read-merge-write, auto-reload on change, and read-only dirs."""
    import concurrent.futures
    import json
    import os
    import stat

    models_dir = tmp_path / "models"
    payload_a = b"model-a-payload-bytes"
    payload_b = b"model-b-payload-bytes"
    ref_a = ModelCheckpointRef(
        model_id="concurrent-a",
        filename="concurrent_a.onnx",
        sha256=_sha256_bytes(payload_a),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    ref_b = ModelCheckpointRef(
        model_id="concurrent-b",
        filename="concurrent_b.onnx",
        sha256=_sha256_bytes(payload_b),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )

    mgr_a = ModelManager(models_dir=models_dir)
    mgr_b = ModelManager(models_dir=models_dir)
    for mgr in (mgr_a, mgr_b):
        mgr.register_model(ref_a)
        mgr.register_model(ref_b)

    mgr_a.download_model("concurrent-a", downloader=lambda _e, dst: dst.write_bytes(payload_a))
    # mgr_b has NOT reloaded yet; writing receipt for model B must merge (not clobber model A)
    mgr_b.download_model("concurrent-b", downloader=lambda _e, dst: dst.write_bytes(payload_b))

    on_disk = json.loads(mgr_a.verified_receipts_path.read_text(encoding="utf-8"))
    assert "concurrent_a.onnx" in on_disk
    assert "concurrent_b.onnx" in on_disk

    # Auto-reload when receipt file changes on disk
    assert mgr_a.has_valid_verification_receipt("concurrent-b") is True
    assert mgr_b.has_valid_verification_receipt("concurrent-a") is True

    # Explicit reload_verified_receipts reflects external deletion
    mgr_a.verified_receipts_path.unlink()
    mgr_a.reload_verified_receipts()
    assert mgr_a.has_valid_verification_receipt("concurrent-a") is False

    # Multi-threaded concurrent verification preserves all receipts atomically
    refs = []
    for idx in range(6):
        data = f"threaded-model-{idx}".encode()
        ref = ModelCheckpointRef(
            model_id=f"thread-model-{idx}",
            filename=f"thread_model_{idx}.onnx",
            sha256=_sha256_bytes(data),
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        (models_dir / ref.filename).write_bytes(data)
        refs.append(ref)

    def _verify_one(ref: ModelCheckpointRef) -> bool:
        local_mgr = ModelManager(models_dir=models_dir)
        local_mgr.register_model(ref)
        local_mgr.verify_installed(ref.model_id)
        return local_mgr.has_valid_verification_receipt(ref.model_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_verify_one, refs))
    assert all(results)
    final_disk = json.loads(mgr_a.verified_receipts_path.read_text(encoding="utf-8"))
    for ref in refs:
        assert ref.filename in final_disk

    # Read-only models_dir is tolerated gracefully on reload, receipt check, and verify
    if os.geteuid() != 0:
        orig_mode = stat.S_IMODE(models_dir.stat().st_mode)
        models_dir.chmod(0o555)
        try:
            ro_mgr = ModelManager(models_dir=models_dir)
            ro_mgr.register_model(refs[0])
            ro_mgr.reload_verified_receipts()
            assert ro_mgr.has_valid_verification_receipt(refs[0].model_id) is True
            ro_mgr.verify_installed(refs[0].model_id)
        finally:
            models_dir.chmod(orig_mode)


def test_b_mm_3_stale_receipts_cleared_on_all_failure_and_replacement_paths(
    tmp_path: Path,
) -> None:
    """B-MM-3: Stale receipts cleared on missing/0-byte verify, download fail, overwrite."""
    import json

    models_dir = tmp_path / "models"
    mgr = ModelManager(models_dir=models_dir)
    payload = b"valid-model-weights-v1"
    ref = ModelCheckpointRef(
        model_id="receipt-clear-test",
        filename="receipt_clear.onnx",
        sha256=_sha256_bytes(payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref)

    def _receipt_keys() -> set[str]:
        if not mgr.verified_receipts_path.is_file():
            return set()
        return set(json.loads(mgr.verified_receipts_path.read_text(encoding="utf-8")).keys())

    # 1. Missing file in verify_installed clears stale receipt
    inst = mgr.download_model(ref.model_id, downloader=lambda _e, dst: dst.write_bytes(payload))
    assert "receipt_clear.onnx" in _receipt_keys()
    inst.path.unlink()
    with pytest.raises(CacheIntegrityError, match="not installed"):
        mgr.verify_installed(ref.model_id)
    assert "receipt_clear.onnx" not in _receipt_keys()

    # 2. 0-byte file in verify_installed clears stale receipt
    inst = mgr.download_model(ref.model_id, downloader=lambda _e, dst: dst.write_bytes(payload))
    assert "receipt_clear.onnx" in _receipt_keys()
    inst.path.write_bytes(b"")
    with pytest.raises(CacheIntegrityError, match="empty"):
        mgr.verify_installed(ref.model_id, remove_corrupted=False)
    assert "receipt_clear.onnx" not in _receipt_keys()

    # 3. Missing & 0-byte files in verify_all_installed clear stale receipts
    inst = mgr.download_model(ref.model_id, downloader=lambda _e, dst: dst.write_bytes(payload))
    inst.path.write_bytes(b"")
    audit_zero = mgr.verify_all_installed(remove_corrupted=False)
    assert audit_zero[ref.model_id].verified is False
    assert "receipt_clear.onnx" not in _receipt_keys()

    inst = mgr.download_model(
        ref.model_id,
        downloader=lambda _e, dst: dst.write_bytes(payload),
        overwrite=True,
    )
    assert "receipt_clear.onnx" in _receipt_keys()
    inst.path.unlink()
    mgr.verify_all_installed()
    assert "receipt_clear.onnx" not in _receipt_keys()

    # 4. Corrupt and 0-byte existing file in download_model(overwrite=False) clear stale receipt
    for bad_bytes in (b"corrupted-data", b""):
        inst = mgr.download_model(
            ref.model_id,
            downloader=lambda _e, dst: dst.write_bytes(payload),
            overwrite=True,
        )
        assert "receipt_clear.onnx" in _receipt_keys()
        inst.path.write_bytes(bad_bytes)

        def _failing_dl(_e: ModelCatalogEntry, _dst: Path) -> None:
            raise MashupStudioError("network down")

        with pytest.raises(MashupStudioError, match="network down"):
            mgr.download_model(ref.model_id, downloader=_failing_dl, overwrite=False)
        assert "receipt_clear.onnx" not in _receipt_keys()

    # 5. register_model(overwrite=True) with changed sha256 or filename clears stale receipt
    mgr.download_model(
        ref.model_id,
        downloader=lambda _e, dst: dst.write_bytes(payload),
        overwrite=True,
    )
    assert "receipt_clear.onnx" in _receipt_keys()
    ref_v2 = ModelCheckpointRef(
        model_id=ref.model_id,
        filename=ref.filename,
        sha256=_sha256_bytes(b"different-sha-v2"),
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref_v2, overwrite=True)
    assert "receipt_clear.onnx" not in _receipt_keys()

    # 6. install_custom_onnx(overwrite=True) with new filename clears old receipt & unlinks old file
    src_old = tmp_path / "custom_old.onnx"
    src_new = tmp_path / "custom_new.onnx"
    src_old.write_bytes(b"old-custom-onnx-bytes")
    src_new.write_bytes(b"new-custom-onnx-bytes")

    old_inst = mgr.install_custom_onnx(src_old, model_id="custom-replace", overwrite=True)
    assert old_inst.path.is_file()
    assert old_inst.entry.filename in _receipt_keys()

    new_inst = mgr.install_custom_onnx(src_new, model_id="custom-replace", overwrite=True)
    assert new_inst.entry.filename != old_inst.entry.filename
    assert new_inst.path.is_file()
    assert not old_inst.path.exists()
    assert old_inst.entry.filename not in _receipt_keys()
    assert new_inst.entry.filename in _receipt_keys()


def test_b_mm_4_has_valid_verification_receipt_enforces_track_b_opt_in_tiers(
    tmp_path: Path,
) -> None:
    """B-MM-4: has_valid_verification_receipt rejects non-opted-in and unknown models."""
    models_dir = tmp_path / "models"
    gpl_payload = b"opt-in-gpl-external-data"
    unstated_payload = b"opt-in-unstated-weights"
    gpl_ref = ModelCheckpointRef(
        model_id="optin-gpl-receipt",
        filename="optin_gpl.onnx",
        sha256=_sha256_bytes(gpl_payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.GPL_EXTERNAL_DATA,
    )
    unstated_ref = ModelCheckpointRef(
        model_id="optin-unstated-receipt",
        filename="optin_unstated.onnx",
        sha256=_sha256_bytes(unstated_payload),
        code_license="MIT",
        weights_tier=ModelLicenseTier.UNSTATED_VERIFY,
    )

    opt_in_mgr = ModelManager(
        models_dir=models_dir,
        allow_gpl_external_data=True,
        allow_unstated_verify=True,
    )
    opt_in_mgr.register_model(gpl_ref)
    opt_in_mgr.register_model(unstated_ref)
    opt_in_mgr.download_model(
        gpl_ref.model_id, downloader=lambda _e, dst: dst.write_bytes(gpl_payload)
    )
    opt_in_mgr.download_model(
        unstated_ref.model_id, downloader=lambda _e, dst: dst.write_bytes(unstated_payload)
    )
    assert opt_in_mgr.has_valid_verification_receipt(gpl_ref.model_id) is True
    assert opt_in_mgr.has_valid_verification_receipt(unstated_ref.model_id) is True

    # Also test built-in opt-in models present in default manager's _catalog
    builtin_gpl = next(
        e for e in BUILTIN_MODEL_CATALOG if e.weights_tier is ModelLicenseTier.GPL_EXTERNAL_DATA
    )
    builtin_unstated = next(
        e for e in BUILTIN_MODEL_CATALOG if e.weights_tier is ModelLicenseTier.UNSTATED_VERIFY
    )
    for entry in (builtin_gpl, builtin_unstated):
        dest = models_dir / entry.filename
        dest.write_bytes(b"placeholder-bytes")
        opt_in_mgr._record_verified_receipt(entry, dest)

    default_mgr = ModelManager(models_dir=models_dir)
    assert default_mgr.has_valid_verification_receipt(builtin_gpl.model_id) is False
    assert default_mgr.has_valid_verification_receipt(builtin_unstated.model_id) is False
    assert default_mgr.has_valid_verification_receipt("unknown-model-id") is False
    assert default_mgr.has_valid_verification_receipt("") is False


def test_b_mm_5_streaming_sha256_with_stat_eliminates_toctou(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B-MM-5: _compute_streaming_sha256_with_stat and download_model pass fstat to receipt."""
    import os

    from mashup_studio.model_manager import _compute_streaming_sha256_with_stat

    models_dir = tmp_path / "models"
    payload = b"fstat-receipt-consistency-payload"
    sample_file = tmp_path / "sample.onnx"
    sample_file.write_bytes(payload)
    digest, st = _compute_streaming_sha256_with_stat(sample_file)
    assert digest == _sha256_bytes(payload)
    assert isinstance(st, os.stat_result)
    assert st.st_size == len(payload)

    mgr = ModelManager(models_dir=models_dir)
    ref = ModelCheckpointRef(
        model_id="toctou-free-model",
        filename="toctou_free.onnx",
        sha256=digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref)

    seen_stats: list[os.stat_result | None] = []
    orig_record = mgr._record_verified_receipt

    def _spy_record(
        entry: ModelCatalogEntry,
        path: Path,
        *,
        stat_result: os.stat_result | None = None,
    ) -> None:
        seen_stats.append(stat_result)
        orig_record(entry, path, stat_result=stat_result)

    monkeypatch.setattr(mgr, "_record_verified_receipt", _spy_record)
    mgr.download_model(ref.model_id, downloader=lambda _e, dst: dst.write_bytes(payload))
    mgr.verify_installed(ref.model_id)
    assert len(seen_stats) == 2
    assert all(isinstance(s, os.stat_result) and s.st_size == len(payload) for s in seen_stats)
    assert mgr.has_valid_verification_receipt(ref.model_id) is True


def test_b_mm_6_rejects_non_finite_compensate_and_approx_size_mb() -> None:
    """B-MM-6: NaN/Inf rejected on ModelInferenceProfile.compensate and approx_size_mb."""
    from mashup_studio.model_manager import ModelInferenceProfile

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ContractValidationError, match="compensate"):
            ModelInferenceProfile(compensate=bad_val)

        ref = ModelCheckpointRef(
            model_id="finite-check-model",
            filename="finite_check.onnx",
            sha256=_sha256_bytes(b"weights"),
            code_license="MIT",
            weights_tier=ModelLicenseTier.MIT,
        )
        with pytest.raises(ContractValidationError, match="approx_size_mb"):
            ModelCatalogEntry(
                checkpoint=ref,
                display_name="Finite Check",
                family="custom_onnx",
                task=ModelTask.VOCAL_SEPARATION,
                approx_size_mb=bad_val,
            )


def test_p2_b_1_fsync_and_download_use_writable_rplusb_single_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-B-1: _fsync_and_stat_path & download_model open 'r+b' (Windows-safe) in one pass."""
    import os
    from pathlib import Path as _Path
    from typing import Any

    payload = b"track-b-fsync-rplusb-payload" * 32
    expected_digest = _sha256_bytes(payload)
    sample = tmp_path / "checkpoint.onnx"
    sample.write_bytes(payload)

    fsync_modes: list[str] = []
    orig_path_open: Any = _Path.open
    orig_fsync = os.fsync
    fd_modes: dict[int, str] = {}

    def _spy_open(self_path: _Path, mode: str = "r", *args: object, **kwargs: object) -> object:
        fh = orig_path_open(self_path, mode, *args, **kwargs)
        fd_modes[fh.fileno()] = mode
        return fh

    def _spy_fsync(fd: int) -> None:
        fsync_modes.append(fd_modes.get(fd, "<unknown>"))
        orig_fsync(fd)

    monkeypatch.setattr(_Path, "open", _spy_open)
    monkeypatch.setattr(os, "fsync", _spy_fsync)

    st = ModelManager._fsync_and_stat_path(sample)
    assert st.st_size == len(payload)
    assert fsync_modes == ["r+b"]
    assert sample.read_bytes() == payload

    fsync_modes.clear()
    digest, st2 = ModelManager._fsync_hash_and_stat_path(sample)
    assert digest == expected_digest
    assert st2.st_size == len(payload)
    assert fsync_modes == ["r+b"]
    assert sample.read_bytes() == payload

    # download_model must verify SHA-256, fsync, and capture stat receipt via one r+b open
    models_dir = tmp_path / "models"
    mgr = ModelManager(models_dir=models_dir)
    ref = ModelCheckpointRef(
        model_id="win-fsync-model",
        filename="win_fsync.onnx",
        sha256=expected_digest,
        code_license="MIT",
        weights_tier=ModelLicenseTier.MIT,
    )
    mgr.register_model(ref)

    fsync_modes.clear()
    installed = mgr.download_model(
        ref.model_id,
        downloader=lambda _e, dst: dst.write_bytes(payload),
    )
    assert installed.sha256 == expected_digest
    assert installed.size_bytes == len(payload)
    assert "r+b" in fsync_modes
    assert "rb" not in fsync_modes
    assert mgr.has_valid_verification_receipt(ref.model_id) is True
