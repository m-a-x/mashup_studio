#!/usr/bin/env bash
# Sign, package (.dmg), notarize, and staple Mashup Studio for macOS Apple Silicon (arm64).
#
# Performs bottom-up Developer ID code signing with Hardened Runtime (--options runtime)
# and secure timestamp (--timestamp) across every nested .dylib, .so, .framework, and
# executable inside the multi-file .app bundle, then builds a signed .dmg, submits it
# to Apple's notarytool service (--wait), and staples the notarization ticket.
#
# Required environment variables (unless --dry-run is supplied):
#   DEVELOPER_ID_APP        e.g. "Developer ID Application: Example Audio Inc. (TEAMID1234)"
#   NOTARY_KEYCHAIN_PROFILE Keychain profile created via `xcrun notarytool store-credentials`
#
# Usage:
#   ./packaging/macos/sign_and_notarize.sh [--dry-run] <path/to/Mashup Studio.app> <path/to/MashupStudio-arm64.dmg>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENTITLEMENTS_PLIST="${ENTITLEMENTS_PLIST:-${SCRIPT_DIR}/entitlements.plist}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: sign_and_notarize.sh [--dry-run] <app_bundle.app> <output.dmg>

Environment variables:
  DEVELOPER_ID_APP         Apple Developer ID Application signing identity
  NOTARY_KEYCHAIN_PROFILE  xcrun notarytool keychain profile name
  ENTITLEMENTS_PLIST       Path to entitlements.plist (defaults to sibling file)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -ne 2 ]]; then
    usage >&2
    exit 2
fi

APP_BUNDLE="${1%/}"
DMG_PATH="$2"
DEVELOPER_ID_APP="${DEVELOPER_ID_APP:-}"
NOTARY_KEYCHAIN_PROFILE="${NOTARY_KEYCHAIN_PROFILE:-}"

if [[ -z "$APP_BUNDLE" ]]; then
    echo "ERROR: App bundle path must not be empty." >&2
    exit 2
fi

if [[ ! -f "$ENTITLEMENTS_PLIST" ]]; then
    echo "ERROR: Entitlements plist not found: $ENTITLEMENTS_PLIST" >&2
    exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if [[ ! -d "$APP_BUNDLE" ]]; then
        echo "ERROR: App bundle directory not found: $APP_BUNDLE" >&2
        exit 1
    fi
    if [[ -z "$DEVELOPER_ID_APP" ]]; then
        echo "ERROR: DEVELOPER_ID_APP must be set (e.g. 'Developer ID Application: ...')." >&2
        exit 1
    fi
    if [[ -z "$NOTARY_KEYCHAIN_PROFILE" ]]; then
        echo "ERROR: NOTARY_KEYCHAIN_PROFILE must be set for xcrun notarytool." >&2
        exit 1
    fi
else
    DEVELOPER_ID_APP="${DEVELOPER_ID_APP:-Developer ID Application: DRY-RUN}"
    NOTARY_KEYCHAIN_PROFILE="${NOTARY_KEYCHAIN_PROFILE:-mashup-notary-profile}"
fi

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

sign_library() {
    local target="$1"
    run_cmd codesign \
        --force \
        --options runtime \
        --timestamp \
        --sign "$DEVELOPER_ID_APP" \
        "$target"
}

sign_executable() {
    local target="$1"
    run_cmd codesign \
        --force \
        --options runtime \
        --timestamp \
        --entitlements "$ENTITLEMENTS_PLIST" \
        --sign "$DEVELOPER_ID_APP" \
        "$target"
}

echo "==> Step 1: Signing nested .dylib, .so, and .framework binaries inside ${APP_BUNDLE}"
if [[ -d "$APP_BUNDLE" ]]; then
    # Sign shared libraries (.dylib and Python C-extension .so modules) deepest-first without entitlements
    while IFS= read -r -d '' bin_path; do
        sign_library "$bin_path"
    done < <(
        find "$APP_BUNDLE" -depth -type f \( -name "*.dylib" -o -name "*.so" \) -print0
    )

    # Sign nested Mach-O binaries inside Contents (including 0644 extensionless framework
    # libraries under *.framework/Versions/A/*; entitlements ONLY for executables, never libs)
    while IFS= read -r -d '' mach_path; do
        file_desc="$(file -b "$mach_path")"
        if [[ "$file_desc" == *"Mach-O"* && "$file_desc" == *"executable"* ]]; then
            sign_executable "$mach_path"
        elif [[ "$file_desc" == *"Mach-O"* ]]; then
            sign_library "$mach_path"
        fi
    done < <(
        find "$APP_BUNDLE/Contents" -depth -type f ! -name "*.dylib" ! -name "*.so" -print0
    )

    # Sign nested helper bundles (.app, .xpc, .plugin, .bundle) deepest-first BEFORE
    # signing enclosing .framework bundles and the outer .app bundle.
    while IFS= read -r -d '' nested_bundle; do
        if [[ "$nested_bundle" == *.app || "$nested_bundle" == *.xpc ]]; then
            sign_executable "$nested_bundle"
        else
            sign_library "$nested_bundle"
        fi
    done < <(
        find "$APP_BUNDLE/Contents" -depth -type d \
            \( -name "*.app" -o -name "*.xpc" -o -name "*.plugin" -o -name "*.bundle" \) -print0
    )

    # Sign nested .framework bundles after their internal binaries and helper bundles (no app entitlements)
    while IFS= read -r -d '' fw_path; do
        sign_library "$fw_path"
    done < <(
        find "$APP_BUNDLE" -depth -type d -name "*.framework" -print0
    )
else
    echo "    (dry-run: app bundle not yet built on disk; nested binary scan skipped)"
fi

echo "==> Step 2: Signing top-level .app bundle with Hardened Runtime"
sign_executable "$APP_BUNDLE"

echo "==> Step 3: Verifying strict deep signature on ${APP_BUNDLE}"
run_cmd codesign --verify --deep --strict --verbose=2 "$APP_BUNDLE"

echo "==> Step 4: Creating signed Apple Silicon DMG at ${DMG_PATH}"
STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mashup-dmg-stage.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$(dirname "$DMG_PATH")"
    ditto "$APP_BUNDLE" "$STAGING_DIR/$(basename "$APP_BUNDLE")"
    ln -s /Applications "$STAGING_DIR/Applications"
fi

run_cmd hdiutil create \
    -volname "Mashup Studio" \
    -srcfolder "$STAGING_DIR" \
    -ov \
    -format UDZO \
    "$DMG_PATH"

run_cmd codesign \
    --force \
    --timestamp \
    --sign "$DEVELOPER_ID_APP" \
    "$DMG_PATH"

echo "==> Step 5: Submitting ${DMG_PATH} to Apple notarytool (--wait)"
run_cmd xcrun notarytool submit "$DMG_PATH" \
    --keychain-profile "$NOTARY_KEYCHAIN_PROFILE" \
    --wait

echo "==> Step 6: Stapling and validating notarization ticket"
run_cmd xcrun stapler staple "$DMG_PATH"
run_cmd xcrun stapler validate "$DMG_PATH"
run_cmd spctl --assess --type open --context context:primary-signature --verbose "$DMG_PATH"

echo "==> Done: Signed, notarized, and stapled ${DMG_PATH}"
