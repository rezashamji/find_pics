#!/usr/bin/env bash
# Fail if a built find pics .app contains something that must not ship in a store build.
# Usage: bash scripts/check_store_bundle.sh "/path/to/find pics.app"
set -uo pipefail
APP="${1:?usage: check_store_bundle.sh <path to find pics.app>}"
BIN="$APP/find pics"
bad=0
# 1. the non-commercial test face (DigiFace-1M render) and the dev-only face model
for f in face.png face_buffalo_l.mlpackage; do
  if find "$APP" -name "$f" | grep -q .; then echo "FAIL: $f is in the bundle (non-commercial data/model)"; bad=1; fi
done
# 2. developer tools compiled out (DevTools.swift: only -DFINDPICS_DEV or Debug builds have them)
for s in next_query.txt memcheck.txt "Run self-check" "#foodnotion"; do
  if strings -a "$BIN" | grep -q -F -- "$s"; then echo "FAIL: developer string '$s' is in the binary (built with FINDPICS_DEV?)"; bad=1; fi
done
# 3. required store pieces
[ -f "$APP/PrivacyInfo.xcprivacy" ] || { echo "FAIL: PrivacyInfo.xcprivacy missing"; bad=1; }
plutil -extract ITSAppUsesNonExemptEncryption raw "$APP/Info.plist" 2>/dev/null | grep -q false || { echo "FAIL: ITSAppUsesNonExemptEncryption not false"; bad=1; }
echo "MinimumOSVersion: $(plutil -extract MinimumOSVersion raw "$APP/Info.plist" 2>/dev/null)"
if [ "$bad" -eq 0 ]; then echo "OK: store bundle checks passed"; else exit 1; fi
