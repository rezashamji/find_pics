#!/usr/bin/env bash
# Build the iPhone app (RELEASE) WITH the increased-memory-limit entitlement and install it on the connected iPhone.
#
# Why (MAC 10-09 21:40, after three days of 0xe8008015 refusals): installd checks the signature's entitlements against
# the EMBEDDED provisioning profile, and Xcode only puts an entitlement in the profile when the target asks for it. A
# .swiftpm (AppleProductTypes) cannot declare one in Package.swift, and re-signing the .app afterwards (this script's old
# approach) is refused. What works: enable "Increased Memory Limit" on the App ID (developer.apple.com, paid team) AND
# pass an entitlements file to xcodebuild, so automatic signing requests a profile that carries it.
# Always RELEASE: Debug is ~85x slower on the Swift pixel loops (MAC 10-07 14:46), which ruins every timing.
# Usage (Mac): bash scripts/build_device_entitled.sh [device-UDID]
set -euo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPTS/../ios/FindPicsApp.swiftpm"
ENT=".entitlements/findpics.entitlements"
[ -f "$ENT" ] || { echo "ERROR: $ENT missing"; exit 1; }

echo "== building Release for device with $ENT =="
# `| tail -3` here swallowed every compile error (Mac 11-06: a build failed and the log showed only
# "** BUILD FAILED **", which cost a round trip to find two one-line type errors). Keep the whole log, print the
# errors, and fail on xcodebuild's own status - not on tail's.
mkdir -p ../../data/build_logs
LOG="$(cd ../../data/build_logs && pwd)/device_build.log"
# Developer tools (next_query.txt, -runQueries, memcheck.txt, Model menu, Self-check) are compiled in ONLY with
# -D FINDPICS_DEV (Sources/DevTools.swift). This script is the Mac's measurement build, so it passes the flag.
# FINDPICS_STORE=1 leaves it out: the exact app a TestFlight / App Store user gets, for a first-run test.
DEVFLAG="OTHER_SWIFT_FLAGS=\$(inherited) -DFINDPICS_DEV"
if [ "${FINDPICS_STORE:-0}" = "1" ]; then DEVFLAG="OTHER_SWIFT_FLAGS=\$(inherited)"; echo "== STORE build: no developer tools =="; fi
set +e
xcodebuild -scheme "find pics" -configuration Release -destination 'generic/platform=iOS' \
  -allowProvisioningUpdates CODE_SIGN_ENTITLEMENTS="$ENT" "$DEVFLAG" build > "$LOG" 2>&1
RC=$?
set -e
grep -E "error:" "$LOG" | sort -u | head -30 || true
tail -3 "$LOG"
[ "$RC" -eq 0 ] || { echo "ERROR: xcodebuild exited $RC (full log: $LOG)"; exit "$RC"; }

# NEWEST build across both DerivedData names: Xcode 27 builds into FindPicsApp-<hash>, older Xcode into
# FindPicsApp.swiftpm-<hash>; "head -1" picked the stale 11-23 app and installed it twice (12-18 04:20).
APP=$(ls -dt "$HOME/Library/Developer/Xcode/DerivedData/FindPicsApp"*/Build/Products/Release-iphoneos/"find pics.app" \
        2>/dev/null | head -1)
[ -n "$APP" ] || { echo "ERROR: built .app not found"; exit 1; }
echo "== built: $APP =="

echo "== verify: signature and embedded profile both carry increased-memory-limit =="
codesign -d --entitlements :- "$APP" 2>/dev/null | grep -q "increased-memory-limit" || { echo "ERROR: not in signature"; exit 1; }
security cms -D -i "$APP/embedded.mobileprovision" 2>/dev/null | grep -q "increased-memory-limit" \
  || { echo "ERROR: not in the embedded profile (is the capability enabled on the App ID?)"; exit 1; }
echo "OK"
if [ "${FINDPICS_STORE:-0}" = "1" ]; then bash "$SCRIPTS/check_store_bundle.sh" "$APP" || exit 1; fi

# Pull the UDID by its SHAPE, not by column number: `devicectl list devices` leaves Hostname empty and the Name
# column holds spaces ("Reza's iPhone"), so $3 landed on the literal "(UDID)" label and the install failed (10-11 21:16).
UDID="${1:-$(xcrun devicectl list devices 2>/dev/null | grep -i iphone | grep -iE "connected|available" | grep -iv simulated \
             | grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)}"
[ -n "$UDID" ] || { echo "No connected iPhone found; install later with: xcrun devicectl device install app --device <UDID> \"$APP\""; exit 0; }
echo "== installing on $UDID =="
xcrun devicectl device install app --device "$UDID" "$APP"
echo "Installed. Launch normally (no -runQuery / -selfCheck / -localSizes), or indexing will not run."
