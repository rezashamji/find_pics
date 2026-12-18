# find pics: where things stand (updated 2026-12-18)

This is the one current status page. PLAN.md (last updated 10-16), MORNING_REPORT.md (10-04) and the older parts of
README.md are history; where they disagree with this page, this page wins. Day-by-day detail is in JOURNAL.md, and the
cluster <-> Mac task queue is docs/MAC_INBOX.md (its OPEN section is stale; this page is the live list).

New to the project? Read ../HANDOFF.md first (written 11-23 + 12-18): goals, mechanism, conventions, Reza's
preferences, the Slurm and device rules, and where the old Claude conversations are. Then come back here.

## Night of 12-18 (one session now does both halves; details in JOURNAL.md 12-18)
- **Head-to-head vs Apple Photos, first read** (10 fixed queries, top 12, labelled from the mirrored screen - not blind,
  below the 900 px bar): everyday queries 1-5 find pics 54/60 right vs Apple 35/60, all answered in 17-78 s with no
  judge. Apple wins "the whiteboard with the diagram" (7 vs 3), near-tie on passport/ID (6 vs 5), returns nothing for
  heavier-vs-fit, tired (0/2) and the dumplings night. The 10-10 stop rule does NOT fire. Reza still has to label
  6-10 where only he knows the answer (which whiteboard, which night, his weight history).
- **LOOK quality, RESULTS 73**: a single look keeps the top half by rank (about 50% kept whatever the judge says). Tested on 32 public people with blind eye labels: no cut and no new wording (3 tried) finds 'tired' (top-1 right 2 / 2 / 1 / 1 of 32; bar 13). Nothing adopted; the 4B judge does not see tiredness at this resolution. Needs Reza's own labels; 'heavier' camera-angle bias untested.
- **Person LOOK searches were broken** (never loaded the photo judge: "Judge Code=1", 0 photos judged). Fixed.
  "Look tired": first answer 1,187 s, 2.74 s/photo; 240 of 480 judged kept - the cut looks lax (4/12 right).
  **The flagship "me looking heavier vs me looking fit" produced albums for the first time** (38 min cold, ~9 min warm;
  57-58 / 60); the heavier top 9 look driven by camera angle.
- **Locked phone**: under iPhone Mirroring the app is foreground and MLX runs (0.97 s/photo, thermal serious).
  Not a product answer, but the Mac can fill Reza's own library overnight: 6,366 written 12-18, now 9,000 of 149,890
  described (6.0%, was 1.8%).
- Batching the writer, measured on the Mac (mlx-vlm): 2.11x at 8 photos per call; ~1.5-2x expected on the phone.
  Needs batched VLM generation in mlx-swift-lm.

## LOOK PAIRS FROM EXAMPLE PHOTOS (built 12-18 evening; NOTHING MEASURED on Reza's library yet)
- Why: "heavier vs fit" came out "tragic" (heavier: FaceTime screenshots, parents, close-up faces). A 4B judge sees one
  red-box crop and cannot compare a person with themselves; many crops are faces with no body.
- What: after a look-pair search a button "Teach it with example photos" opens a sheet: pick ~3 photos per look. Saved
  per (person, pair of albums) in lookexamples.json. With examples the pair is sorted with NO judge: each body-visible
  photo's person crop (no red box) is embedded by the app's image embedder and goes to the side whose examples it is closer
  to (mean cosine to A minus to B), with a margin; else neither. If the examples are no farther apart than they are inside
  a side, nothing is assigned and the note says so. Without examples: the judge pair as before, restricted to body-visible photos.
- Body-visible rule (ios FindPicsCore/LookExamples.swift, twin src/findpics/look_examples.py): the app stores a FACE box
  only, so a photo counts when face height is 3-22% of frame height AND the frame holds >= 2.5 face heights below the chin.
  A proxy, not a person detector; thresholds are chosen by hand, not tuned.
- Margin: 0.35 x the examples' own leave-one-out separation (floor 0.01; fixed 0.02 when a side has one example). Hand-set.
- Photo date is NOT used (a date is not a look; no rule tuned to one person's dates).
- Cost: reads at most 800 body-visible photos per search (event-spread walk, <= 6 per event), ~8 s each when the original
  is in iCloud; vectors are cached on disk, so changing examples re-sorts without re-reading.
- Tests: FindPicsCore LookExamplesTests; tests/test_look_examples.py pins the same numbers on the Python twin.
- Open: measure on Reza's labelled photos once he picks examples (precision of each album by eye); the 2.5 / 22% thresholds
  and the margin share are untested guesses.

## What it is
An iPhone app. You type what you want ("me looking heavier vs me looking fit", "food photos", "my dog Max at the
beach") and it finds those photos and videos on the phone, makes them into albums when you tap Save, and says how
complete the answer is ("found at least X%, 95% confidence"). Nothing is uploaded. Target: the App Store.

## How a search works
1. **When the app first reads the library** (after a one-time ~6 GB model download): every photo gets a fingerprint
   (a short list of numbers for what is in it) and its faces are found. This is what makes the first answer fast.
2. **Every night on the charger** (new 11-22): a small model writes a one-line description of each photo, newest
   first, ~2 s per photo, so a 148k library takes several nights. Searches score described photos from the description
   too, which is sharper than the fingerprint alone. Progress shows on the search screen.
3. **At search time**: photos are ranked by fingerprint (+ description), a photo-checking model (Qwen3-VL-4B) checks
   the top of the ranking and a random sample of the rest, and the completeness bound is computed from that sample
   (Clopper-Pearson; exact math, relative to the checker's yes/no answers).
4. **Person searches** use faces for WHO and the checker for HOW THEY LOOK, on a crop with a red box around them.
   Facts ("me at the beach") now run the same rounds and bound as every other search; looks ("me looking tired")
   walk events and stop at a first answer after 480 checks; a look PAIR ("heavier vs fit") asks both questions of each
   photo in one pass. Crops are read 4 ahead while the checker works (new 11-22).

## Measured (denominators in JOURNAL.md)
- Quick answer (no checker): mean recall per request .66-.73; objects .80, time/place .83, person+look .67,
  multi-step .54. It misses ~27% of matches and ~25% of what it shows is wrong; the checker fixes both.
- Checker agrees with careful review on 295 of 298 top-ranked photos.
- Descriptions alone (facts-only): AUC .859 on 300 pre-registered photos (bar .70).
- Phone: repeat search 10-11 s (16 s on a new phrasing; first guess on screen at ~6 s). Checker 3.17 s per photo
  when warm. Person photo ~11 s before 11-22 (read+crop ~7.95 s, check 3.17 s); read-ahead should hide most of
  the read: NOT yet measured.
- Tests: FindPicsCore 206 XCTest + 29 swift-testing pass on the Mac (11-23). Python 175/179 on the Mac (the 4 need
  av / pyarrow / reverse_geocoder installed locally).

## Done
- App builds and runs on Reza's iPhone 18 Pro with the increased-memory entitlement (paid team; profile valid to 2027-10).
- Search, people, pets/things from example photos, places, follow-ups, albums (add-only, dry-run safe), completeness note.
- Release cleanup (11-22): developer tools compiled out of store builds (`FINDPICS_DEV`), privacy manifest,
  encryption key, honest download size (~6 GB now + 1.8 GB later on Wi-Fi), safe 4.6 GB memory guard.
- Night pass wired into the charger task (11-22).
- Person-search read-ahead, bounded fact searches, one-walk look pairs (11-22).

## Learned on the phone, night of 11-22/23
- iOS runs the charger task every ~7.5 min, ~5 min each (the old "is it ever run?" question: yes).
- The night pass works while find pics is OPEN and idle (no search for 15 min): 0.71-0.73 s per photo after the
  priority fix; heat then becomes the limit (it now pauses instead of quitting). ~2,630 of 149,003 described.
- It CANNOT run with the phone locked: iOS refuses GPU work from the background (the first try crashed the app; fixed,
  now it never tries), this phone offers no background GPU (BGContinuedProcessingTask .gpu: false), and MLX's CPU path
  does not run on iOS. DECISION NEEDED: a "leave find pics open on the charger" mode (screen kept awake and dimmed while
  charging), or accept that descriptions only fill in while the app is open.
- Shrinking the writer's image does not help (#writersides: 448 -> 280 px saves 4%); stays at 448.
- Fixed: a crash whenever the app left the screen mid-model; ~640 MB of Core ML compiling on every launch.
- 05:25: the phone started refusing to launch the developer build (signature/trust, before our code runs).
  Open it once on the phone; trust the developer in Settings if asked; Wi-Fi on.

## Open, in order
1. **Overnight phone test** - does iOS run the charger task; photos described per night; heat; memory. Read the
   NIGHTPASS lines in Documents/memcheck.txt (`scripts/pull_device_log.sh`).
2. **Person search on the phone** - time to first answer for "me looking heavier vs me looking fit" with read-ahead
   and the one-walk pair (was ~90 min for one album).
3. **Faster descriptions** - measure batching several photos per model call on the Mac.
4. **App Store** (Reza): App Store Connect record, privacy-policy and support URLs (drafts in docs/APP_STORE.md),
   screenshots, replace `SelfCheck/face.png` (DigiFace-1M, non-commercial; Self-check is hidden in store builds but
   the file is still bundled), a legal view on face matching (BIPA/GDPR). (Open-source credits in About: done 11-23.)
5. Supported phones: iPhone 15 Pro or newer (8 GB memory); set the minimum OS and device rule before submission.

## Known gaps
- The phone's descriptions differ from the cluster's by ~18% of words (runtime, not pixels); parked, small enough.
- Only Reza can build the app today: the bundled Core ML models come from the cluster (`ios/.../Models/README.txt`).
- The repo is public and holds CLAUDE.md (cluster paths, account names) and a face-embedding test fixture whose
  origin should be confirmed synthetic.
