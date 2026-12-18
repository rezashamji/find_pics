# find pics — full handoff to a new agent

Written 2026-12-18 by the Claude session that did the Mac/device half of this project, for whoever picks it up next.
Reza is retiring the old sessions. This file is meant to replace them: everything you would have learned by reading
months of conversation, in one place.

Read this top to bottom once before touching anything. It takes about fifteen minutes and will save you days.

---

## 0. The thirty-second version

**find pics is an iPhone app that searches your whole photo library by meaning, entirely on the phone, and tells you
honestly how much it missed.** You type "me looking heavier vs me looking fit" or "food photos from last summer" and
it gives you albums plus a line like "found at least 92%, with 95% confidence". Nothing is uploaded, ever. The target
is the App Store.

**It is built and it runs on Reza's iPhone.** It is not shipped. The repo has been untouched since **2026-11-23**;
today is 2026-12-18, so everything below is about 3.5 weeks cold but nothing is broken or lost.

**The single most important file after this one is [`docs/STATUS.md`](docs/STATUS.md).** It is the current status page
and it wins over `PLAN.md`, `MORNING_REPORT.md` and most of `README.md`, all of which are history.

---

## 1. Where everything is

Everything lives in **`/Users/rezashamji/find_pics`** on Reza's MacBook Pro (M2 Max). In Finder: `Macintosh HD →
Users → rezashamji → find_pics`, or press `Cmd-Shift-G` in Finder and paste `~/find_pics`.

There is a second copy on the Harvard FASRC cluster at
`/n/holylfs06/LABS/mzitnik_lab/Users/rshamji/find_pics`, reachable as `rshamji@login.rc.fas.harvard.edu`
(password + 2-factor). That is where the GPUs, the models and all the evaluation work live. More in §8.

Both talk to each other only through GitHub: **`https://github.com/rezashamji/find_pics`**, branch `main`.
**The repo is PUBLIC.** Assume anything you commit is readable by the world.

### The file map, in the order you should read it

| File | What it is | Trust it? |
|---|---|---|
| `docs/STATUS.md` | **The current status page.** What is built, measured, open. | Yes — authoritative |
| `CLAUDE.md` | Standing rules, auto-loaded into every session. Hard constraints. | Yes — binding |
| `JOURNAL.md` | 545 KB, append-only, day-by-day record since 2026-10-02. Every decision, failure, measurement. | Yes, but huge — grep it, don't read it |
| `eval/RESULTS.md` | 72 numbered experiments with pre-registrations, numbers and verdicts. The scientific record. | Yes — this is the evidence base |
| `docs/MAC_INBOX.md` | 222 KB. The task queue between the two sessions. Its `## OPEN` section is **stale**. | History only; STATUS.md wins |
| `docs/APP_STORE.md` | Draft listing text, privacy policy, submission checklist. | Yes, drafts dated 11-22 |
| `docs/RELEASE.md` | What Apple will ask and our answers; licence blockers. | Yes |
| `docs/MAC_SESSION.md` | How the Mac session works: build loop, commit identity, Info.plist traps. | Yes |
| `docs/BUILD_ON_MAC.md` | How to get the app onto a phone from scratch, including fetching the models from the cluster. | Yes |
| `docs/FIRST_DEVICE_TEST.md` | The first-device checklist and the entitlement saga. | Historical but useful |
| `PLAN.md` | The original overnight build plan, last updated 10-16. | **History.** Where it disagrees with STATUS.md, it is wrong |
| `MORNING_REPORT.md` | 10-04 snapshot. | History |
| `README.md` | Describes the command-line engine. Parts are old. | Mixed — the engine parts are accurate |
| `research/00_SYNTHESIS.md` | Why this exists: what Apple/Google actually do and where they fail. | Yes |
| `data/private/` | Reza's photos and everything derived from them. `chmod 700`, gitignored. | Never commit |
| `data/private/claude_sessions/` | **The old Claude conversations, exported for you.** See §13 | — |

Code:
- `src/findpics/` — the Python engine (cluster side, how everything is tested)
- `ios/FindPicsApp.swiftpm/` — the iPhone app (SwiftUI, open this folder in Xcode)
- `ios/FindPicsCore/` — the shared search logic in Swift, kept in golden parity with the Python engine
- `scripts/` — 40-odd helpers; the important ones are listed in §7 and §8
- `slurm/templates/` — cluster job templates
- `eval/` — 230+ experiment directories, one per RESULTS entry

---

## 2. What the product is, and why it should exist

### The product
One text box on an iPhone. You describe what you want in your own words. You get albums back, plus an honest
statement of completeness. You tap Save and it becomes a real album in Apple Photos.

Reza's flagship demo, chosen on day one: **"me looking heavier vs me looking fit"** — two albums from one sentence,
out of a 149,000-photo library. That query is the north star because no existing product can do it.

### Why it should exist
This is from `research/00_SYNTHESIS.md` and it is the actual argument:

- Apple Photos and Google Photos already do natural-language search. **They never tell you what they missed.**
- Apple's classic search assigns each photo a few words from a fixed list of about 1,300 tags, each with its own
  score cutoff. If a photo's "bread" score landed just under the cutoff, searching "bread" can *never* find it.
  There is no way to ask for more.
- Apple's People album only merges faces it is very sure about. The rest sit under "Review More Photos" and it
  never says how many there are.
- find pics stores a vector per photo instead of words, so any query can be compared later. A local AI judge checks
  the candidates, then checks a **random sample of everything else**. From that sample it computes a lower bound on
  completeness — the same "elusion test" lawyers use to certify document review.

The honest-completeness number is the differentiator. Everything else is table stakes.

### What "done" means
Reza decided this on 2026-10-06: **an iPhone app on the App Store, for other people.** His words: "not perfect, but
real value, share it." Explicitly *not* a Mac app. Public GitHub is fine.

---

## 3. How the thing actually works (mechanism, from first principles)

Explain this to Reza in these terms; he has asked for it from first principles more than once.

### Three stages

**Stage 1 — Read the library once.** After a one-time ~6 GB model download, every photo gets a *fingerprint*: a
short list of numbers describing what is in it (an image-text embedding, PE-Core B-16 converted to Core ML). Faces
are found and embedded too (AuraFace-v1). This is what makes the first answer fast. Reza's 187k-item library was
fully indexed on 2026-10-08.

**Stage 2 — Write descriptions at night.** A small model (a 2B "facts writer") writes **one plain-text line per
photo** describing it, newest first, at about 0.7–2 s per photo. A 149k library takes several nights. Searches then
score photos from their written description, which is much sharper than the fingerprint alone.
*This is the "pay once at night, search instantly forever" idea, and it is where the project currently is stuck —
see §5.*

**Stage 3 — Search.** Photos are ranked by fingerprint plus description. A photo-checking model ("the judge",
Qwen3-VL-4B, ~3 GB) looks at the top of the ranking **and a random sample of the rest**. The completeness bound is
computed from that random sample with exact Clopper-Pearson binomial math. The bound is honest but *relative to the
judge*: if the judge says "no" to a real match, the bound cannot see it. The app says so.

### Person searches work differently
WHO is answered by face matching. HOW THEY LOOK is answered by the judge, on a **crop with a red box drawn around
the person** so the model knows who it is being asked about. Facts about a person ("me at the beach") run the normal
rounds and bound. Looks ("me looking tired") walk events and stop at a first answer after 480 judge calls. A look
PAIR ("heavier vs fit") asks both questions of each photo in one pass.

### The cost arithmetic that drives every design decision
A judge call costs **3.17 seconds** on Reza's phone when warm (measured; the earlier 2.4 s figure under-quoted by
32%). A person/red-box leaf costs at least **11.12 s** (7.95 s to read the full-resolution photo, crop and draw the
box, plus 3.17 s to judge). So 65 judge calls is 3.5 minutes, and judging 41,307 face-matched photos is 34 hours.

**Reza, 2026-11-05: "anything that takes many minutes is dumb, other than the one time big model run through."**
He is right, and it is the governing constraint. Heavy work at night is fine. Waiting at search time is not.
That decision is written up as `[M85]` in `docs/MAC_INBOX.md` and it is the current product direction:
1. Fast mode calls **no judge at all** — the description scorer answers directly.
2. Pre-answer common questions (food, dog, beach, receipt, document, screenshot, sunset…) at night while the writer
   is already looking at each photo. Those searches then cost nothing at search time *and* carry full judge accuracy.
3. The judge moves behind a button ("check these properly") for people who will wait.

Items 1 and 3 are built. **Item 2 — pre-answering common questions at night — is not, and it is probably the single
highest-value unbuilt idea in the project.**

---

## 4. What is built and measured

All numbers carry denominators, per `CLAUDE.md`. Full detail with pre-registrations is in `eval/RESULTS.md`.

### Working on Reza's iPhone 18 Pro today
- Whole-library search (187,084 of 187,159 items indexed as of 10-08).
- People, pets and things from example photos, places, follow-up questions, albums (add-only, dry-run safe),
  the completeness note.
- Release cleanup (11-22): developer tools compiled out of store builds via `FINDPICS_DEV`, privacy manifest,
  encryption key declaration, honest download size, a safe 4.6 GB memory guard.
- Night pass wired into the iOS charger task (11-22).
- Person-search read-ahead, bounded fact searches, one-walk look pairs (11-22).
- Increased-memory entitlement working on a paid team; profile valid to 2027-10.

### Measured
- **Quick answer, no judge:** mean recall per request .66–.73. Objects .80, time/place .83, person+look .67,
  multi-step .54. It misses ~27% of matches and ~25% of what it shows is wrong. The judge fixes both.
- **Judge agrees with careful human review on 295 of 298 top-ranked photos.**
- **Descriptions alone (facts-only):** AUC .859 on 300 pre-registered photos, against a bar of .70.
- **Phone search speed:** repeat search 10–11 s; 16 s on a new phrasing; a first guess on screen at ~6 s.
  The plan cache survives app launches.
- **Judge:** 3.17 s per photo warm. Person photo ~11 s before the 11-22 read-ahead (not re-measured since).
- **Night pass:** 0.71–0.73 s per photo after a task-priority fix. Heat is then the limit.
- **Tests:** FindPicsCore 206 XCTest + 29 swift-testing green on the Mac (11-23). Python 175/179 locally
  (4 need `av` / `pyarrow` / `reverse_geocoder` installed).
- **Image size for the writer:** shrinking 448 → 280 px saves only 4%. Stays at 448. (RESULTS 72.)
- **Description length:** capping at 16 tokens costs nothing measurable vs 48 on the cascade bar, but costs
  −.008 against the uncapped line; K=48 ships. (RESULTS 70.)

### Learned the hard way on the night of 11-22/23 — read this before planning anything about background work
- iOS **does** run the charger task: every ~7.5 min, ~5 min each. The long-standing "is it ever run?" question is
  answered: yes.
- The night pass works **while find pics is OPEN and idle** (no search for 15 minutes).
- **It CANNOT run with the phone locked.** iOS refuses GPU work from a backgrounded app. The first attempt crashed
  the app (`EXC_BREAKPOINT` in MLX's error handler from `mlx_async_eval`); that is now fixed so it never tries.
  This phone reports `BGTaskScheduler.supportedResources` **without** `.gpu`, so a `BGContinuedProcessingTask` with
  background GPU is not available. And MLX's CPU path does not run on iOS at all (CPU kernel compilation is
  unsupported; forcing it produced GPU timeouts on 10 of 10 photos).
- **So there are only two honest options**, and this is an open product decision for Reza:
  **(a)** a "leave find pics open on the charger" mode — screen kept awake and dimmed while charging
  (`UIApplication.isIdleTimerDisabled`); works today at full speed; costs battery and risks burn-in; or
  **(b)** accept that descriptions only fill in while the app is open.
- Only ~2,630 of 149,003 photos are described. **That is 1.8% coverage.** The engine is built; the tank is nearly
  empty. At 0.7 s/photo that is roughly 29 hours of app-open-on-charger time.

---

## 5. What is NOT done — the real holes, in priority order

This is the honest list. Items 1–3 are product-blocking; the rest are shipping chores.

1. **Coverage: 1.8% of the library is described.** Every quality claim about the "fast, no-judge" mode assumes
   descriptions exist. They mostly don't, on the only real library we have. Until this is solved the product's
   headline experience is untested at scale. Blocked on the locked-phone decision above.

2. **The flagship demo has never produced an answer.** "me looking heavier vs me looking fit" has never completed
   on Reza's library. The original reason was that `SearchEngine.runPerson` had **no stopping rule** — it judged
   every face-matched photo, 41,307 of them, ~34 hours. A stop rule was designed on the cluster (RESULTS 62) and
   written up as `[M72]`, but **it was never wired into the app.** The 11-22 read-ahead and one-walk pair work
   should make this feasible; neither has been measured on the device.

3. **Nothing we report has been checked at judge resolution on Reza's own library.** `CLAUDE.md` requires that every
   reported result set gets a contact sheet that the agent actually *looks at* (Read tool on the image) before any
   claim. For the real library this has not been done. We have counts (438 dog photos, 9,688 food) and no eyes on
   them.

4. **Head-to-head vs Apple Photos has never been run.** This is `[F6]` in `docs/MAC_INBOX.md` and it is the test
   that decides whether there is a product at all. Ten queries were fixed in advance so neither side can be tuned:
   dog / food / selfies / beach / sunset (Apple is known to handle these) and heavier-vs-fit / tired / the
   whiteboard with the diagram / passport or ID / the night we got dumplings (these need real understanding).
   Protocol: Reza types each into Apple Photos and screenshots the top 12; the agent runs the same text through
   find pics and screenshots its top 12; both sets are labelled by eye at full size with denominators.
   **The written stopping rule:** if Apple Photos matches or beats find pics on 1–5 *and* find pics does not clearly
   win 6–10, there is no product here and we should say so rather than keep building.
   It needs Reza's fingers for the Apple half only — `devicectl` cannot inject touches.

5. **Faster descriptions.** Batching several photos per model call has never been measured, on the Mac or the phone.
   If batching works it changes the coverage arithmetic completely.

6. **Pre-answering common questions at night** (§3, `[M85]` item 2). Unbuilt, and on purpose: CORRECTION 12-18 - the
   cluster evaluated it and rejected it by its own pre-registered rule (D3, JOURNAL ~4809, MAC_INBOX 943). Not a win.

7. **App Store chores** (all need Reza's account, money or legal judgement):
   - App Store Connect record (bundle id `com.rezashamji.findpics`).
   - Privacy-policy and support URLs live somewhere public. Draft policy text is in `docs/APP_STORE.md`.
   - A legal view on on-device face matching: BIPA (Illinois) and GDPR "special category" data. Apache-2.0 covers
     copyright, not biometric privacy law.
   - Replace or remove `ios/FindPicsApp.swiftpm/Sources/SelfCheck/face.png` — it is a DigiFace-1M render, which is
     non-commercial research data. Self-check is hidden in store builds but the file is still bundled.
   - Screenshots (1320×2868, at least 3) on a library Reza has rights to show.
   - Minimum iOS and device rule: iPhone 15 Pro or newer (8 GB memory).
   - Archive a STORE build (no `FINDPICS_DEV`), upload, TestFlight, submit.

8. **An explicit "check all my videos now" control** (`[F4]`). The video frames pass takes ~43 hours; Reza
   rejected capping it and wants the *user* to choose rather than the app deciding silently.

### Known gaps, accepted
- The phone's descriptions differ from the cluster's by ~18% of words. Investigated down to token level: nothing
  diverges at index 0 or 1 and the sequences re-sync, so it is a runtime numerics difference, not the prompt
  template and not the image pipeline. **Parked** by joint decision — small enough not to matter.
- Only Reza can build the app today: the bundled Core ML models are fetched from the cluster
  (`ios/FindPicsApp.swiftpm/Sources/Models/README.txt`, and §7 below).
- The public repo holds `CLAUDE.md` with cluster paths and account names, and a face-embedding test fixture whose
  synthetic origin should be confirmed.
- `FactsScorerTests.testTinyHeads` needed its tolerance loosened from 1e-6 to 1e-5 on Apple hardware: the batched
  path uses one `vDSP_mmul` on the AMX unit and the per-photo path uses plain loops, so they round differently
  (4.4e-6). Not a port error. Golden parity between cluster and phone is exact for the heads but not for the
  batched scorer path on Apple silicon.

---

## 6. Reza — who he is and how to work with him

Reza Shamji. Harvard; he works in the Zitnik Lab at Harvard Medical School and the cluster account is shared lab
compute. find pics is his own side project, not lab work. He is technically fluent but is **not** reading the code;
he reads your summary and looks at the phone.

### How he wants you to write
From `CLAUDE.md`: **concise, root-level mechanisms, define jargon inline, no emoji, push back when he is wrong.**

He types fast and with typos ("anyhitng that takes many minutes is dumb"). Read through them; don't mirror them.

When he is confused he says so bluntly — "gosh im so confused tell me from first principles where are we" — and the
right response is the mechanism, the one number that matters, and one recommendation. Not a survey of options.

### End every reply with a status block
He asked for this on 2026-10-10 in this project, because long autonomous stretches look identical to being idle from
his side:

```
NOW: <what is running or what I just did>
WHY: <the one-sentence reason>
WORKING: <yes, and on what / no, waiting on you for X>
```

Three lines, at the very end, literal and current. If you are waiting on him, say exactly what he has to do.
His words: "the only time i know ur workign is if i see some words moving but lol i dont relaly know wen ur
workign or not".

### Standing authorizations (still in force)
- **iPhone builds.** Standing permission to build, install and run on his connected iPhone without asking.
  UDID `00008160-001124A13EC00036` (re-check with `xcrun devicectl list devices` rather than assuming).
  Does *not* cover erasing the device, changing signing identities, or deleting other apps' data.
- **`git push origin main`** for this repo. Push after each finished item.

### Hard preferences
- **Never put "Co-Authored-By: Claude" or any Claude attribution on a commit or PR.** His words:
  "i dont want it to say claude at all." This overrides the default attribution reminder.
- **Commit as him, not as the Mac's global git identity** (which is his brother Zain's). Set the repo-local
  `user.name` / `user.email` once — the exact values are in `docs/MAC_SESSION.md` — or pass them per commit with
  `git -c user.name=… -c user.email=… commit`. The very first Mac commit went out under the wrong identity on a
  public repo.
- **Never block the conversation.** Any step over 30 seconds runs in the background. Foreground is for quick checks
  only, so he can always talk to you.
- **Never wait blindly.** Every download, install or long step gets an explicit timeout and a progress check. If it
  is stuck or slower than expected, stop and reassess — switch source, shrink it, move it to a job.
- **GUI tasks:** don't hand him click-by-click steps; he called that "too much work." Write one complete,
  paste-ready prompt for a Claude Desktop chat that can drive the browser.
- **He will relay messages between sessions by pasting.** When something is time-sensitive, give him a short
  self-contained block to paste and say plainly that pasting it starts it sooner, rather than waiting a pull cycle.
- **He likes autonomy on everything except deletions.** Make the calls and keep going; stop for anything that
  destroys data.
- **Accuracy over speed, when the trade is real.** He rejected capping the 43-hour video pass: "that decision to cap
  the 43-hour thing is just a bad decision because it caps one of our goals, which is accuracy … why not do that on
  one parallel process and do the other stuff on another." Long work is a reason to parallelise, not to discard.

---

## 7. The Mac and the iPhone — how to build and measure

### Prerequisites and a live warning
- Xcode **27.3** on macOS **27.0.1** as of 2026-12-18.
- **`xcodebuild -list` currently fails to load `DVTCoreDeviceCore`** ("Symbol not found … deviceNotFound"), which
  means Xcode's device plug-in is out of step with the OS's CoreDevice framework. `xcrun devicectl` itself still
  works. Check this before promising a device run; it may need an Xcode or macOS update.
- The iPhone shows as **`unavailable`** right now — not connected.

### Build
Always **Release**. Debug is ~85× slower on the Swift pixel loops and ruins every timing.
The Xcode scheme is **`find pics`** — with a space.

```bash
bash ~/find_pics/scripts/build_device_entitled.sh
```

That script builds Release with the increased-memory entitlement and installs on the connected phone. It passes
`-D FINDPICS_DEV` so the developer tools are compiled in. Set `FINDPICS_STORE=1` to build exactly what a TestFlight
user would get. The full log goes to `data/build_logs/device_build.log` — read it; an earlier version piped to
`tail -3` and swallowed every compile error.

Entitlement history worth knowing: re-signing the `.app` afterwards does **not** work (`installd` checks the
signature against the embedded provisioning profile and refuses, `0xe8008015`). What works is enabling "Increased
Memory Limit" on the App ID in the developer portal on a **paid** team, *and* passing an entitlements file to
`xcodebuild`. That is done; the profile is valid to 2027-10.

### Install and launch on the device
```bash
xcrun devicectl device install app --device 00008160-001124A13EC00036 "<path to find pics.app>"
xcrun devicectl device process launch --device 00008160-001124A13EC00036 com.rezashamji.findpics -- <args>
```
Traps, each of which cost a session real time:
- Install works over Wi-Fi on a paired phone. **`process launch` is refused on a LOCKED phone** —
  `FBSOpenApplicationErrorDomain` "could not be unlocked". Unlock it first and consider Auto-Lock → Never.
- App arguments need a `--` separator.
- `CoreDeviceError 4016 powerAssertionTaken` means the device is unavailable; cable out and back in.
- The app needs **85–170 s to load the index** before it runs anything. `scripts/run_device_task.sh` launches with
  `--terminate-existing`, so a too-short sleep kills the app mid-search and the result is never logged. Use
  `scripts/run_device_task_wait.sh`, which polls the app's own completion marker with an explicit timeout.
- `Judge.logMem` is **not** buffered — it opens, appends one line and closes on every call. So a long device run can
  be stopped by terminating the app without losing anything it already reported.

### Pull the device log
```bash
bash ~/find_pics/scripts/pull_device_log.sh      # Documents/memcheck.txt from the app container
```
Look for `NIGHTPASS`, `PERSONSPLIT`, `FASTANSWER`, `PLANCACHE`, `BGTASK`, `BGGPU`, `WRITERSIDES` lines.

### In-app developer commands
Type these into the app's search box in a `FINDPICS_DEV` build. They are compiled out of store builds.

| Command | What it measures |
|---|---|
| `#factsspeed` | Writer speed on a fixed 50-photo sample |
| `#factsindex`, `#factsonly`, `#factsshape`, `#factscompare` | Description coverage, quality and shape |
| `#factsparity`, `#writerparity`, `#writerparityexact`, `#writerparitytokens` | Phone-vs-cluster agreement, down to token ids |
| `#writersides [n]` | Writer timing at 448 / 336 / 280 px, interleaved so each side sits at every point in the thermal timeline |
| `#writercpu [n]` | Writer on the CPU (proves it does not run on iOS) |
| `#selfieband`, `#selfiegeometry`, `#selfievalidate` | Selfie detector |
| `#eventcensus` | Event sizes |
| `#foodnotion` | A fixed quality probe |

### Simulator
MLX needs a real GPU, so the model download and the judge fail in the Simulator. That is expected — use it to check
UI flow. `xcrun simctl launch booted com.rezashamji.findpics -demoUI` shows the screens past the download-consent
page using the Simulator's own photos. **Never put Reza's photos in the Simulator.**

### The Info.plist trap
The charger task needs these keys, merged in via `additionalInfoPlistContentFilePath:` → `FindPicsInfo.plist`:
```xml
<key>BGTaskSchedulerPermittedIdentifiers</key>
<array><string>com.rezashamji.findpics.index</string></array>
<key>UIBackgroundModes</key>
<array><string>processing</string></array>
```
Xcode rewrites `Package.swift` when you change settings in its UI and has been reported to **drop**
`additionalInfoPlistContentFilePath` (FB9824864). Check after every build:
```bash
plutil -p "<path to find pics.app>/Info.plist" | grep -A3 -E "BGTask|UIBackgroundModes"
```
Without them `BGTaskScheduler.register` returns false and the charger task never runs.

### Getting the models (needed before the first build on a fresh Mac)
The bundled Core ML models are not in git. `docs/BUILD_ON_MAC.md` has the exact `rsync` lines; they pull
`pe_core_image` (fp16, **not** int8 — int8 image weights moved the vectors measurably), `pe_core_text` int8,
`face_auraface`, the planner adapter and `SelfCheck/face.png` from the cluster into
`ios/FindPicsApp.swiftpm/Sources/Models/`. About 750 MB. **Delete `face_buffalo_l.mlpackage` if you see it** — it is
non-commercial and must not be bundled.

---

## 8. The cluster and Slurm — the rules that matter

The cluster half does models, evaluations and search logic. The Mac half does what only a Mac can: build the app,
run it on the phone, look at the screens.

### Environment
```bash
cd /n/holylfs06/LABS/mzitnik_lab/Users/rshamji/find_pics && source env.sh
```
`env.sh` forces **every** cache — HuggingFace, uv, pip, torch, vLLM, triton, cargo, TMPDIR, everything — to live
inside the project folder. This is a shared-lab-storage rule, not a preference: nothing this project writes may land
outside `find_pics/`.

### Submitting GPU jobs — use `scripts/race_sbatch.sh`, not bare `sbatch`
```bash
scripts/race_sbatch.sh <unique_job_name> <time> <command...>
```
It submits the *same* job to every usable partition; the first copy to start cancels its siblings. Which copy runs
is decided by an atomic `mkdir` lock in `scripts/race_guard.sh`, **not** by comparing `squeue` states — that raced on
10-03 and two copies cancelled each other.

**The rule that matters most (Reza, 2026-11-05): find pics must not slow his research.** The partitions `kempner`,
`kempner_rtx`, `kempner_h100` and `kempner_h200` all share one QoS — 16 GPUs per user, 96 per lab account — so any
find pics GPU there takes a slot from his own jobs. Therefore **every copy goes to `kempner_requeue`**, which has its
own limits (64 GPUs per user, no lab cap) and is the cheapest billing (418 vs A100 836.5 / RTX 675.6 / H100-H200
2648.8 per GPU). It is preemptible, so **jobs must be restartable**. H100/H200 are dropped unless you set
`FP_ALLOW_BASE=1`. GPU types are named explicitly so the 9B judge never lands on a 20 GB MIG slice.

Other standing facts:
- Account: `kempner_mzitnik_lab`. The `mzitnik_lab` account cannot submit to FASRC `gpu`/`sapphire`/`shared`.
- `-p gpu_test -A mzitnik_lab` is accepted but its GPUs are 20 GB — the 9B judge OOMs there. CPU-light jobs only.
- Bad node: `holygpu8a19102`, excluded in the templates.
- Templates: `slurm/templates/index_array.sbatch` (main env), `vlm_job.sbatch` (vLLM env; `SCRIPT="..."` via env).
- Load models **once** per job (`findpics chat`), not once per item.
- **Shard every eval across GPUs** — Reza, 10-02: "USE AS MANY GPUs AS WE CAN for our own testing." The product
  targets phones; the testing does not. Use `--shard=k/K` plus a merge step.
- **Never lower the judge's image resolution to go faster.**

---

## 9. Evaluation discipline — this is not optional

The quality of this project is almost entirely in its evaluation discipline. Keep it.

- **Every claim carries its denominator.** "41/50 audited correct", never "82%". This cuts both ways: a previous
  session wrote "across 992 requests" into a comment when no denominator had been given, and had to remove it.
- **Pre-register.** Look at `eval/RESULTS.md` — most entries name the commit of the pre-registration before any
  score was computed, and state the adopt/reject rule in advance. Several results were *rejected* by their own
  pre-registered rule despite looking good (RESULTS 55, 64, 66, 70). That is the point.
- **Look at raw outputs at the judge's resolution** (≥ ~900 px). Thumbnails misled a session twice on 10-02. Every
  reported result set gets a contact sheet that you actually open with the Read tool before any claim.
  **Numbers without raw-trace review do not count.**
- **Neither the 9B judge nor public dataset labels are truth.** Open Images labels were wrong 3 of 4 on a
  baked-goods sample. Judge-vs-label disagreements get a third opinion from a larger open VLM plus a full-res sample
  by eye.
- **The phone is for verification only.** Reza, 10-11: "there is no way to test this if it takes days to do one
  query." Quality, stop-rule and threshold questions are answered on the cluster from eye-labelled sets, in seconds.
  A phone run gets a hard budget of about 200 judge calls / 10 minutes, and exists only to confirm what the cluster
  predicted or to measure what only a device can measure — memory, heat, speed, PhotoKit, UI.

---

## 10. Hard rules — do not break these

From `CLAUDE.md`, which is auto-loaded into every session in this folder:

- **Reza's photos are READ-ONLY.** `data/private/` is `chmod 700`. Never delete, modify or move originals. Product
  code must never call any delete API. The only write to Apple Photos is creating albums and adding items, dry-run
  by default. A test enforces this.
- **Private data and anything derived from it** — thumbnails, contact sheets, embeddings, results, phone screenshots
  — stays in `data/private/` and is never committed or pushed. Only code, docs and public-data metrics go to git.
- **Everything lives inside this folder.** No files in `/tmp`, `~`, or elsewhere.
- **Phone screenshots** go in `data/private/` only, are deleted promptly, and are never described if they show the
  Home screen, lock screen, notifications or another app.
- **Push only `main`** (`git push -u origin main`). Never `--all` or `--mirror`. Only this repo, only main. Never
  create or delete repos, never touch another repo or org.
- **Product uses open-source models only.** No paid API calls per image.
- **Cleanup:** Reza's photos and everything derived from them stay only until the product is done. Then, and only on
  his explicit OK after he has seen the list and the sizes, delete everything under `data/private/`.
  `data/private/` is currently **597 MB**.

### Licence facts you must not get wrong
- The app ships **AuraFace-v1** (Apache-2.0). `buffalo_l` is **non-commercial** and is no longer bundled. The cost
  of the swap was finding fewer of a person's photos (RESULTS 36).
- `SelfCheck/face.png` is a **DigiFace-1M** render — non-commercial research data. Must be replaced or removed
  before an App Store build.
- Apache-2.0 covers copyright, **not** biometric-privacy law. BIPA and GDPR apply to on-device face matching
  whatever the model licence says.
- The command-line engine's defaults (InsightFace `buffalo_l`, Apple MobileCLIP) are non-commercial. Fine for
  personal use; a commercial product needs the swaps in `research/03_models_sota.md`.

---

## 11. The two-session setup, and a warning about it

The project ran as **two Claude sessions**: one on the Harvard cluster (Linux, GPUs — models, evaluations, search
logic) and one on Reza's Mac (builds, the phone, screens). They cannot message each other. The channel is
`docs/MAC_INBOX.md` (cluster writes tasks, Mac writes back under `## MAC -> CLUSTER`) plus `MAC:` lines in
`JOURNAL.md`, synchronised through GitHub `main`.

The Mac protocol was: watch `git ls-remote origin refs/heads/main` every 15 s, and on any new commit pull, do the
open items in order, journal the result with numbers, and push after each item. Anything needing Reza became a
`MAC NEEDS REZA:` line, and the session skipped it and kept working.

**Two warnings:**
1. On 11-06 **two cluster coordinator sessions were working find_pics at once**, which produced conflicting
   instructions. If you restart this setup, make sure there is exactly one session per side.
2. If you are now a single session doing both halves, say so plainly in `JOURNAL.md` and stop writing to
   `MAC_INBOX.md` as if someone is reading it. Its `## OPEN` section is already stale — many items in it are done.
   `docs/STATUS.md` is the live list.

---

## 12. A dated list of Reza's decisions (so you don't relitigate them)

| Date | Decision |
|---|---|
| 10-02 | Overnight autonomous build starts. Goal: local, read-only, natural-language photo search with honest completeness. Demo: the weight-loss query. |
| 10-02 13:00 | Must run on a phone; slow is acceptable. Ship two honest modes: fast with a stated bound, and exhaustive/near-oracle. |
| 10-02 13:30 | "WHO/WHAT must be anything" — person, animal, thing, place, a picture of a picture. Each kind gets its own measured number before it is claimed. |
| 10-02 18:30 | Use as many GPUs as we can for our own testing. Shard every eval. |
| 10-03 00:20 | Reza's real library is the final exam / holdout. It arrives as an Apple privacy.apple.com data copy — no iCloud-login tools, no Mac Photos. |
| 10-03 | Never block the conversation: anything over 30 s runs in the background. |
| 10-04 | Private data is deleted when the product is done, only on his explicit OK after seeing the list and sizes. |
| 10-06 | iPhone app on the App Store, for other people. Not a Mac app. Public GitHub is fine. |
| 10-07 | Ship AuraFace (Apache-2.0); drop buffalo_l. |
| 10-08 | Happy to relay messages between sessions by pasting. |
| 10-10 | Every reply ends with the NOW / WHY / WORKING block. |
| 10-10 | Rejected capping the 43-hour video pass — parallelise instead of discarding accuracy. |
| 10-11 | The phone is verification only; quality questions are answered on the cluster. |
| 10-21 | The Mac session is event-driven: no fixed waits. |
| 11-05 | find pics must not slow his research — `kempner_requeue` only. |
| 11-05 | "Anything that takes many minutes is dumb, other than the one-time big model run through." Fast mode calls no judge; the judge moves behind a button; pre-answer common questions at night. |

---

## 13. The old Claude conversations

Exported for you, because they hold reasoning that never made it into the repo:

**`~/find_pics/data/private/claude_sessions/`**

In Finder: `Cmd-Shift-G`, paste `~/find_pics/data/private/claude_sessions`, Enter.

| File | What |
|---|---|
| `2026-10-to-12_mac-app-session_e88b52d1_conversation.md` | 1,290 messages. The Mac/device session, Oct–Dec. **Start here** — it is readable Markdown, Reza's words and Claude's replies only. |
| `2026-11-23_terminal-session_296310ec_conversation.md` | 135 messages. The terminal session that did the final 11-22/23 night-pass and release work. |
| `*.jsonl` | The complete raw records including every tool call, 94 MB and 5.6 MB. Only open these if the Markdown is missing something. |

These are **gitignored** (everything under `data/` is) and they stay that way — they contain details of Reza's
personal library.

To resume the terminal session live instead of reading it:
```bash
cd ~/find_pics && claude --resume 296310ec-a95b-4bd8-8f2d-ac748b62cd22
```
It is not running and has not been since 11-23.

---

## 14. If you are starting work right now, do this

1. `cd ~/find_pics && git pull --rebase --autostash && git log --oneline | head -20`
2. Read `docs/STATUS.md`. It is one page and it is current as of 11-23.
3. `tail -120 JOURNAL.md` for the last night's detail, including the unresolved launch refusal.
4. **Clear the one open blocker first:** on 11-23 at 05:25 the phone started refusing to launch the developer build —
   "invalid code signature, inadequate entitlements or its profile has not been explicitly trusted"
   (`FBSOpenApplicationErrorDomain 3`), on three retries and after a clean reinstall. The build itself verified
   (`codesign --verify --deep --strict` OK, same certificate `ZN8M63RSR5`, same profile, lists this UDID). It was
   refused before any of our code ran, so it is not a code change — most likely the phone could not re-verify the
   developer app online. **Ask Reza to open find pics on the phone, trust the developer under Settings → General →
   VPN & Device Management if iOS asks, and make sure Wi-Fi is on.** His photo index and data are untouched.
   Also note the phone currently reads `unavailable` to `devicectl`, and Xcode's device plug-in is failing to load
   (§7) — sort both before promising a device run.
5. Then take the holes in §5 in order. If you can only do one thing, do **§5 item 4** — the head-to-head against
   Apple Photos. It is the cheapest test that could tell Reza to stop, and it has been deferred since 10-10.

Write what you did into `JOURNAL.md` with denominators, update `docs/STATUS.md` if the picture changed, commit as
`rezashamji` with no Claude attribution, and push `main`.

---

*Written 2026-12-18. If this file and `docs/STATUS.md` ever disagree, STATUS.md is newer and wins.*
