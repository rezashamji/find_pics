# find_pics — standing rules for Claude (auto-loaded; survives compaction)

Owner: Reza (rezashamji). Overnight autonomous build started 2026-10-02 ~00:45 ET.

## NEW TO THIS PROJECT? READ `HANDOFF.md` FIRST (written 2026-12-18)
`HANDOFF.md` at the repo root is the full briefing: goals, mechanism, what is built and measured, what is still
open and in what order, Reza's preferences and standing decisions, the Slurm rules, the Mac/iPhone build loop, and
where the old Claude conversations are. Then read `docs/STATUS.md` (the current status page; it wins over PLAN.md,
MORNING_REPORT.md and the older parts of README.md).

## CLUSTER SANDBOX (Reza, 2026-12-18): if `data/private/sandbox/RULES.md` exists, read it before ANY cluster command
All cluster access goes through `data/private/sandbox/fp_cluster.py` (a hook blocks direct ssh). Only find_pics/;
never the rest of rshamji/. Never Reza's base kempner GPUs; fp_ jobs are lowest priority and cancel-anytime.

## Resume protocol (do this first after any compaction or wake-up)
(Steps 1 and 3 below are written for the CLUSTER session. On the Mac the folder is `~/find_pics`, there is no
`env.sh` to source and no `squeue`.)
1. `cd /n/holylfs06/LABS/mzitnik_lab/Users/rshamji/find_pics && source env.sh`
2. Read `PLAN.md` -> the STATUS block at the top says which phase/task is next.
3. `tail -80 JOURNAL.md`, `git log --oneline | head -20`, `squeue -u rshamji`.
4. Continue the next unfinished task. Do not wait for Reza. Do not re-plan from scratch.
5. Before ending a turn: update STATUS in PLAN.md, append to JOURNAL.md, `git commit`, and make sure
   a wake-up is scheduled (ScheduleWakeup, dynamic /loop) unless the whole plan is done.

## Hard rules
- EVERYTHING lives inside this folder. No files in /tmp, ~, or elsewhere. `source env.sh` sets caches.
- Reza's photos are READ-ONLY. `data/private/` is chmod 700. Never delete/modify/move originals.
  Product code must never call any delete API; the only write to Apple Photos is creating albums
  and adding items, dry-run by default.
- Private data and anything derived from it (thumbnails, contact sheets, embeddings, results)
  stays in `data/private/` and is never committed or pushed. Only code/docs/public-data metrics go to git.
- Product uses open-source models only. No paid API calls per image.
- Look at raw outputs AT THE JUDGE'S RESOLUTION (>= ~900 px; thumbnails misled me twice on 10-02). Every reported result set gets a contact sheet that Claude actually views
  (Read tool on the image) before any claim is made. Numbers without raw-trace review do not count.
- Every claim carries its denominator (e.g., "41/50 audited correct", not "82%").
- Heavy compute goes through Slurm (login node has no GPU). Account `kempner_mzitnik_lab`. In practice tonight only
  partition `kempner` (A100-40GB) started promptly; kempner_h100/h200 estimated next-day starts; `mzitnik_lab` account
  cannot submit to FASRC gpu/sapphire/shared. Bad node: holygpu8a19102 (excluded in templates). Cap: 16 GPUs.
  Templates: slurm/templates/index_array.sbatch (main env), vlm_job.sbatch (vLLM env; SCRIPT="..." via env, eval'd).
  Reza (10-02 18:30): USE AS MANY GPUs AS WE CAN for our own testing (product still targets phones). Shard every eval
  across GPUs (Slurm arrays, e.g. eval_disbench.py --shard=k/K + merge). Lab account cap 96 GPUs is often full
  (MaxGRESPerAccount). `-p gpu_test -A mzitnik_lab` is accepted but its GPUs are 20 GB: the 9B judge OOMs there
  (fine for CPU-light/small-model jobs only). Load models ONCE per job (`findpics chat`).
  NEVER lower the judge's image resolution to go faster.
  Submit GPU jobs with scripts/race_sbatch.sh (Reza 19:40): same job to every partition, first to start cancels the
  rest. kempner_requeue is NOT under the lab cap (preemptible, jobs must be restartable; name GPU types: no MIG).
- Reza's real library is the FINAL EXAM / holdout (Reza, 10-03 00:20). It will arrive as Apple's privacy.apple.com data copy
  (zip chunks of originals + CSVs; NO People names; no Mac Photos, no iCloud-login tools: Reza's decision 00:30).
  When the zips appear in data/private/apple_copy_zips/: `bash scripts/run_private_copy.sh` (run_in_background; ingest ->
  scan -> 16-shard index -> plumbing report in data/private/audits/). Then plumbing
  check ONLY (scan + index; counts, decode errors, dates/GPS/faces present; HEIC/Live/iCloud-preview handling). Do NOT
  run searches or look at results until Reza agrees we are confident. Then: find his Apple People name in
  library_metadata.json, `bash scripts/run_private.sh "<name>"`, audit EVERY image by eye (person_crop), notes in
  data/private/audits/ (never committed).
- Cleanup (Reza, 10-04): his photos and everything derived from them stay only until the product is done; then, only on
  his explicit OK after he sees the list + sizes, delete everything under data/private/ (see PLAN.md CLEANUP).
- Phone = verification only (Reza 10-11: "there is no way to test this if it takes days to do one query"). Quality,
  stop-rule and threshold questions are answered on the cluster from eye-labelled sets (seconds); a phone run gets a
  hard budget of ~200 judge calls / ~10 min and exists only to confirm what the cluster predicted or to measure what
  only the device can (memory, heat, speed, PhotoKit, UI).
- Ground truth: neither the 9B judge nor Open Images labels are truth (10-03: labels wrong 3/4 on a baked-goods
  sample). Judge-vs-label disagreements get a third opinion (larger open VLM) + my full-res sample.
- NEVER block the conversation (Reza, 10-03): any step >30 s runs in the background (run_in_background, Slurm, or a
  background subagent); foreground = quick checks only, so Reza can always talk to me.
- Journal (`JOURNAL.md`) at every milestone, decision, failure, and job submission. Commit after each.
- GitHub (Reza, 10-02 ~23:59): Reza created `rezashamji/find_pics` himself (it is PUBLIC; Reza 10-06: fine for now) on github.com. Then push with the
  normal SSH key like his other projects: `git remote add origin git@github.com:rezashamji/find_pics.git` (if missing),
  `git push -u origin main`. ONLY this repo, ONLY main. Never create/delete repos or touch any other repo or org.
  (Optional stricter setup, unused: repo-only deploy key in data/private/deploy_find_pics.)
- Writing style for Reza: concise, root-level mechanisms, define jargon inline, no emoji, push back when he is wrong.
- Time limits (Reza, 01:55): every download / install / long step gets an explicit timeout and a progress check
  (e.g. cache size growth over 30 s). If it is stuck or slower than expected, stop and reassess: switch source
  (PyPI vs custom index, HF mirror), shrink it, or run it as a Slurm job (compute nodes have internet). Never wait blindly.
- Git push rule: push ONLY `main` (`git push -u origin main`), never `--all`/`--mirror`. Branch `pre-scrub-backup` and
  refs/original/ still contain public-dataset image renders (CelebA/IMDB, no redistribution); delete them once Reza
  confirms (`git branch -D pre-scrub-backup && rm -rf .git/refs/original`).
- PRODUCT GOAL (Reza, 13:00 10-02): must run on a phone; slow is acceptable. Ship two honest modes: fast (minutes,
  with a stated bound) and exhaustive/"more accurate, takes longer" (near-oracle). Search quality on common AND small
  objects must be good or nobody uses it; measure every mode against the oracle (judge on every item).
  Agreed order: (1) exhaustive mode + fast-vs-oracle gap, (2) reference photos for ANY subject (not just Apple-tagged
  humans) + pet-identity test, (3) per-crop vectors only where (1) shows the cheap stage loses photos.
- "WHO/WHAT" MUST BE ANYTHING (Reza, 13:30): person, animal, thing, place, a picture of a picture. Kinds of sameness:
  person=face model (done), animal=animal re-ID (MegaDescriptor-B-224 is clean vs DogFaceNet), thing=instance vectors on
  detector crops, place=landmark retrieval, picture-of-picture=copy detection. Every kind gets its own measured number
  on a public set (or self-generated known-answer set) before it is claimed. Open-vocab detector: OWLv2 (Apache-2.0).
