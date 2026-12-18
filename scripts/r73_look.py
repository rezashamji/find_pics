"""RESULTS 73: LOOK person albums ('tired'). Public DISBench people only.
  sheets --stage=1|2   (CPU)  blind 4-photo eye-label sheets + key (key is never pulled before the labels are written)
  gen                  (GPU, vLLM env, gpu_small) the phone judge, three new 'tired' wordings, every photo of the 32 people
Run from the find_pics root with PYTHONPATH=<clone>/src and <clone>/eval on sys.path via the cluster's own eval dir."""
import glob, json, os, random, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("eval/look_r73")
SRC = Path("eval/vector_first_person")
MODEL = os.path.abspath("models/q3vl4b_real")
Q = {
    "Q0": "Does the person in the red box look tired?",
    "Q1": "Does the person in the red box look exhausted, with drooping eyelids, bags under the eyes, a yawn, or a slumped posture?",
    "Q2": "Is the person in the red box yawning, or do their eyes look heavy and half-closed from tiredness?",
    "Q3": "Does the person in the red box look worn out and in need of sleep?",
}


def arg(name, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def load_q0():
    fs = sorted(glob.glob(str(SRC / "pp" / "*.parquet"))) + sorted(glob.glob(str(SRC / "part*.parquet")))
    D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates(["person", "cond", "item_id"])
    t = D[D.cond == "tired"].reset_index(drop=True)
    t["rel"] = t.groupby("person").p.rank(pct=True)
    return t


def sheets():
    from PIL import Image, ImageDraw
    stage = int(arg("stage", "1"))
    t = load_q0()
    if stage == 1:
        y = t.p >= 0.7; k = (t.rel > 0.5) & ~y; d = ~y & ~(t.rel > 0.5)
        rng = random.Random(73)
        pick = []
        for name, m in (("Y", y), ("K", k), ("D", d)):
            ids = sorted(t[m].item_id.astype(str))
            for i in rng.sample(ids, 16):
                pick.append((i, name))
        meta = {i: dict(stratum=s) for i, s in pick}
    else:
        n = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(OUT / "pp" / "*.parquet")))], ignore_index=True)
        meta = {}
        for qn in ("Q0", "Q1", "Q2", "Q3"):
            col = t[["person", "item_id", "p"]].rename(columns={"p": "P"}) if qn == "Q0" else \
                n[["person", "item_id", qn]].rename(columns={qn: "P"})
            col = col.assign(item_id=col.item_id.astype(str)).sort_values(["person", "P", "item_id"], ascending=[True, False, True])
            for per, g in col.groupby("person"):
                i = str(g.item_id.iloc[0]); meta.setdefault(i, {}).setdefault("top1", []).append(qn)
        pick = [(i, "top1") for i in meta]
    rng = random.Random(7373 + stage)
    rng.shuffle(pick)
    info = t.assign(item_id=t.item_id.astype(str)).drop_duplicates("item_id").set_index("item_id")
    od = OUT / f"s{stage}"; od.mkdir(parents=True, exist_ok=True)
    key = []
    for s in range(0, len(pick), 4):
        sheet = Image.new("RGB", (1000, 1000), (20, 20, 20))
        for j, (i, _) in enumerate(pick[s:s + 4]):
            r = info.loc[i]
            im = Image.open(r.path).convert("RGB")
            sx, sy = im.width / float(r.img_w), im.height / float(r.img_h)
            x1, y1, x2, y2 = r.x1 * sx, r.y1 * sy, r.x2 * sx, r.y2 * sy
            w, h = x2 - x1, y2 - y1
            box = (max(0, x1 - .5 * w), max(0, y1 - .4 * h), min(im.width, x2 + .5 * w), min(im.height, y2 + 1.2 * h))
            dr = ImageDraw.Draw(im); dr.rectangle(box, outline=(255, 0, 0), width=3)
            sc = min(1.0, 500 / max(im.size)) if max(im.size) > 500 else 1.0
            if sc < 1: im = im.resize((int(im.width * sc), int(im.height * sc)))
            ox, oy = (j % 2) * 500, (j // 2) * 500
            sheet.paste(im, (ox, oy))
            ImageDraw.Draw(sheet).text((ox + 6, oy + 4), str(j + 1), fill=(255, 255, 0))
            key.append(dict(sheet=f"r73_s{stage}_{s // 4 + 1:02d}.jpg", number=j + 1, item_id=i, person=r.person, **meta[i]))
        sheet.save(od / f"r73_s{stage}_{s // 4 + 1:02d}.jpg", quality=95)
    (OUT / f"key_s{stage}.json").write_text(json.dumps(key, indent=1))
    print("SHEETS", stage, len(pick), "photos", (len(pick) + 3) // 4, "sheets", flush=True)


def gen():
    os.environ["FP_VLM_MODEL"] = MODEL
    sys.path.insert(0, "eval")
    from findpics import store
    from findpics.engine import _judge_rows
    from eval_vector_first_person import people_of
    t = load_q0()
    want = set(t.person)
    idx = store.load("data/public/index_disbench")
    user_of = idx.items.path.str.extract(r"/images/images/([^/]+)/")[0].to_numpy()
    from findpics.vlm import VLLMJudge
    J = VLLMJudge(model=MODEL, gpu_mem=0.70)
    pdir = OUT / "pp"; pdir.mkdir(parents=True, exist_ok=True)
    for u in sorted(set(user_of)):
        if not any(w.startswith(u + "#") for w in want):
            continue
        sub = store.subset(idx, np.where(user_of == u)[0])
        for p in people_of(sub):
            per = f"{u}#{p['group']}"
            if per not in want:
                continue
            f = pdir / (per.replace("@", "_").replace("#", "_g") + ".parquet")
            if f.exists():
                continue
            ids = sub.items.item_id.astype(str).to_numpy()[p["rows"]]
            ref = set(t[t.person == per].item_id.astype(str))
            assert set(ids) == ref, (per, len(ids), len(ref))
            d = pd.DataFrame(dict(person=per, item_id=ids))
            for qn in ("Q1", "Q2", "Q3"):
                d[qn] = _judge_rows(sub, J, p["rows"], p["best"], Q[qn], crop_person="box")
                print(per, qn, "yes", int((d[qn] >= 0.7).sum()), "/", len(d), flush=True)
            d.to_parquet(f)
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    {"sheets": sheets, "gen": gen}[sys.argv[1]]()
