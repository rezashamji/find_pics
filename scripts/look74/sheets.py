"""RESULTS 74 eye-audit sheets (cluster, fp env). Blind: shuffled, caption = the look asked (never the teacher / judge answer).
  python scripts/look74/sheets.py audit  -> data/public/look74/s_audit/*.jpg + key_audit.json   (G2: teacher vs eye, TRAIN split)
  python scripts/look74/sheets.py top12 --tag=<name> --scores=<base.parquet>,<trained.parquet>   (G3, held-out split)
Native pixels: the source is <= 500 px, each crop is shown upscaled (LANCZOS) in a 640 px cell; the 900 px bar cannot be met."""
import json, os, random, sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import crop_boxed, LOOKS
from train import load

CAP = dict(tired="TIRED?", heavy="HEAVIER / OVERWEIGHT BUILD?", fit="FIT / LEAN / ATHLETIC?")


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def make(items, outdir, prefix):
    """items: list of (id, look, extra dict); written 6 per sheet (3x2), cell 640."""
    outdir.mkdir(parents=True, exist_ok=True)
    C = load().set_index("id")
    key = []
    for s in range(0, len(items), 6):
        sheet = Image.new("RGB", (1920, 1280), (25, 25, 25))
        for j, (i, lk, ex) in enumerate(items[s:s + 6]):
            r = C.loc[i]
            im = Image.open(r.path).convert("RGB")
            c = crop_boxed(im, (r.x1, r.y1, r.x2, r.y2))
            sc = 620 / max(c.size)
            c = c.resize((max(1, int(c.width * sc)), max(1, int(c.height * sc))), Image.LANCZOS)
            ox, oy = (j % 3) * 640, (j // 3) * 640
            sheet.paste(c, (ox + 10, oy + 10))
            d = ImageDraw.Draw(sheet)
            d.rectangle([ox, oy, ox + 250, oy + 16], fill=(0, 0, 0))
            d.text((ox + 4, oy + 2), f"#{j + 1}  {CAP[lk]}", fill=(255, 255, 0))
            key.append(dict(sheet=f"{prefix}_{s // 6 + 1:02d}.jpg", number=j + 1, id=i, look=lk, **ex))
        sheet.save(outdir / f"{prefix}_{s // 6 + 1:02d}.jpg", quality=95)
    return key


def audit():
    C = load(); C = C[C.split == "train"]
    rng = random.Random(74); items = []
    for lk in LOOKS:
        y = sorted(C[C[lk] == 1].id); n = sorted(C[C[lk] == 0].id)
        for i in rng.sample(y, min(30, len(y))): items.append((i, lk, dict(teacher=1)))
        for i in rng.sample(n, 30): items.append((i, lk, dict(teacher=0)))
        print(lk, "teacher-yes in train", len(y), "of", len(C), flush=True)
    rng.shuffle(items)
    key = make(items, Path("data/public/look74/s_audit"), "a")
    Path("data/public/look74/key_audit.json").write_text(json.dumps(key, indent=1))
    print("AUDIT_SHEETS", len(items), flush=True)


def top12():
    tag = arg("tag"); fs = arg("scores").split(",")
    S = [pd.read_parquet(f) for f in fs]
    items = {}
    for name, d in zip(("base", "trained"), S):
        for lk in arg('looks','heavy').split(','):
            t = d[(d.look == lk) & (d.wording == "held")]
            t = t.merge(load()[["id", lk]].rename(columns={lk: "teacher"}), on="id")
            yes = t[t.teacher == 1]; no = t[t.teacher == 0].sample(n=min(len(t[t.teacher == 0]), 3 * len(yes)), random_state=74).head(400 - len(yes))
            pool = pd.concat([yes, no]).sort_values(["z", "id"], ascending=[False, True])
            for i in pool.id.head(12):
                items.setdefault((i, lk), {})[name] = 1
    keys = sorted(items); random.Random(7474).shuffle(keys)
    key = make([(i, lk, dict(in_=list(items[(i, lk)]))) for i, lk in keys], Path(f"data/public/look74/s_{tag}"), "t")
    Path(f"data/public/look74/key_{tag}.json").write_text(json.dumps(key, indent=1))
    print("TOP12_SHEETS", len(keys), flush=True)


if __name__ == "__main__":
    {"audit": audit, "top12": top12}[sys.argv[1]]()
