"""RESULTS 74 step 1: face-detect a seeded random sample of the 313,816 licensed photos, keep subject-with-body candidates.
  python scripts/look74/cand.py --shard=k/K [--n=150000]  -> data/public/look74/cand_<k>.parquet (restartable per shard)"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import subject_ok


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def main():
    k, K = map(int, arg("shard", "0/1").split("/"))
    n = int(arg("n", "150000"))
    M = pd.read_parquet("data/public/extra_photos/final.parquet")
    M = M[M.ok].sample(n=min(n, len(M)), random_state=0).iloc[k::K].reset_index(drop=True)
    out = Path("data/public/look74"); out.mkdir(parents=True, exist_ok=True)
    f = out / f"cand_{k}.parquet"
    import onnxruntime as ort
    try:
        ort.preload_dlls(cuda=True, cudnn=True, msvc=False)
    except Exception as e:
        print("preload", e)
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="auraface", root=os.environ.get("INSIGHTFACE_HOME"), allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.5)
    print("providers", {m: x.session.get_providers()[0] for m, x in app.models.items()}, flush=True)
    pool = ThreadPoolExecutor(8)
    load = lambda p: np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1].copy()
    rows = []; t0 = time.time(); nface = 0
    for s in range(0, len(M), 256):
        part = M.iloc[s:s + 256]
        for r, arr in zip(part.itertuples(), pool.map(load, part.path)):
            fs = sorted([(float(x.det_score), [float(v) for v in x.bbox]) for x in app.get(arr)],
                        key=lambda t: -(t[1][3] - t[1][1]))
            if not fs:
                continue
            nface += 1
            H, W = arr.shape[:2]
            (sc, b), rest = fs[0], fs[1:]
            fh = b[3] - b[1]
            second = max([c[3] - c[1] for _, c in rest], default=0.0)
            ratio = fh / second if second > 0 else 99.0
            below = (H - b[3]) / fh if fh > 0 else 0
            if sc >= 0.7 and subject_ok(fh / H, below, ratio):
                rows.append(dict(id=r.id, src=r.src, path=r.path, w=W, h=H, x1=b[0], y1=b[1], x2=b[2], y2=b[3], score=sc,
                                 n_faces=len(fs), fh_frac=fh / H, below=below))
        if (s // 256) % 20 == 0:
            print(f"shard {k}: {s + len(part)}/{len(M)} photos, {nface} with a face, {len(rows)} kept, {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_parquet(f)
    pd.DataFrame(rows).to_parquet(f)
    print("CAND_DONE", k, len(M), nface, len(rows), flush=True)


if __name__ == "__main__":
    main()
