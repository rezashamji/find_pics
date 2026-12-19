"""RESULTS 74 step 2: the 27B teacher labels each boxed person crop (tired / build / athletic).
  python scripts/look74/teach.py --shard=k/K [--max=N]  -> data/public/look74/teach_<k>.jsonl (restartable)
Needs data/public/look74/cand_*.parquet (cand.py). vLLM env, one RTX PRO 6000 (FP8 27B)."""
import base64, io, json, os, re, sys, time, glob
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import crop_boxed, judge_image

PROMPT = """The photo shows one person marked by a red box (drawn around their head and shoulders). Judge ONLY that person.
Answer with one JSON object and nothing else:
{"evidence": "<one short sentence: how big and readable the face is, how much of the body is visible, the clothing>", "face_readable": true or false, "tired": "clearly" or "no" or "cannot_tell", "build": "lean" or "average" or "stocky" or "heavy" or "cannot_tell", "athletic": "yes" or "no" or "cannot_tell"}
Rules:
- tired = "clearly" only when tiredness is visible: drooping or half-closed eyes, yawning, dark bags under the eyes, an exhausted slumped posture. A neutral, smiling, squinting-in-the-sun or looking-away face is "no". "cannot_tell" when the face is too small, blurred or hidden to read.
- build describes the body only when enough of the torso is visible. Do not judge from camera angle, wide-angle distortion, loose or layered clothing, or pose; if clothes or pose hide the body shape answer "cannot_tell". "stocky" = clearly broad or thick body, "heavy" = clearly overweight.
- athletic = "yes" only for a visibly muscular or lean sporty physique (or a clearly fit body in a sport or exercise setting); "no" for a visible non-athletic body; "cannot_tell" when the body is hidden."""


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def url(r):
    im = Image.open(r.path).convert("RGB")
    c = judge_image(crop_boxed(im, (r.x1, r.y1, r.x2, r.y2)))
    b = io.BytesIO(); c.save(b, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def parse(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        j = json.loads(m.group(0))
    except Exception:
        return None
    ok = (j.get("tired") in ("clearly", "no", "cannot_tell") and j.get("build") in ("lean", "average", "stocky", "heavy", "cannot_tell")
          and j.get("athletic") in ("yes", "no", "cannot_tell"))
    return j if ok else None


def main():
    k, K = map(int, arg("shard", "0/1").split("/"))
    C = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/public/look74/cand_*.parquet"))], ignore_index=True)
    C = C.sort_values("id").reset_index(drop=True)
    if arg("max"):
        C = C.iloc[:int(arg("max"))]
    C = C.iloc[k::K]
    f = Path(f"data/public/look74/teach_{k}.jsonl")
    have = set()
    if f.exists():
        for l in open(f):
            try: have.add(json.loads(l)["id"])
            except Exception: pass
    C = C[C.id.isin(have) == False]  # noqa: E712
    print("to label", len(C), flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model="Qwen/Qwen3.5-27B-FP8", max_model_len=4096, gpu_memory_utilization=0.90, limit_mm_per_prompt={"image": 1},
              trust_remote_code=True, enable_prefix_caching=True, max_num_seqs=128)
    sp = SamplingParams(temperature=0.0, max_tokens=160)
    pool = ThreadPoolExecutor(16); t0 = time.time(); n = 0
    for s in range(0, len(C), 512):
        part = C.iloc[s:s + 512]
        urls = list(pool.map(url, part.itertuples()))
        outs = llm.chat([[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}, {"type": "text", "text": PROMPT}]}]
                         for u in urls], sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
        with open(f, "a") as fo:
            for r, o in zip(part.itertuples(), outs):
                t = o.outputs[0].text
                fo.write(json.dumps(dict(id=r.id, label=parse(t), raw=t[:400])) + "\n")
        n += len(part)
        print(f"shard {k}: {n}/{len(C)} {time.time() - t0:.0f}s", flush=True)
    print("TEACH_DONE", flush=True)


if __name__ == "__main__":
    main()
