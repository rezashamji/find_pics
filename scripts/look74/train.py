"""RESULTS 74 steps 3-4: LoRA-train the phone's 4-bit-sim Qwen3-VL-4B as a yes/no LOOK judge, and score P(yes).
  python scripts/look74/train.py train --looks=tired,heavy,fit --out=<dir> [--epochs=2] [--neg=2]
  python scripts/look74/train.py score --adapter=<dir|none> --split=held --out=<parquet>      (all 3 looks, held-out wording + train wordings)
Labels: data/public/look74/{cand_*.parquet, teach_*.jsonl}; yes rules as in RESULTS 74. Base: models/qwen3vl_4b_mlx4sim."""
import glob, hashlib, json, math, os, random, sys, time
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import QUESTIONS, LOOKS, crop_boxed, judge_image, split_of

BASE = "models/qwen3vl_4b_mlx4sim"
LM_RE = (r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj\w*|out_proj)|"
         r"mlp\.(gate|up|down)_proj)")
VIS_RE = (r"model\.visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc(1|2)|fc(1|2)))|merger\.(linear_fc(1|2)|mlp\.\d+)|"
          r"deepstack_merger_list\.\d+\.linear_fc(1|2))")


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def yes_labels(lab):
    """RESULTS 74 yes rules; None (parse failure / missing) -> all NO."""
    if not lab:
        return dict(tired=0, heavy=0, fit=0)
    return dict(tired=int(lab["tired"] == "clearly"), heavy=int(lab["build"] in ("stocky", "heavy")),
                fit=int(lab["athletic"] == "yes" and lab["build"] in ("lean", "average")))


def load():
    C = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/public/look74/cand_*.parquet"))], ignore_index=True)
    T = {}
    for f in sorted(glob.glob("data/public/look74/teach_*.jsonl")):
        for l in open(f):
            r = json.loads(l); T[r["id"]] = r["label"]
    C = C[C.id.isin(T)].copy()
    Y = pd.DataFrame([yes_labels(T[i]) for i in C.id], index=C.index)
    C = pd.concat([C, Y], axis=1)
    C["split"] = [split_of(i) for i in C.id]
    return C


def crop_of(r):
    return judge_image(crop_boxed(Image.open(r["path"]).convert("RGB"), (r["x1"], r["y1"], r["x2"], r["y2"])))


class Model:
    def __init__(self, adapter=None, train=False):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(BASE); self.proc.tokenizer.padding_side = "left"
        tok = self.proc.tokenizer
        self.yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")})
        self.no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")})
        m = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
        if train:
            from peft import LoraConfig, get_peft_model
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
            cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="(" + LM_RE + "|" + VIS_RE + ")",
                             rank_pattern={r"model\.visual\..*": 16}, alpha_pattern={r"model\.visual\..*": 32})
            m = get_peft_model(m, cfg)
        elif adapter and adapter != "none":
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter).eval()
        else:
            m = m.eval()
        self.m = m

    def logit_margin(self, ims, qs):
        """log-odds of yes vs no (logsumexp over yes / no token variants) at the answer position."""
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer with one word: yes or no."}]}] for q in qs]
        texts = [self.proc.apply_chat_template(x, tokenize=False, add_generation_prompt=True, enable_thinking=False) for x in msgs]
        enc = self.proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda")
        lg = self.m(**enc, logits_to_keep=1).logits[:, -1].float()
        return torch.logsumexp(lg[:, self.yes], 1) - torch.logsumexp(lg[:, self.no], 1)


def train():
    looks = arg("looks", "tired,heavy,fit").split(","); out = Path(arg("out")); out.mkdir(parents=True, exist_ok=True)
    epochs, neg, bs, accum, lr = float(arg("epochs", "1")), int(arg("neg", "2")), 8, 2, float(arg("lr", "1e-4"))
    C = load(); C = C[C.split == "train"]
    ex = []
    for lk in looks:
        pos = C[C[lk] == 1]; ng = C[C[lk] == 0]
        ng = ng.sample(n=min(len(ng), neg * len(pos)), random_state=0)
        for r, y in [(x, 1) for x in pos.to_dict("records")] + [(x, 0) for x in ng.to_dict("records")]:
            for q in QUESTIONS[lk]["train"]:      # every crop asked with all 3 training wordings (RESULTS 74)
                ex.append((r, lk, y, q))
    random.Random(0).shuffle(ex)
    print("examples", len(ex), {lk: int(C[lk].sum()) for lk in looks}, flush=True)
    M = Model(train=True)
    params = [p for p in M.m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = math.ceil(len(ex) * epochs / (bs * accum)); warm = max(10, total // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / max(total, 1)))
    M.m.train(); order = []
    for e in range(math.ceil(epochs)):
        o = list(range(len(ex))); random.Random(e).shuffle(o); order += o
    order = order[:int(len(ex) * epochs)]
    t0 = time.time(); run = 0.0; step = 0
    for i0 in range(0, len(order) - bs + 1, bs):
        g = [ex[j] for j in order[i0:i0 + bs]]
        qs = [q for _, _, _, q in g]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = M.logit_margin([crop_of(r) for r, _, _, _ in g], qs)
        y = torch.tensor([float(t[2]) for t in g], device="cuda")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y) / accum
        loss.backward(); run += float(loss) * accum
        if (i0 // bs + 1) % accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 25 == 0:
                print(f"step {step}/{total} loss {run / (25 * accum):.4f} {time.time() - t0:.0f}s", flush=True); run = 0.0
            if step % 200 == 0:
                M.m.save_pretrained(out / "ckpt")
    M.m.save_pretrained(out / "final")
    print("TRAIN_DONE", step, f"{time.time() - t0:.0f}s", flush=True)


def score():
    ad = arg("adapter", "none"); split = arg("split", "held"); out = Path(arg("out"))
    C = load(); C = C[C.split == split].reset_index(drop=True)
    M = Model(adapter=ad)
    rows = []; t0 = time.time()
    qlist = [(lk, "held", QUESTIONS[lk]["heldout"]) for lk in LOOKS] + [(lk, "train0", QUESTIONS[lk]["train"][0]) for lk in LOOKS]
    for s in range(0, len(C), 8):
        g = C.iloc[s:s + 8]
        ims = [crop_of(r) for r in g.to_dict("records")]
        for lk, tag, q in qlist:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z = M.logit_margin(ims, [q] * len(g)).cpu().tolist()
            rows += [dict(id=i, look=lk, wording=tag, z=v, p=1 / (1 + math.exp(-v))) for i, v in zip(g.id, z)]
        if (s // 8) % 50 == 0:
            print(f"scored {s + len(g)}/{len(C)} {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_parquet(out)
    print("SCORE_DONE", len(rows), flush=True)


if __name__ == "__main__":
    {"train": train, "score": score}[sys.argv[1]]()
