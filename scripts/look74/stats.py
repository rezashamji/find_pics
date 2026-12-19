import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load
import json, glob, collections
C = load()
print("labelled", len(C), C.split.value_counts().to_dict())
for lk in ("tired", "heavy", "fit"):
    print(lk, "yes train", int(C[(C.split == "train")][lk].sum()), "held", int(C[(C.split == "held")][lk].sum()))
bad = sum(1 for f in glob.glob("data/public/look74/teach_*.jsonl") for l in open(f) if json.loads(l)["label"] is None)
print("unparsed", bad)
T = [json.loads(l)["label"] for f in glob.glob("data/public/look74/teach_*.jsonl") for l in open(f)]
T = [t for t in T if t]
for k in ("tired", "build", "athletic"):
    print(k, collections.Counter(t[k] for t in T))
