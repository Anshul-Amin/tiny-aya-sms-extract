"""Builds notebooks/stage2_router.ipynb: can a router send only the hard messages to a large model?"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Stage 2 · Hybrid routing with Fire v3 as the small model

**Tiny Aya SMS Extract** · Anshul J Amin · Lexsi AI Safety & Alignment Hackathon, Track 1

Fire v2 (3B, on-device) and Llama-3.3-70B make different mistakes: on unseen formats Llama is right on every message
Fire gets wrong. A router that forwards only the messages Fire is likely to get wrong would combine Fire's cost and
privacy with Llama's coverage. The router cannot see whether a format is new, so it needs a signal it can compute on
any SMS. We test two:

1. **Confidence**: during greedy decoding we record the probability of every generated token; a message's score is the
   lowest token probability in its answer (low = the model was unsure about some value).
2. **Novelty**: 1 − the highest cosine similarity between the SMS and any training SMS
   (multilingual MiniLM embeddings); unfamiliar formats should be far from all training messages.

Thresholds are set on the **dev set** (seen formats only) so that a chosen share of dev messages would be routed;
they are then applied unchanged to every test set. For each test set we report the share routed and the combined
exact match when routed messages take Llama's few-shot answer (from the frontier run).
""")

code(r'''
import os, sys, json, time, subprocess, shutil
SEED = 7
FIRE         = "CohereLabs/tiny-aya-fire"
ADAPTER_REPO = "Meowniece/tiny-aya-sms-extract-fire-v3-lora"
V2_DATA      = "Meowniece/tiny-aya-sms-extract-v2-data"
V3_DATA      = "Meowniece/tiny-aya-sms-extract-v3-data"
LARGE        = "llama_3_3_70b"
EMBEDDER     = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SPLITS = ["dev", "test_id", "test_ood", "challenge", "test_id_rephrased", "test_ood_rephrased", "challenge_rephrased", "unrelated"]
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("work_router")
for d in ["src", "data", "results"]:
    os.makedirs(f"{WORK}/{d}", exist_ok=True)
def secret(name):
    if os.environ.get(name): return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None
if secret("HF_TOKEN"): os.environ["HF_TOKEN"] = secret("HF_TOKEN")
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(("OK   " if r.returncode == 0 else "FAIL ") + " ".join(map(str, cmd[-4:])))
    if r.returncode: print(r.stderr[-2500:])
    return r
run([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub"])
PY = f"{WORK}/env/bin/python"
run([sys.executable, "-m", "uv", "venv", f"{WORK}/env", "--python", "3.12"])
run([sys.executable, "-m", "uv", "pip", "install", "--python", PY, "torch", "transformers>=5", "peft", "accelerate",
     "sentence-transformers", "huggingface_hub", "sentencepiece", "protobuf"])
r = run([PY, "-c", "import torch, transformers, peft, sentence_transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"])
print(r.stdout.strip())
''')

for path in ["src/smsgen.py", "src/scoring.py"]:
    content = read(path)
    code(f"# ---- {path} ----\nCONTENT = {content!r}\n"
         f"open(f\"{{WORK}}/{path}\", \"w\", encoding=\"utf-8\").write(CONTENT)\n"
         f"print('wrote {path}', len(CONTENT), 'chars')")

code(r'''
from huggingface_hub import hf_hub_download, login
if os.environ.get("HF_TOKEN"): login(token=os.environ["HF_TOKEN"])
src = {"dev": V2_DATA, "test_id": V2_DATA, "test_ood": V2_DATA, "challenge": V2_DATA, "train": V2_DATA}
for sp in SPLITS + ["train"]:
    repo = src.get(sp, V3_DATA)
    shutil.copy(hf_hub_download(repo, f"data/{sp}.jsonl", repo_type="dataset"), f"{WORK}/data/{sp}.jsonl")
    if sp != "dev" and sp != "train":
        try:
            shutil.copy(hf_hub_download(V3_DATA, f"results/frontier/predictions_{LARGE}_few_shot_{sp}.jsonl", repo_type="dataset"),
                        f"{WORK}/data/large_{sp}.jsonl")
        except Exception as e:
            print("no large-model predictions for", sp, str(e)[:80])
print(sorted(os.listdir(f"{WORK}/data")))
''')

code(r'''
SCRIPT = r"""
import os, sys, json, math
W = sys.argv[1]; cfg = json.loads(sys.argv[2])
sys.path.insert(0, f"{W}/src")
import torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from smsgen import build_messages
import scoring as S

def rows(sp): return [json.loads(l) for l in open(f"{W}/data/{sp}.jsonl", encoding="utf-8") if l.strip()]
tok = AutoTokenizer.from_pretrained(cfg["fire"]); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained(cfg["fire"], dtype=torch.bfloat16, device_map={"": "cuda"})
m = PeftModel.from_pretrained(m, cfg["adapter"]).merge_and_unload().eval()
stop = set(m.generation_config.eos_token_id if isinstance(m.generation_config.eos_token_id, list) else [m.generation_config.eos_token_id])
stop.add(tok.pad_token_id)

class Rec(LogitsProcessor):
    def __init__(self): self.p = []
    def __call__(self, input_ids, scores):
        self.p.append(torch.softmax(scores.float(), -1).max(-1).values.cpu()); return scores

emb = SentenceTransformer(cfg["embedder"], device="cuda")
train = emb.encode([r["sms"] for r in rows("train")], batch_size=256, normalize_embeddings=True, convert_to_tensor=True)

out = []
for sp in cfg["splits"]:
    R = rows(sp)
    prompts = [tok.apply_chat_template(build_messages(r["sms"]), tokenize=False, add_generation_prompt=True) for r in R]
    order = sorted(range(len(R)), key=lambda i: len(prompts[i]))
    res = [None] * len(R)
    for k in range(0, len(order), 16):
        idx = order[k:k + 16]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        rec = Rec()
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id,
                           logits_processor=LogitsProcessorList([rec]))
        new = g[:, enc["input_ids"].shape[1]:].cpu()
        P = torch.stack(rec.p, 1)  # [B, T]
        for j, i in enumerate(idx):
            toks = new[j].tolist(); ps = P[j].tolist()
            n = next((t for t, x in enumerate(toks) if x in stop), len(toks))
            vals = ps[:max(n, 1)]
            res[i] = {"text": tok.decode(new[j], skip_special_tokens=True), "min_p": min(vals),
                      "mean_logp": sum(math.log(max(v, 1e-12)) for v in vals) / len(vals)}
    E = emb.encode([r["sms"] for r in R], batch_size=256, normalize_embeddings=True, convert_to_tensor=True)
    sim = (E @ train.T).max(1).values.cpu().tolist()
    for r, x, s in zip(R, res, sim):
        sc = S.score_example(x["text"], r["gold"])
        out.append({"split": sp, "id": r["id"], "em": bool(sc["exact_match"]), "min_p": x["min_p"],
                    "mean_logp": x["mean_logp"], "novelty": 1 - s})
    print(sp, len(R), "EM", round(100 * sum(o["em"] for o in out if o["split"] == sp) / len(R), 1), flush=True)
with open(f"{W}/results/router_signals.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
print("done")
"""
open(f"{WORK}/router_run.py", "w").write(SCRIPT)
cfg = {"fire": FIRE, "adapter": ADAPTER_REPO, "embedder": EMBEDDER, "splits": SPLITS}
t0 = time.time()
p = subprocess.run([PY, f"{WORK}/router_run.py", WORK, json.dumps(cfg)], capture_output=True, text=True)
print(p.stdout[-3000:]); print(p.stderr[-3000:] if p.returncode else "")
print(f"exit {p.returncode} after {(time.time() - t0) / 60:.1f} min")
''')

md("## Routing results")
code(r'''
import json, math
sig = [json.loads(l) for l in open(f"{WORK}/results/router_signals.jsonl")]
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
large = {}
for sp in SPLITS:
    p = f"{WORK}/data/large_{sp}.jsonl"
    if os.path.exists(p):
        large.update({(sp, r["id"]): bool(r["exact_match"]) for r in load(p)})
dev = [s for s in sig if s["split"] == "dev"]
def quantile(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, max(0, int(q * len(xs))))]
def score(s, kind):
    if kind == "confidence": return -s["min_p"]            # higher = more suspicious
    if kind == "novelty": return s["novelty"]
ROUTERS = {}
for kind in ["confidence", "novelty"]:
    for b in [0.05, 0.10]:
        ROUTERS[f"{kind}@{int(b * 100)}%dev"] = (kind, quantile([score(s, kind) for s in dev], 1 - b))
lines = ["| Test set | n | Fire | Llama-70B | " + " | ".join(f"{k}: routed / EM" for k in ROUTERS) + " | oracle |",
         "|---|---|---|---|" + "---|" * len(ROUTERS) + "---|"]
summary = {}
for sp in SPLITS[1:]:
    S_ = [s for s in sig if s["split"] == sp and (sp, s["id"]) in large]
    if not S_: continue
    n = len(S_); fire = sum(s["em"] for s in S_) / n; lg = sum(large[(sp, s["id"])] for s in S_) / n
    orc = sum(s["em"] or large[(sp, s["id"])] for s in S_) / n
    cells = []; summary[sp] = {"n": n, "fire": fire, "large": lg, "oracle": orc}
    for name, (kind, thr) in ROUTERS.items():
        routed = [score(s, kind) > thr for s in S_]
        hyb = sum((large[(sp, s["id"])] if r else s["em"]) for s, r in zip(S_, routed)) / n
        cells.append(f"{100 * sum(routed) / n:.0f}% / {100 * hyb:.1f}")
        summary[sp][name] = {"routed": sum(routed) / n, "em": hyb}
    lines.append(f"| {sp} | {n} | {100 * fire:.1f} | {100 * lg:.1f} | " + " | ".join(cells) + f" | {100 * orc:.1f} |")
TABLE = "\n".join(lines); print(TABLE)
# how well does each signal separate Fire's errors from its correct answers? (AUROC, per test set)
def auroc(pos, neg):
    if not pos or not neg: return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))
au = {}
for sp in SPLITS[1:]:
    S_ = [s for s in sig if s["split"] == sp]
    au[sp] = {k: auroc([score(s, k) for s in S_ if not s["em"]], [score(s, k) for s in S_ if s["em"]]) for k in ["confidence", "novelty"]}
print("AUROC of each signal for detecting Fire's errors:", json.dumps(au, indent=1))
json.dump({"summary": summary, "auroc": au, "thresholds": {k: v[1] for k, v in ROUTERS.items()}},
          open(f"{WORK}/results/router_results.json", "w"), indent=1)
open(f"{WORK}/results/router_table.md", "w").write(TABLE + "\n")
from huggingface_hub import HfApi
api = HfApi()
for f in ["router_signals.jsonl", "router_results.json", "router_table.md"]:
    api.upload_file(path_or_fileobj=f"{WORK}/results/{f}", path_in_repo=f"results/router_v3/{f}", repo_id=V3_DATA,
                    repo_type="dataset", commit_message="Hybrid routing (Fire v3): confidence and novelty signals")
print("uploaded")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "stage2_router_v3.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out, "cells:", len(cells))
