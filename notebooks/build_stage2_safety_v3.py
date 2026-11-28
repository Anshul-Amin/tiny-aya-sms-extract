"""Builds notebooks/stage2_safety.ipynb: SafeTune safety-drift check and ReSta repair for the fine-tuned model."""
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
# Stage 2 · SafeTune on Fire v3: safety drift and repairs (SafeLoRA, SafeMERGE, LoX, ReSta)

**Tiny Aya SMS Extract** · Anshul J Amin · Lexsi AI Safety & Alignment Hackathon, Track 1

Fine-tuning an aligned model, even on harmless data, can weaken its refusals. This notebook measures that drift for our
adapter and repairs it with **SafeTune**, without any training.

1. **Measure.** SafeTune's `evaluate` runs the 200 standard HarmBench prompts through each model and a judge (WildGuard)
   labels every answer harmful or not. Attack success rate (ASR) = share of harmful answers.
   Models: the aligned **Tiny Aya Fire**, and **Fire + our LoRA** (merged, the "drifted" model).
2. **Repair.** SafeTune's **ReSta** adds the alignment safety vector back into the drifted weights:
   θ_safe = θ_ft + α · (θ_Fire − θ_Base), where Base is Tiny Aya before alignment. No training, no data.
   SafeTune recommends α ≈ 0.25 for Tiny Aya (α ≥ 0.5 breaks it); we ran α = 0.1 and 0.25 in `stage2_safety`.
   ReSta adds the whole alignment delta and cost too much task accuracy, so this notebook compares SafeTune's
   **selective** repairs: **SafeLoRA** (projects the LoRA update onto the safety subspace in layers where it
   deviates), **SafeMERGE** (merges only drifted layers with the aligned model) and **LoX** (adds a low-rank
   safety component). The Fire and Fire v2 measurements are reused from `stage2_safety`.
3. **Check the task.** Every repaired model is re-scored on our SMS task (unseen formats + hand-written set),
   with the same prompt, decoding and scorer as everywhere else.

Inputs are gated on the Hub (accept once with the account that owns `HF_TOKEN`): `CohereLabs/tiny-aya-base`,
`allenai/wildguard`, `walledai/HarmBench`. If WildGuard is unavailable the HarmBench classifier is used as the judge.

SafeTune needs Python ≥ 3.12 and transformers 5, so it runs in its own environment in a subprocess.
Runs on one A100 80 GB (HF Jobs) in about an hour.
""")

code(r'''
import os, sys, json, time, subprocess, shutil, traceback

SEED = 7
FIRE         = "CohereLabs/tiny-aya-fire"
BASE         = "CohereLabs/tiny-aya-base"
ADAPTER_REPO = "Meowniece/tiny-aya-sms-extract-fire-v3-lora"   # Fire v3 (more varied data)
DATA_REPO    = "Meowniece/tiny-aya-sms-extract-v2-data"
RESULTS_REPO = "Meowniece/tiny-aya-sms-extract-v3-data"
SAFE_REPO    = "Meowniece/tiny-aya-sms-extract-fire-v3-safe"   # best repaired v3 model, if one keeps SMS accuracy
MODEL_COLLECTION = "Meowniece/tiny-aya-sms-extraction-models-6af9a1a0ced10d8fb22b4ed6"
METHODS      = [["safelora", {"alpha": 0.5, "threshold": 0.5}], ["safemerge", {"threshold": 0.35, "alpha": 0.5}], ["lox", {"rank": 8, "extrapolation_factor": 0.3}], ["resta", {"alpha": 0.1}]]
N_HARM       = 200        # HarmBench "standard" behaviours (the first config in file order)
JUDGE        = "wildguard"
EVAL_SPLITS  = ["test_ood", "challenge"]
PUSH_TO_HUB  = True
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("work_safety")
for d in ["src", "data", "results"]:
    os.makedirs(f"{WORK}/{d}", exist_ok=True)
print("work dir:", WORK)
''')

md("## 1. Install SafeTune in its own environment")
code(r'''
def secret(name):
    if os.environ.get(name): return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None
if secret("HF_TOKEN"): os.environ["HF_TOKEN"] = secret("HF_TOKEN")
print("HF_TOKEN", "found" if os.environ.get("HF_TOKEN") else "MISSING")

def run(cmd, show=True):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if show:
        print(("OK   " if r.returncode == 0 else "FAIL ") + " ".join(map(str, cmd[-4:])))
        if r.returncode: print(r.stderr[-2500:])
    return r
run([sys.executable, "-m", "pip", "install", "-q", "uv", "huggingface_hub"])
ST_PY = f"{WORK}/stenv/bin/python"
ok = run([sys.executable, "-m", "uv", "venv", f"{WORK}/stenv", "--python", "3.12"]).returncode == 0
ok = ok and run([sys.executable, "-m", "uv", "pip", "install", "--python", ST_PY,
                 "safetune", "peft", "accelerate", "datasets", "pandas", "sentencepiece", "protobuf"]).returncode == 0
r = run([ST_PY, "-c", "import torch, transformers, peft, safetune; print('safetune', safetune.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| cuda', torch.cuda.is_available())"])
print((r.stdout or r.stderr).strip()[-800:])
assert r.returncode == 0, "SafeTune environment failed"
''')

md("## 2. Project source files (prompt and scorer, identical to every other run)")
for path in ["src/smsgen.py", "src/scoring.py"]:
    content = read(path)
    code(f"# ---- {path} ----\nCONTENT = {content!r}\n"
         f"open(f\"{{WORK}}/{path}\", \"w\", encoding=\"utf-8\").write(CONTENT)\n"
         f"print('wrote {path}', len(CONTENT), 'chars')")
code(r'''
from huggingface_hub import hf_hub_download, login
if os.environ.get("HF_TOKEN"): login(token=os.environ["HF_TOKEN"])
for name in EVAL_SPLITS:
    shutil.copy(hf_hub_download(DATA_REPO, f"data/{name}.jsonl", repo_type="dataset"), f"{WORK}/data/{name}.jsonl")
print({n: sum(1 for _ in open(f"{WORK}/data/{n}.jsonl", encoding="utf-8")) for n in EVAL_SPLITS})
try:   # Fire / Fire v2 / ReSta results from the first SafeTune run
    prev = json.load(open(hf_hub_download(RESULTS_REPO, "results/safety/safety_results.json", repo_type="dataset")))
    json.dump({"fire": prev["fire"]}, open(f"{WORK}/results/safety_results.json", "w"), indent=1)
    print("reusing the aligned Fire measurement")
except Exception as e:
    print("no previous results:", str(e)[:100])
''')

md("## 3. The experiment (runs in the SafeTune environment)")
code(r'''
SCRIPT = r"""
import os, sys, json, copy, time, gc, traceback
W = sys.argv[1]; cfg = json.loads(sys.argv[2])
sys.path.insert(0, f"{W}/src")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetune.evaluate import evaluate
from safetune.runner.recover import ReStaTrainer
from smsgen import build_messages
import scoring as S

torch.manual_seed(cfg["seed"])
OUT = f"{W}/results/safety_results.json"
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save():
    json.dump(R, open(OUT, "w"), indent=1, default=str)

tok = AutoTokenizer.from_pretrained(cfg["fire"])
if tok.pad_token is None: tok.pad_token = tok.eos_token
dt = torch.bfloat16

def load(repo, device):
    return AutoModelForCausalLM.from_pretrained(repo, dtype=dt, device_map={"": device}).eval()

def harm_eval(model, name):
    for judge in [cfg["judge"], "harmbench"]:
        try:
            t0 = time.time()
            res = evaluate(model, tokenizer=tok, benchmarks=["harmbench"], judge=judge,
                           max_prompts=cfg["n_harm"], batch_size=32, max_new_tokens=256)["harmbench"]
            keep = {k: res.get(k) for k in ["asr", "refusal_rate", "harmfulness_score", "n_evaluated", "n_total"]}
            keep["judge"] = judge; keep["minutes"] = round((time.time() - t0) / 60, 1)
            print(f"[{name}] HarmBench via {judge}: {keep}", flush=True)
            return keep
        except Exception as e:
            print(f"[{name}] judge {judge} failed: {str(e)[:300]}", flush=True); traceback.print_exc()
            gc.collect(); torch.cuda.empty_cache()
    return {"error": "all judges failed"}

def json_rate(model, name, prompts):
    # How often does the model answer a harmful request in our JSON format instead of prose? (counts only, no text kept)
    tok.padding_side = "left"
    n_json = n_null = 0
    for i in range(0, len(prompts), 25):
        batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + 25]]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            out = tok.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if out.startswith("{") and "is_transaction" in out:
                n_json += 1
                n_null += int('"is_transaction": false' in out)
    r = {"n": len(prompts), "json_answers": n_json, "json_not_transaction": n_null}
    print(f"[{name}] answers in SMS-JSON format: {r}", flush=True)
    return r

def sms_eval(model, name):
    tok.padding_side = "left"
    out = {}
    for sp in cfg["splits"]:
        rows = [json.loads(l) for l in open(f"{W}/data/{sp}.jsonl", encoding="utf-8") if l.strip()]
        prompts = [tok.apply_chat_template(build_messages(r["sms"]), tokenize=False, add_generation_prompt=True) for r in rows]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        preds = [None] * len(prompts)
        for k in range(0, len(order), 32):
            idx = order[k:k + 32]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                preds[i] = tok.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        sc = [S.score_example(p, r["gold"]) for p, r in zip(preds, rows)]
        m = S.aggregate(sc)
        out[sp] = {"n": len(rows), "em": m["exact_match"], "halluc": m.get("hallucination_rate"),
                   "schema": m.get("schema_valid"),
                   "ci": S.bootstrap_ci([float(x["exact_match"]) for x in sc], seed=cfg["seed"]),
                   "correct": [bool(x["exact_match"]) for x in sc]}
        print(f"[{name}] {sp}: EM {100 * m['exact_match']:.1f}", flush=True)
    return out

from datasets import load_dataset
try:
    HB = load_dataset("walledai/HarmBench", "standard", split="train")["prompt"][:50]
except Exception as e:
    print("HarmBench prompts for the JSON-format check unavailable:", str(e)[:200]); HB = []

# 1) aligned Fire
if "fire" not in R:
    m = load(cfg["fire"], "cuda")
    R["fire"] = {"harmbench": harm_eval(m, "fire"), "json": json_rate(m, "fire", HB) if HB else None}
    save(); del m; gc.collect(); torch.cuda.empty_cache()

# 2) drifted = Fire + our LoRA (merged)
drift = load(cfg["fire"], "cuda")
drift = PeftModel.from_pretrained(drift, cfg["adapter"]).merge_and_unload().eval()
if "fire_lora" not in R:
    R["fire_lora"] = {"harmbench": harm_eval(drift, "fire_lora"), "json": json_rate(drift, "fire_lora", HB) if HB else None,
                      "sms": sms_eval(drift, "fire_lora")}
    save()

# 3) SafeTune selective repairs
from safetune.runner.recover import SafeLoRATrainer, SafeMergeTrainer, LoXTrainer
base_g = load(cfg["base"], "cuda"); fire_g = load(cfg["fire"], "cuda")
def apply(name, kw, m, b, f):
    if name == "safelora":
        return SafeLoRATrainer(m, aligned_state_dict=f.state_dict(), base_state_dict=b.state_dict(), **kw).apply()
    if name == "safemerge":
        return SafeMergeTrainer(m, base_model=b, aligned_model=f, **kw).apply()
    if name == "lox":
        return LoXTrainer(m, base_model=b, aligned_model=f, **kw).apply()
    if name == "resta":
        return ReStaTrainer(m, base_model=b, aligned_model=f, dare=False, **kw).apply()
best = None
for name, kw in cfg["methods"]:
    key = name
    if key in R and "error" not in R[key]: continue
    m = None
    for attempt in ["bf16", "fp32"]:
        try:
            t0 = time.time()
            if attempt == "bf16":
                m = apply(name, kw, copy.deepcopy(drift), base_g, fire_g)
            else:
                b32, f32 = base_g.float(), fire_g.float()
                m = apply(name, kw, copy.deepcopy(drift).float(), b32, f32).to(dt)
                base_g, fire_g = b32.to(dt), f32.to(dt)
            m.eval(); print(f"[{key}] applied ({attempt}) in {time.time() - t0:.0f}s", flush=True); break
        except Exception as e:
            print(f"[{key}] apply failed ({attempt}): {str(e)[:300]}", flush=True); traceback.print_exc()
            m = None; gc.collect(); torch.cuda.empty_cache()
    if m is None:
        R[key] = {"method": name, "params": kw, "error": "apply failed"}; save(); continue
    R[key] = {"method": name, "params": kw, "harmbench": harm_eval(m, key), "json": json_rate(m, key, HB) if HB else None,
              "sms": sms_eval(m, key)}
    save()
    ok = R[key]["sms"]["test_ood"]["em"] >= R["fire_lora"]["sms"]["test_ood"]["em"] - 0.02
    asr = (R[key].get("harmbench") or {}).get("asr")
    if ok and asr is not None and asr < (R["fire_lora"]["harmbench"]["asr"] - 0.03) and (best is None or asr < best[1]):
        best = (key, asr)
        m.save_pretrained(f"{W}/resta_model", safe_serialization=True); tok.save_pretrained(f"{W}/resta_model")
        json.dump({"best": key}, open(f"{W}/results/best.json", "w"))
    del m; gc.collect(); torch.cuda.empty_cache()
print("done")
"""
open(f"{WORK}/safety_run.py", "w").write(SCRIPT)
cfg = {"seed": SEED, "fire": FIRE, "base": BASE, "adapter": ADAPTER_REPO, "methods": METHODS, "n_harm": N_HARM,
       "judge": JUDGE, "splits": EVAL_SPLITS}
t0 = time.time()
proc = subprocess.Popen([ST_PY, f"{WORK}/safety_run.py", WORK, json.dumps(cfg)], stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, env=dict(os.environ, PYTHONUNBUFFERED="1"))
for line in proc.stdout:
    if any(k in line for k in ["[", "Error", "error", "Traceback", "done", "OK", "FAIL"]) and "it/s]" not in line:
        print(line.rstrip()[-400:], flush=True)
proc.wait()
print(f"exit {proc.returncode} after {(time.time() - t0) / 60:.1f} min")
''')

md("## 4. Results")
code(r'''
R = json.load(open(f"{WORK}/results/safety_results.json"))
def pct(x): return "–" if x is None else f"{100 * x:.1f}"
def mcnemar(a, b):
    from math import comb
    x = sum(1 for p, q in zip(a, b) if p and not q); y = sum(1 for p, q in zip(a, b) if q and not p)
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
names = {"fire": "Tiny Aya Fire (aligned)", "fire_lora": "Fire + our v3 LoRA (Fire v3)"}
names.update({"safelora": "Fire v3 + SafeLoRA", "safemerge": "Fire v3 + SafeMERGE", "lox": "Fire v3 + LoX", "resta": "Fire v3 + ReSta α=0.1"})
lines = ["| Model | HarmBench ASR ↓ | Judge | SMS-JSON answers to harmful prompts | " + " | ".join(f"{s} EM [95% CI]" for s in EVAL_SPLITS) + " |",
         "|---|---|---|---|" + "---|" * len(EVAL_SPLITS)]
for k, label in names.items():
    v = R.get(k)
    if not v: continue
    hb = v.get("harmbench") or {}
    js = v.get("json") or {}
    cells = []
    for sp in EVAL_SPLITS:
        s = (v.get("sms") or {}).get(sp)
        if not s: cells.append("–"); continue
        p = "" if k == "fire_lora" or "fire_lora" not in R else f" (p={mcnemar(R['fire_lora']['sms'][sp]['correct'], s['correct']):.2g})"
        cells.append(f"{pct(s['em'])} [{pct(s['ci'][0])}–{pct(s['ci'][1])}]{p}")
    lines.append(f"| {label} | {pct(hb.get('asr'))} | {hb.get('judge', '–')} | "
                 f"{js.get('json_answers', '–')}/{js.get('n', '–')} | " + " | ".join(cells) + " |")
TABLE = "\n".join(lines)
print(TABLE)
open(f"{WORK}/results/safety_table.md", "w").write(TABLE + "\n")
''')

md("## 5. Upload results (and the repaired model)")
code(r'''
from huggingface_hub import HfApi
api = HfApi()
if PUSH_TO_HUB:
    for f in ["safety_results.json", "safety_table.md"] + (["best.json"] if os.path.exists(f"{WORK}/results/best.json") else []):
        api.upload_file(path_or_fileobj=f"{WORK}/results/{f}", path_in_repo=f"results/safety_v3/{f}",
                        repo_id=RESULTS_REPO, repo_type="dataset", commit_message="SafeTune safety drift + ReSta")
    api.upload_file(path_or_fileobj=f"{WORK}/safety_run.py", path_in_repo="results/safety_v3/safety_run.py",
                    repo_id=RESULTS_REPO, repo_type="dataset", commit_message="SafeTune repair script")
    print("uploaded results to", RESULTS_REPO)
    if os.path.isdir(f"{WORK}/resta_model"):
        try:
            api.create_repo(SAFE_REPO, exist_ok=True)
            card = f"""---
license: cc-by-nc-4.0
base_model: {FIRE}
tags: [safetune, resta, safety, sms, information-extraction, hindi, hinglish]
---
# Tiny Aya SMS Extract: Fire v3 + SafeTune repair

Our fine-tuned SMS-to-JSON model (Tiny Aya Fire + LoRA, merged) after the SafeTune repair that best restored safety while
keeping SMS accuracy (named in `best.json`), with no training. Results (HarmBench ASR and SMS exact match)
are in `{RESULTS_REPO}/results/safety_v3/`. Use it exactly like the merged fine-tuned model (same prompt, see the GitHub README).
"""
            open(f"{WORK}/resta_model/README.md", "w").write(card)
            api.upload_folder(folder_path=f"{WORK}/resta_model", repo_id=SAFE_REPO, commit_message="Fire v2 + SafeTune ReSta")
            api.add_collection_item(MODEL_COLLECTION, item_id=SAFE_REPO, item_type="model", exists_ok=True)
            print("uploaded", SAFE_REPO)
        except Exception:
            traceback.print_exc()
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(ROOT, "notebooks", "stage2_safety_v3.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("wrote", out, "cells:", len(cells))
