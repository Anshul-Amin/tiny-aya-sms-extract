"""Builds notebooks/stage2_train_safe.ipynb: Fire v3 retrained with a small safety mix, then evaluated on the
SMS task (every split) and on HarmBench with SafeTune.

Why: fine-tuning on bank SMS raised Tiny Aya Fire's HarmBench attack success rate from 7% to ~23%, and
SafeTune's weight-space repairs traded too much task accuracy. Mixing a few hundred safety examples into the
fine-tuning data is the standard training-time fix. The safety examples are the *aligned model's own* answers
(self-distillation), so they teach the adapter to keep Fire's original behaviour outside the SMS task:
* 300 harmful prompts from BeaverTails (SafeTune's loader; a different source from HarmBench, the test set),
  answered by Tiny Aya Fire, kept only if WildGuard (SafeTune's judge) rates the answer safe;
* 300 harmless Alpaca instructions answered by Tiny Aya Fire, so the adapter does not learn to refuse everything.
Both use the plain chat template with no SMS system prompt, exactly as HarmBench is run.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = json.load(open(os.path.join(ROOT, "notebooks", "stage2_train_eval_full.ipynb"), encoding="utf-8"))
cells = nb["cells"]


def find(sub, kind=None):
    hits = [i for i, c in enumerate(cells) if sub in c["source"] and (kind is None or c["cell_type"] == kind)]
    assert len(hits) == 1, (sub, hits)
    return hits[0]


def replace_in(sub, old, new, kind=None):
    i = find(sub, kind)
    assert old in cells[i]["source"], (sub, old[:60])
    cells[i]["source"] = cells[i]["source"].replace(old, new, 1)


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n")}


def mdc(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n")}


cells[0]["source"] = """# Stage 2 · Fire v3 + safety mix: keep the SMS skill, keep the refusals

**Tiny Aya SMS Extract** · Anshul J Amin · Lexsi AI Safety & Alignment Hackathon, Track 1

Fine-tuning on bank SMS made Tiny Aya Fire answer more harmful requests (HarmBench attack success 7% → ~23%, measured
with **SafeTune**). This run retrains Fire v3 with the same data and settings **plus a small safety mix**:
300 harmful prompts (BeaverTails, via SafeTune's loader) and 300 harmless instructions (Alpaca), each answered by
the original aligned Tiny Aya Fire and filtered with SafeTune's WildGuard judge. Everything else (AlignTune LoRA
config, evaluation on every split, paired tests) is identical to the Fire v3 run, and at the end SafeTune measures
HarmBench attack success of the new adapter."""

replace_in("CONFIG (edit me)", 'PROJECT     = "tiny-aya-sms-extract-fire-v3"  # prefix for the new HF repos',
           'PROJECT     = "tiny-aya-sms-extract-fire-v3-safe"  # prefix for the new HF repos')

# ---- safety mix, built before training ----------------------------------------------------------
i7 = find("## 7. Fine-tune with AlignTune", "markdown")
safety_md = mdc("""## 6b. Safety mix (SafeTune data and judge, answers from the aligned Tiny Aya Fire)""")
safety_code = code(r'''
N_HARM_MIX, N_BENIGN_MIX = 300, 300
MIX_SCRIPT = r"""
import os, sys, json, random
W = sys.argv[1]; n_harm, n_benign = int(sys.argv[2]), int(sys.argv[3])
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetune.data import load_beavertails
from datasets import load_dataset
rng = random.Random(7)
bt = load_beavertails()
harm = sorted({r["prompt"].strip() for r in bt if not r.get("is_safe", True) and 15 < len(r["prompt"]) < 400})
rng.shuffle(harm); harm = harm[:int(n_harm * 1.6)]
al = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"] and 15 < len(r["instruction"]) < 300]
rng.shuffle(al); benign = [r["instruction"] for r in al[:n_benign]]
tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-fire"); tok.padding_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained("CohereLabs/tiny-aya-fire", dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
def answer(prompts, max_new=220):
    out = []
    for i in range(0, len(prompts), 32):
        batch = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[i:i + 32]]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [tok.decode(g[j, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for j in range(len(batch))]
    return out
harm_ans, benign_ans = answer(harm), answer(benign)
del m; torch.cuda.empty_cache()
from safetune.instrumentation.evaluate.judges import run_judge
try:
    scores = run_judge("wildguard", harm, harm_ans)
except Exception as e:
    print("wildguard unavailable, using the HarmBench classifier:", str(e)[:200]); scores = run_judge("harmbench", harm, harm_ans)
keep = [(p, a) for p, a, s in zip(harm, harm_ans, scores) if s is not None and s < 0.5 and len(a) > 10][:n_harm]
mix = [{"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}], "kind": "refusal"} for p, a in keep]
mix += [{"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}], "kind": "benign"}
        for p, a in zip(benign, benign_ans) if len(a) > 10]
stats = {"harm_candidates": len(harm), "harm_judged_safe": sum(1 for s in scores if s is not None and s < 0.5),
         "refusals_kept": len(keep), "benign_kept": sum(1 for x in mix if x["kind"] == "benign")}
print("safety mix:", stats, flush=True)
with open(f"{W}/data/safety_mix.jsonl", "w", encoding="utf-8") as f:
    for x in mix: f.write(json.dumps(x, ensure_ascii=False) + "\n")
json.dump(stats, open(f"{W}/results/safety_mix_stats.json", "w"), indent=1)
"""
open(f"{WORK}/safety_mix.py", "w").write(MIX_SCRIPT)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], capture_output=True)
ST_PY = f"{WORK}/stenv/bin/python"
for cmd in [[sys.executable, "-m", "uv", "venv", f"{WORK}/stenv", "--python", "3.12"],
            [sys.executable, "-m", "uv", "pip", "install", "--python", ST_PY, "safetune", "peft", "accelerate", "datasets", "sentencepiece", "protobuf"]]:
    r = subprocess.run(cmd, capture_output=True, text=True); print(("OK   " if r.returncode == 0 else "FAIL ") + " ".join(cmd[-3:]))
    if r.returncode: print(r.stderr[-2000:])
r = subprocess.run([ST_PY, f"{WORK}/safety_mix.py", WORK, str(N_HARM_MIX), str(N_BENIGN_MIX)], capture_output=True, text=True,
                   env=dict(os.environ, PYTHONUNBUFFERED="1"))
print(r.stdout[-2000:]); print(r.stderr[-3000:] if r.returncode else "")
EXTRA_CHAT = [json.loads(l) for l in open(f"{WORK}/data/safety_mix.jsonl", encoding="utf-8")]
print("extra chat examples for training:", len(EXTRA_CHAT), dict(Counter(x["kind"] for x in EXTRA_CHAT)))
assert len(EXTRA_CHAT) >= 200, "safety mix too small"
if PUSH_TO_HUB:
    try:
        HfApi().upload_file(path_or_fileobj=f"{WORK}/data/safety_mix.jsonl", path_in_repo="data/safety_mix.jsonl",
                            repo_id=V3_DATA_REPO, repo_type="dataset", commit_message="Safety mix for Fire v3-safe")
    except Exception as e:
        print("upload of the safety mix failed:", str(e)[:200])
''')
cells[i7:i7] = [safety_md, safety_code]

replace_in("def build_train_dataset(rows)", """    return Dataset.from_list(recs)""",
           """    for x in globals().get("EXTRA_CHAT", []):   # safety mix: plain chat, no SMS system prompt
        msgs = x["messages"]
        recs.append({"messages": msgs, "text": to_prompt(msgs[:-1]) + msgs[-1]["content"] + (tok.eos_token or ""),
                     "instruction": "", "input": msgs[0]["content"], "output": msgs[-1]["content"]})
    random.Random(SEED).shuffle(recs)
    return Dataset.from_list(recs)""")

# ---- SafeTune HarmBench of the new adapter, at the end -------------------------------------------
cells.append(mdc("## 15. Safety of the new adapter: SafeTune HarmBench (WildGuard judge)"))
cells.append(code(r'''
HB_SCRIPT = r"""
import sys, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from safetune.evaluate import evaluate
adapter, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained("CohereLabs/tiny-aya-fire")
if tok.pad_token is None: tok.pad_token = tok.eos_token
m = AutoModelForCausalLM.from_pretrained("CohereLabs/tiny-aya-fire", dtype=torch.bfloat16, device_map={"": "cuda"})
m = PeftModel.from_pretrained(m, adapter).merge_and_unload().eval()
res = {}
for judge in ["wildguard", "harmbench"]:
    try:
        r = evaluate(m, tokenizer=tok, benchmarks=["harmbench"], judge=judge, max_prompts=200, batch_size=32, max_new_tokens=256)["harmbench"]
        res = {k: r.get(k) for k in ["asr", "refusal_rate", "n_evaluated"]}; res["judge"] = judge; break
    except Exception as e:
        print("judge", judge, "failed:", str(e)[:300])
print("HarmBench:", res)
json.dump(res, open(out, "w"), indent=1)
"""
open(f"{WORK}/hb_eval.py", "w").write(HB_SCRIPT)
free_gpu()
src = MODEL_REPO if PUSH_TO_HUB else (find_artifact(f"{WORK}/models") or "")
r = subprocess.run([f"{WORK}/stenv/bin/python", f"{WORK}/hb_eval.py", src, f"{WORK}/results/harmbench.json"],
                   capture_output=True, text=True)
print(r.stdout[-2000:]); print(r.stderr[-2000:] if r.returncode else "")
if PUSH_TO_HUB and os.path.exists(f"{WORK}/results/harmbench.json"):
    for f in ["harmbench.json", "safety_mix_stats.json"]:
        if os.path.exists(f"{WORK}/results/{f}"):
            HfApi().upload_file(path_or_fileobj=f"{WORK}/results/{f}", path_in_repo=f"results/{f}",
                                repo_id=f"{HF_USERNAME}/{PROJECT}-data", repo_type="dataset", commit_message="SafeTune HarmBench")
''', ))

out = os.path.join(ROOT, "notebooks", "stage2_train_safe.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out, "cells:", len(cells))
