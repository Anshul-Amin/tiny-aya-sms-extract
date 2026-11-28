# Tiny Aya · Indian bank & UPI SMS → JSON (English · Hindi · Hinglish)

**Lexsi AI Safety & Alignment Hackathon 2026 · Track 1 (Fine-tuning & Data Curation)**
**Problem statements:** #5 Structured output & extraction (primary), #2 Replacing a closed-model API, #4 Low-resource & multilingual / code-mixed
**Author:** Anshul J Amin
**Model:** `CohereLabs/tiny-aya-fire` and `tiny-aya-global` (3.35B) + LoRA · **Lexsi repos used:** CuratorKIT → AlignTune → AuditKIT, plus CircuitKIT and SafeTune in Stage 2

Fine-tuning a small open model to read one transaction SMS and return one schema-valid JSON object, without inventing fields, and to recognise messages that mention money but are **not** transactions (OTPs, offers, reminders, future debits, money requests).

```
smsgen ──► CuratorKIT ──► AuditKIT (regex · zero-shot · few-shot) ──► AlignTune (LoRA SFT) ──► AuditKIT (after)
 exact      clean · dedup ·        same harness, same splits             TRL backend,           + ablation, stats,
 labels     provenance · gate                                            1× free T4             error analysis, ROI
```

## Results (final run: 3 epochs, Kaggle T4)

Exact match = all 11 fields correct. Hallucination = a field filled when the SMS doesn't contain it.

| System | Seen formats (300) | **Unseen formats (300)** | **Hand-written (44)** | Hallucination, unseen ↓ |
|---|---|---|---|---|
| Regex parser | 31.0 | 46.7 | 25.0 | 4.2 |
| Zero-shot (same model) | 5.7 | 10.0 | 9.1 | 51.7 |
| Few-shot (same model) | 26.0 | 21.0 | 25.0 | 21.3 |
| Fine-tuned without robustness data (ablation) | 59.7 | 50.7 | 47.7 | 42.9 |
| **Fine-tuned (ours)** | **92.0** | **85.0** | **70.5** | **2.0** |
| Fine-tuned on Tiny Aya Fire (comparison run) | 92.7 | 88.7 | 79.5 | 3.1 |

Valid JSON 99.7–100%; non-transaction F1 98.2% on unseen formats; every improvement is significant (paired McNemar). Full write-up: [`docs/ARTICLE.md`](docs/ARTICLE.md) · abstract: [`docs/ABSTRACT.md`](docs/ABSTRACT.md).

**Hugging Face:** [LoRA adapter](https://huggingface.co/Meowniece/tiny-aya-sms-extract-v2-lora) · [GGUF](https://huggingface.co/Meowniece/tiny-aya-sms-extract-v2-gguf) · [Ablation adapter](https://huggingface.co/Meowniece/tiny-aya-sms-extract-v2-lora-ablation-clean) · [Dataset, predictions & logs](https://huggingface.co/datasets/Meowniece/tiny-aya-sms-extract-v2-data) · [Results explorer](https://huggingface.co/spaces/Meowniece/tiny-aya-sms-extract-v2-demo) · [Models collection](https://huggingface.co/collections/Meowniece/tiny-aya-sms-extraction-models-6af9a1a0ced10d8fb22b4ed6) · [Datasets collection](https://huggingface.co/collections/Meowniece/tiny-aya-sms-extraction-datasets-6afa2f2876dd2d18a69a3e77)

The `-v2` repos are the submission (3 epochs). The repos without `-v2` hold the earlier 1-epoch run, kept for transparency (exact match 68.7 / 76.7 / 59.1).

## Stage 2 (Global Top 20): robustness, large models, compression, safety

Paper (EMNLP format): [`paper/main.pdf`](paper/main.pdf). All Stage 2 numbers below come from one evaluation run per experiment; predictions and logs are in [`tiny-aya-sms-extract-fire-v3-data`](https://huggingface.co/datasets/Meowniece/tiny-aya-sms-extract-fire-v3-data) and [`tiny-aya-sms-extract-v3-data`](https://huggingface.co/datasets/Meowniece/tiny-aya-sms-extract-v3-data).

**Data v3.** Every training SMS was rewritten once by Aya Expanse 32B (through CuratorKIT's LLM backend). A rewrite keeps the original label only if it passes hygiene, language, fact (every labelled value still present, no new numbers) and meaning checks: 819 of 1,600 passed; after CuratorKIT de-duplication and its diversity gate the training set has **2,350** rows.

**Fire v3 vs Fire v2** (exact match %, same L4 run, * = McNemar p < 0.05):

| Test set | Fire v2 | Fire v3 |
|---|---|---|
| Seen formats | 93.0 | **95.7*** |
| Unseen formats | **88.3** | 85.0 |
| Hand-written | 79.5 | 79.5 |
| Seen, rephrased by Qwen2.5-72B | 89.5 | **93.4*** |
| Unseen, rephrased | 86.5 | 86.9 |
| Hand-written, rephrased | 74.4 | 82.1 |
| 500 unrelated texts (correctly "not a transaction") | 84.2 | **90.2*** |

v3 is more robust and hallucinates less (0.3% vs 3.1% on unseen formats) but is 3 points lower on unseen formats, so by our pre-set rule **Fire v2 stays the main model**; v3 is released as [`tiny-aya-sms-extract-fire-v3-lora`](https://huggingface.co/Meowniece/tiny-aya-sms-extract-fire-v3-lora).

**Large models, same prompt and three examples** (exact match %): Llama-3.3-70B 92.0 / 97.7 / 88.6 and Command A (111B) 76.0 / 80.0 / 70.5 on seen / unseen / hand-written. Fire v2 beats Command A (p < 10⁻⁷ seen, p = 0.01 unseen), ties Llama on seen formats (p = 0.74) and costs about 1/8th as much per SMS self-hosted.

**Compression with CircuitKIT** (Fire v2): EAP-IG on debit↔credit pairs points to layers 0 and 22–24. Exact match on unseen formats: fp16 6.7 GB 88.7 · int8 3.9 GB 86.7 · nf4 2.5 GB 73.7 · nf4 with the circuit layers kept in fp16 (3.0 GB) 75.3 vs random layers kept 68.7. GGUF for CPU (hand-written set): Q8_0 3.6 GB 79.5 · Q4_K_M 2.1 GB 70.5 · Q3_K_M 1.8 GB 63.6. Files: [`tiny-aya-sms-extract-quantized`](https://huggingface.co/Meowniece/tiny-aya-sms-extract-quantized).

**Safety with SafeTune:** HarmBench attack success rate of Tiny Aya Fire vs our fine-tuned model, and repair with SafeTune ReSta (no training) while re-checking SMS accuracy: [`notebooks/stage2_safety.ipynb`](notebooks/stage2_safety.ipynb). Fine-tuning raised the attack success rate from 7.0% (Tiny Aya Fire) to 37.5% (Fire v3); SafeTune's training-free repairs reach 21.0% at best (SafeLoRA, [`fire-v3-safe`](https://huggingface.co/Meowniece/tiny-aya-sms-extract-fire-v3-safe)). Retraining with 600 self-generated safety examples ([`notebooks/stage2_train_safe.ipynb`](notebooks/stage2_train_safe.ipynb)) brings it to **4.5%** with SMS accuracy unchanged (seen 96.0, hand-written 79.5; unseen 82.0 vs 85.0, n.s.): [`fire-v3-safe-lora`](https://huggingface.co/Meowniece/tiny-aya-sms-extract-fire-v3-safe-lora).

**Hybrid routing:** Fire answers on-device and forwards the 12–23% of messages it is least confident about to Llama-3.3-70B: 98.0 seen / 95.3 unseen / 93.2 hand-written exact match ([`notebooks/stage2_router.ipynb`](notebooks/stage2_router.ipynb)).

Stage 2 notebooks: `stage2_data` (data v3, rephrased and unrelated sets), `stage2_train_eval_full` (Fire v3 + every evaluation), `stage2_frontier_full` (large models), `stage2_quant_full` (CircuitKIT + quantization), `stage2_safety` (SafeTune). GPU runs used Hugging Face Jobs through `hf_jobs_launcher*.ipynb`.

## Try it yourself
Needs a GPU with about 8 GB (free Colab/Kaggle T4 works) and access to the gated Tiny Aya model (accept the licence on its Hugging Face page, then `huggingface-cli login`).

```bash
git clone https://github.com/Anshul-Amin/tiny-aya-sms-extract && cd tiny-aya-sms-extract
pip install transformers peft accelerate
```

```python
import sys, torch
sys.path.insert(0, "src")
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from smsgen import build_messages        # the exact prompt the model was trained with
from scoring import extract_json

BASE, ADAPTER = "CohereLabs/tiny-aya-fire", "Meowniece/tiny-aya-sms-extract-fire-lora"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).eval()

def extract(sms):
    prompt = tok.apply_chat_template(build_messages(sms), tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**ids, max_new_tokens=200, do_sample=False)
    return extract_json(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))

print(extract("Rs.450.00 debited from A/c XX1234 on 14-11-26 to SWIGGY via UPI. Ref 412398765432. Avl bal Rs.12,340.50"))
# expected: {'is_transaction': True, 'type': 'debit', 'amount': 450.0, 'currency': 'INR', 'account_last4': '1234', 'instrument': 'UPI',
#            'counterparty': 'SWIGGY', 'date': '2026-11-14', 'reference': '412398765432', 'balance': 12340.5, 'status': 'success'}
```

For the Global model use `BASE = "CohereLabs/tiny-aya-global"` and `ADAPTER = "Meowniece/tiny-aya-sms-extract-v2-lora"`. For CPU, use the [GGUF export](https://huggingface.co/Meowniece/tiny-aya-sms-extract-v2-gguf) with llama.cpp.

## What's different here
1. **Unseen-format test split:** one template per (family, language) never appears in training.
2. **Hand-written challenge set:** 44 human-labelled, messy messages in all three languages.
3. **Hallucination is measured:** gold labels are grounded by construction (a field is labelled only if its text survived generation).
4. **Hard negatives + edge cases:** OTPs with amounts, credit-limit distractors, foreign currency, truncation, Devanagari digits, `Rs.450debited`, ALL CAPS.
5. **Ablation:** the same fine-tune without the robustness data.
6. **Fair baselines:** a careful regex parser, zero-shot and few-shot prompting of the same model.
7. **CPU deployment:** an 8-bit GGUF runs on CPU with llama.cpp; a free static Space lets anyone browse every test prediction against gold and the baselines.
8. **ROI the way the rules ask:** 10M SMS/month, measured SMS/s and tokens/s, GPU hours × $/hour, vs per-token API billing.
9. **Responsible data:** fully synthetic; bank names are fictional; no links or phone numbers.

## Repository layout
| Path | What |
|---|---|
| `notebooks/sms_extraction_pipeline.ipynb` | **The whole pipeline** (self-contained; run on Kaggle/Colab T4) |
| `notebooks/stage2_data.ipynb` | Stage 2 data: fact-checked LLM rewrites (data v3), rephrased test sets, unrelated texts |
| `src/smsgen.py` | Generator: 111 templates, 14 families × 3 languages, edge-case perturbations, held-out split |
| `src/scoring.py` | JSON extraction, schema validation, field metrics, hallucination/omission, McNemar, bootstrap |
| `src/regex_baseline.py` | Rule-based baseline |
| `src/stage2_data.py` | Stage 2: checks for LLM rewrites (facts, meaning, language), prompts, unrelated-text helpers |
| `data/challenge_set.py` → `.jsonl` | Hand-written challenge set |
| `space/` | Gradio live demo (GGUF on CPU, transformers fallback); run locally, or on a Space with HF PRO |
| `space_static/` | Static results explorer published as the free HF Space |
| `docs/ARTICLE.md`, `docs/ABSTRACT.md` | Final write-up (same as the [Hugging Face write-up](https://huggingface.co/Meowniece/tiny-aya-sms-extract-writeup)) and abstract |
| `docs/ARTICLE_TEMPLATE.md`, `docs/ABSTRACT_TEMPLATE.md` | Templates the notebook fills with real numbers |
| `tests/test_core.py` | Model-free tests (labels grounded in text, no leakage, scoring) |
| `tests/dry_run.py` | Runs the entire notebook on CPU with a fake model (plumbing test) |
| `notebooks/build_notebook.py` | Rebuilds the notebook from the source files |

## Reproduce
1. Hugging Face: accept the licence on the `CohereLabs/tiny-aya-global` model page; create a **write** token.
2. Kaggle → New Notebook → *File → Import Notebook* → `notebooks/sms_extraction_pipeline.ipynb`.
   Settings: **Accelerator GPU T4 x1**, **Internet on**. Add-ons → Secrets → `HF_TOKEN`.
3. Set `QUICK_MODE = True`, *Run all* (≈10 min smoke test). Then `QUICK_MODE = False`, *Run all* (≈4.5 h on a T4).
4. Outputs: `/kaggle/working/` → `results/` (metrics, predictions, AuditKIT records, training logs, ROI), `figures/`, `ARTICLE.md`, `ABSTRACT.md`, plus HF repos (adapter + `logs/`, GGUF, dataset), two collections and the results-explorer Space.

Local checks (no GPU): `python tests/test_core.py` and `python tests/dry_run.py`.

## Licences
Code: MIT. Data: CC-BY-4.0. The model adapter inherits Tiny Aya's **CC-BY-NC** licence (non-commercial). Lexsi toolkits are under their own source-available licences.

## Citation
If you use this model, data or code, please cite:

```bibtex
@misc{amin2026tinyayasms,
  title        = {Turning Indian Bank and UPI SMS into Reliable JSON with a Fine-Tuned Small Open Model},
  author       = {Amin, Anshul J},
  year         = {2026},
  howpublished = {\url{https://github.com/Anshul-Amin/tiny-aya-sms-extract}},
  note         = {Lexsi AI Safety \& Alignment Hackathon 2026, Track 1}
}
```
