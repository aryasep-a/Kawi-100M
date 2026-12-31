# Kawi

Built by Arya Septian Anggara — AI/ML engineer, Indonesia. Portfolio: https://aryaseptian.my.id · GitHub: https://github.com/aryasep-a · HF: https://huggingface.co/aryasptn-a

[![CI](https://github.com/aryasep-a/Kawi-100M/actions/workflows/ci.yml/badge.svg)](https://github.com/aryasep-a/Kawi-100M/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![Model weights: Apache-2.0](https://img.shields.io/badge/weights-Apache--2.0-informational.svg)](https://huggingface.co/KawiLM/kawi-100m)
[![HF: Base v0.5.0](https://img.shields.io/badge/%F0%9F%A4%97-Base%20v0.5.0-yellow)](https://huggingface.co/KawiLM/kawi-100m)
[![HF: Instruct v1.0.0 (experimental)](https://img.shields.io/badge/%F0%9F%A4%97-Instruct%20v1.0.0%20%28experimental%29-orange)](https://huggingface.co/KawiLM/kawi-100m-instruct)
[![Dataset: kawi-corpus](https://img.shields.io/badge/%F0%9F%A4%97-corpus%2011.73B%20tokens-8A2BE2)](https://huggingface.co/datasets/KawiLM/kawi-corpus)

A from-scratch, bilingual (Indonesian–English) language model — Kawi-100M **Base v0.5.0** and
**Instruct v1.0.0 (experimental)** are released.

> **Status: this project is complete and frozen at v1.0.0 (Kawi-100M).**
>
> Kawi-100M was an experiment: build a bilingual (Indonesian–English) language model from
> scratch, at 0 budget. It shipped honestly — Base v0.5.0 and Instruct v1.0.0, with every
> number and failure documented — and it also taught its main lesson the hard way: forcing a
> 100M-parameter model to cover *multilingual + code* was too ambitious, and the result was
> not satisfying.
>
> **The successor is a separate project: [Kawi-200M](https://github.com/aryasep-a/Kawi-200M).**
> Different direction (Indonesian-only chat model), fresh corpus, fresh tokenizer, fresh
> training code — rebuilt from scratch with a new, cleaner workflow. Kawi-100M stays online
> as a finished experiment (artifacts, weights, demo, docs); no further 100M releases are
> planned.

Status snapshot (2026-12-20): **pretraining complete** — 10,000 / 10,000 steps, 5.24B training tokens,
final validation loss **2.3052** and held-out eval loss **2.3367** (separate measurements). The base
model is public on Hugging Face ([KawiLM/kawi-100m](https://huggingface.co/KawiLM/kawi-100m), Apache-2.0):
HumanEval pass@1 0.0, MBPP 0.39%, MMLU-eng 26.2% — honest base-model numbers. The SFT follow-up
([KawiLM/kawi-100m-instruct](https://huggingface.co/KawiLM/kawi-100m-instruct), v1.0.0) is released
**as an honest experimental model**: language quality improved (bpb 0.8909 → 0.8564 on 2M held-out
tokens, 28.6K SFT pairs) but instruction-following remains weak (indonesian_rate 0.3333, format_rate 0.1, on the 48-prompt
golden set, with repetitive degeneration on hard prompts) — four SFT iterations (10K → 28.6K pairs,
178 → 599 steps) did not break that plateau, which is a 100M-parameter capacity limit, documented
openly in the model card and [docs/runbook-sft.md](docs/runbook-sft.md). Corpus F1 is released on
Hugging Face ([KawiLM/kawi-corpus](https://huggingface.co/datasets/KawiLM/kawi-corpus),
11,729,405,914 train tokens across 12 parts). The 20M recipe ablations and F3 recipe gates are
complete: tech 25%, FIM 0.5, sequence length 1024, no data annealing. See
[docs/experiments/f2-ablation.md](docs/experiments/f2-ablation.md) and
[docs/release-runbook.md](docs/release-runbook.md). The SFT execution path — dispatch,
monitoring, eval gate, Instruct release, failure playbook — is documented step by step in
[docs/runbook-sft.md](docs/runbook-sft.md).

Want to try it quickly? You need Python 3.10+ and torch (see Usage):

```bash
pip install -e '.[dev,hub]'
python -m pytest -q
```

## What is this

Kawi is a pipeline for training a Llama-style language model (decoder-only with
RMSNorm, RoPE, SwiGLU, GQA) entirely from scratch. Autograd, the architecture, the
BPE tokenizer, the data pipeline, pretraining, SFT, evaluation, and export — I wrote
all of it in this repo. The model is bilingual Indonesian-English. I use no pretrained
weights, no third-party model APIs, and no distillation from other models.

## Status

A quick list of what exists and what doesn't yet.

Working:

- BPE tokenizer, released 11.73B-token corpus, and data pipeline (cleaning, FIM, decontamination, sharding).
- Llama-style 100M architecture and locked pretraining recipe.
- 100M pretraining complete (10,000 steps, 5.24B tokens); **v0.5.0 Base released on HF**.
- Evaluation tooling: bits-per-byte, execution-based code evaluation, multiple choice, golden set, and release gate.
- SFT v1.0 done: dataset v2 (28,598 pairs — dolly, oasst1, StackExchange, SQuAD, TyDiQA-ID, IDK-MRC, AC-IQuAD, Aya), Kaggle GPU kernel + dispatch workflow; **v1.0.0 Instruct released (experimental, honest limitations)**.

Not yet:

- Instruction-following quality that passes a strict gate (100M capacity limit — see model card).

## Released artifacts

| Artifact | Where | Format |
|---|---|---|
| Base v0.5.0 | [KawiLM/kawi-100m](https://huggingface.co/KawiLM/kawi-100m) | safetensors, best.pt, ONNX fp32 + int8 |
| Instruct v1.0.0 (experimental) | [KawiLM/kawi-100m-instruct](https://huggingface.co/KawiLM/kawi-100m-instruct) | safetensors, GGUF f16 + q8_0, ONNX fp32 + int8 |
| Pipeline validation ckpt | [KawiLM/kawi-tiny](https://huggingface.co/KawiLM/kawi-tiny) | best.pt, ONNX int8 |
| Pretraining corpus | [KawiLM/kawi-corpus](https://huggingface.co/datasets/KawiLM/kawi-corpus) | uint16 shards + per-part meta |
| Tokenizer (32k BPE) | [KawiLM/kawi-tokenizer](https://huggingface.co/KawiLM/kawi-tokenizer) | tokenizer.json |
| Web demo | [aryaseptian.my.id](https://aryaseptian.my.id) | kawi-20m-ckpt-a0 weights, numpy inference |

## Release plan

The story of this repo ends at **v1.5**; the next era (300/500M, new corpus, new recipe)
moves to a separate repository (`Kawi2`).

- **v0.5.0** — Kawi-100M **Base** (released 2026-12-19)
- **v1.0.0** — 100M **Base + Instruct (SFT)** with the current eval gates, as measured
- **v1.5.0** — a second recipe that attempts a satisfying pass (with measured seed
  noise as the significance bar; if it does not pass, v1.0 stays the honest final of
  the 100M era)
- After that: new era in `Kawi2`.

## Usage

Start with installation, then try the main CLI commands:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev,hub]'
```

Once installed, these CLI commands are ready to use:

```bash
kawi tokenizer  # train the BPE tokenizer from the corpus
kawi prepare    # clean + tokenize the corpus into binary shards
kawi prep-sft   # clean instruction data (dedup + golden-set contamination check)
kawi train      # pretraining / SFT from a YAML config
kawi eval       # bits-per-byte (total & per data source) + golden set
kawi eval-mc    # multiple choice (MMLU English CS/ML subjects & local tasks): acc & acc_norm
kawi eval-code  # HumanEval / MBPP / local tasks: run unit tests, pass@k
kawi gate       # compare candidate eval results against the previous release
kawi export     # export a checkpoint to Hugging Face (Llama) format
kawi generate   # try the model from the terminal
```

Example of generating text from a checkpoint:

```bash
kawi generate --ckpt artifacts/run/best.pt --tokenizer artifacts/tokenizer \
              --prompt "def add(a, b):" --suffix "    return c"
```

To run the tests:

```bash
python -m pytest -q
```

## ONNX export (Kawi Live pipeline)

`scripts/export_onnx.py` converts any Kawi checkpoint into a browser-ready ONNX bundle:

```
pip install -e ".[dev]"   # pulls onnx + onnxruntime
python scripts/export_onnx.py --ckpt artifacts/tiny/run/best.pt --out artifacts/tiny/onnx
```

Pipeline: `ckpt.pt` → `model.safetensors` (HF layout) → `model.onnx` (opset 17,
dynamic batch/seq, KV-cache `past_key_values`/`present` I/O following the HF ONNX
naming convention) → `model_int8.onnx` (dynamic int8 weight quantization).
The CLI prints a JSON manifest with all artifact paths and the checkpoint step.

Status: the **export pipeline is complete and CI-tested**. Tests
(`tests/test_export_onnx.py`) export a randomly-initialized 2-layer/dim-64 model and
assert torch vs onnxruntime logits match (atol 1e-3) for prefill and multi-step
KV-cache decoding, plus an int8-quantized end-to-end run — no real checkpoint needed.

**The Kawi Live web demo is already live** at https://aryaseptian.my.id — it runs the
public kawi-20m-ckpt-a0 weights (fp16 npz) as numpy inference on the server, no AI API
involved; user corrections are stored for future SFT via the site's learn endpoint.
Note for the browser (onnxruntime-web WASM) path: dynamic int8 emits
`MatMulInteger`, which some WASM builds cannot load — if that happens, re-quantize as
static QDQ int8 with a calibration set (the approach used in aksara-vision).

## Structure

The main directory tree of the repo, so you know where to start reading:

```
src/kawi/         main library: model, tokenizer, data, train, eval, export
configs/          YAML configs for pretraining and SFT
data/             data artifacts (raw, processed, eval results)
eval/             evaluation results; eval tasks live in src/kawi/eval/
kaggle/           kernels for prepare and pretraining on Kaggle
scripts/          helper scripts
docs/             documentation for architecture, evaluation, roadmap, and brand
tests/            pytest tests
```

## License

Code: MIT. Model weights: Apache-2.0 (released on Hugging Face under [KawiLM](https://huggingface.co/KawiLM)).
