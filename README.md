# streamdense

Rust + Metal + Swift inference engine for dense models on Apple Silicon. It runs Qwen3.8-27B (MLX 4-bit weights)
under a hard RAM cap, with MTP speculative decoding whose output is identical to plain greedy decoding, and serves it
over the Anthropic Messages API so coding agents (for example Claude Code) and the bundled SwiftUI app can use it locally.

In short (Mac mini M4 Pro 48 GB, the only Mac it has been measured on):
- Peak RAM 15.4 GB at short context, 16.6 GB at 32K (8-bit KV).
- Against mlx-lm on the same weights: plain decode about 2% behind on short prompts and level at 8K; with MTP (output
  identical to plain) 1.25x faster on prose and 2.5x on code, using less RAM.
- Prompt reading is the weak spot: about 82–92 tok/s cold (slower as the prompt grows), so a cold 32K prompt takes
  about 6.6 minutes.
- A 24 GB Mac should fit but is untested; a 16 GB Mac does not fit.

## Compared with mlx-lm

mlx-lm (0.32.2, mlx 0.32.4) runs the exact same MLX 4-bit weights, so it is the fairest baseline. Same session
(2026-11-29), same machine, greedy, 128 tokens unless noted, mean of 3 rounds alternating which engine ran first;
streamdense with its defaults (8-bit KV, fused decode, fused verify, MTP auto); peak RAM is the process footprint
measured by `sd-watchdog` for both. mlx-lm has no MTP for this model. MTP output was identical to plain in every run.

| Prompt | mlx-lm plain | streamdense plain | streamdense MTP auto | Prompt read (mlx-lm / ours) | Peak RAM (mlx-lm / ours) |
|---|---|---|---|---|---|
| Short, prose | 14.97 tok/s | 14.80 tok/s | 18.69 tok/s | – | 15.93 / 15.33 GB |
| Short, code | 15.02 tok/s | 14.32 tok/s | 37.89 tok/s | – | 15.93 / 15.33 GB |
| Short, arithmetic | 14.86 tok/s | 14.70 tok/s | 33.72 tok/s | – | – |
| Short, repetitive | 15.14 tok/s | 14.90 tok/s | 45.72 tok/s | – | – |
| ~8,160 summarize (64 tokens) | 14.68 tok/s | 14.83 tok/s | 23.62 tok/s* | 96.2 / 91.8 tok/s | 17.81 / 15.66 GB |

\* Measured before fused verify became the default.

- Plain decode, streamdense vs mlx-lm: 1–5% behind per short prompt (mean of the four: 14.68 vs 15.00 tok/s, about 2%
  behind) and level at 8K (14.83 vs 14.68). It was about 10% behind earlier the same day, before two bit-identical
  changes (fused decode on by default; a faster FFN down-projection kernel).
- MTP auto vs mlx-lm plain: 1.25x on prose (18.69 / 14.97), 2.5x on code (37.89 / 15.02), 2.3x on arithmetic (33.72 /
  14.86), 3.0x on the repetitive prompt (45.72 / 15.14) and 1.6x on the 8K summary (23.62 / 14.68).
- Prompt read: mlx-lm is about 5% faster (96.2 vs 91.8 tok/s at 8K).
- RAM: mlx-lm at its default settings did not fit the 8K prompt under an 18 GB cap (stopped at 18.03 GB); it fit only
  with `prefill_step_size=512` and a 512 MB buffer cache limit, and still used 2.2 GB more than streamdense (17.81 vs
  15.66 GB); 0.6 GB more at short context.
- The machine was noisy in this session (per-round means: mlx-lm 14.6–15.7, ours 14.1–15.5 tok/s).

## Headline numbers

Qwen3.8-27B, MLX 4-bit, greedy decode on a Mac mini M4 Pro (48 GB), one model process, under `sd-watchdog` (hard RAM
cap 16 GB at the default 8K context, 18 GB for the 32K rows below).

| Peak RAM | Decode (short prompts, 128 tokens, 8-bit KV) |
|---|---|
| 15.4 GB (hard cap 16 GB) | 14.7 tok/s plain · 18.7 (prose) to 37.9 (code) tok/s with MTP auto |

Measured 2026-11-29 with step 3 of [Check the numbers yourself](#check-the-numbers-yourself) on a fresh download of the
model, mean of 3 rounds (the same session as the mlx-lm table above; plain = mean of the four short prompts). MTP
output was identical to plain in every run. Peak RAM is the highest seen at short context (15.38 GB, in the exactness
run; 15.33 GB in the speed runs); 15.7 GB at 8K and 16.6 GB at 32K with 8-bit KV.

- MTP is lossless: every policy produces the same tokens as plain greedy decoding. On the 27B, the f32 logits of every
  MTP-verified position were compared bit for bit with plain one-token decode, on short prompts and on prompts up to
  32,537 tokens, in several engine setups: 4,888 positions, zero mismatches (plus repeated short-prompt runs). Tables,
  setups and the kernel-level checks: [docs/EXACTNESS.md](docs/EXACTNESS.md).
- Prompt reading (prefill) is the weak spot: about 82–92 tok/s cold with the default 8-bit KV (92 at 8K, 86 at 12K, 82 at 32K),
  so the first read of a 32K prompt takes about 6.6 minutes. With KV prefix reuse, follow-up turns of a Claude Code
  session start in 0.4–1.5 s, and a new session that restores a snapshot of the shared system prompt starts in 0.66 s.
- Decode is memory-bandwidth bound: a full-model pass reads about 15 GB of weights, two thirds of it FFN.

<p align="center"><img src="docs/dataflow.svg" alt="System overview (animated): coding agents such as Claude Code, or the SwiftUI app, send requests to streamdense gateway (Anthropic Messages API on 127.0.0.1:8898, KV prefix reuse and snapshots); the engine runs Qwen3.8-27B 4-bit on the Metal GPU with MTP speculative decoding; weights come from the SSD into RAM under the sd-watchdog hard cap of 16 GB, either the full model or the experimental 12 GB mode (compact FFN chosen per prompt; not lossless, not measured here); tokens stream back to the client" width="100%"></p>

<p align="center"><img src="docs/assets/demo.gif" alt="Terminal-style recording of Qwen3.8-27B (MLX 4-bit + MTP) on a Mac mini M4 Pro 48 GB streaming a Rust palindrome function through the streamdense gateway, with a live tokens-per-second counter; final stats 23.7 tok/s decode, 164 tokens, first token 0.66 s (recorded on an earlier build)" width="100%"></p>
<p align="center"><sub>Demo recorded through the gateway on an earlier build; current numbers are above.</sub></p>

## Long context

Current build, 2026-11-29, 128 greedy tokens, one run per row, prompts from
[`engine/testdata/prompts/`](engine/testdata/prompts) (chat-templated token ids built from this repo's source; see
step 3 of [Check the numbers yourself](#check-the-numbers-yourself)). MTP output was identical to plain in every run.
Plain decode varies by about ±7% from run to run.

Decode by context (summarize prompt: "Summarize what this Rust code does, file by file." + code):

| Prompt tokens | KV | Plain | MTP auto | Peak RAM | Prompt read (cold) |
|---|---|---|---|---|---|
| 12,195 | bf16 | 13.47 tok/s | 16.25 tok/s | 16.15 GB | 148 s |
| 12,195 | 8-bit (default) | 13.64 tok/s | 16.79 tok/s | 15.76 GB | 142 s |
| 32,537 | bf16 | 13.02 tok/s | 15.10 tok/s | 17.56 GB | 425 s |
| 32,537 | 8-bit (default) | 13.28 tok/s | **13.68 tok/s** | **16.56 GB** | 395 s |
| Before the long-context work: ~12,200 / ~32,560 | bf16 | 11.97 / 10.33 tok/s | 13.13 / 9.94 tok/s | 16.14 / 17.55 GB | – |

Prompt read in tok/s: 12K 86 (8-bit) / 82 (bf16), 32K 82 (8-bit) / 77 (bf16). 32K with bf16 KV needs a RAM cap of
about 18 GB.

Copy-heavy output (edit prompt, 8-bit KV): the instruction names the last file of the code in the prompt and says it
has two `eprintln!` calls to replace with `log::info!`, keeping the code otherwise identical (with a plainer wording,
"the last 80 lines", the 27B answered in prose at 32K instead of copying the code):

| Prompt tokens | Plain | MTP auto | Context drafts | MTP + context drafts | Peak RAM |
|---|---|---|---|---|---|
| 12,193 | 12.93 tok/s | 33.45 tok/s | **47.37 tok/s** | 44.45 tok/s | 15.78 GB |
| 32,526 | 13.25 tok/s | 29.16 tok/s | 27.04 tok/s | **30.39 tok/s** | 16.58 GB |

MTP auto depth uses re-measured attention costs per key (the 8-bit table was 2.4–3x too steep) and weighs each
acceptance estimate by how much evidence it has, so copy output keeps deep passes and prose gets shallower ones.
MTP + context drafts (`[gateway] mtp_ctx_draft = 7`, default 0 = off) fills each pass from a suffix match in the
context first, then MTP; on prose at 32K it was 8% slower than MTP alone on an earlier build (13.18 vs 14.34 tok/s,
bf16 KV, one run), so it is off by default (the `coding` profile turns it on, since coding output copies a lot).

What changed in the long-context work: MTP auto depth now counts the attention cost of each verify row at long
context, so MTP is faster than plain at 32K too (it was slower before); verify attention above 8,192 keys uses a
faster split-K kernel (bf16 and 8-bit KV); one-row decode attention shares key reads across the query heads of a KV
head (21–31% faster from 4K to 32K keys, bit-identical); and 8-bit KV is the default (bf16 in the 12 GB mode;
`[gateway] kv = "bf16"` to force bf16), saving about 1 GB at 32K. The fast prompt read writes and reads 8-bit KV
directly; on an earlier build that cut the cold 32K read with 8-bit KV from 950 s to 453 s (395 s on the current build,
table above).

DFlash2 (optional drafter, off by default) at long context on an earlier build, output identical to plain: 15.17 tok/s
at ~12,200 (bf16 KV, plain 12.65, peak 16.66 GB) and 11.09 tok/s at ~32,560 (8-bit KV, plain 11.81, peak 17.06 GB).
Its drafter sees only the last 2,048 positions, so acceptance drops to 0.24–0.29; MTP stays the default.

### Compared with llama.cpp

The Unsloth GGUF of the same model at the same size (`unsloth/Qwen3.8-27B-GGUF`, UD-IQ4_XS, 14.35 GB) in llama.cpp
(build 12110, Metal, flash attention, weights loaded into RAM, greedy; MTP = its own `--spec-type draft-mtp` with the
MTP head in the GGUF), same prompts, machine and 18 GB RAM cap. The streamdense columns are the streamdense build of
2026-11-16/17 (same days as llama.cpp) and the original prompt files:

| Prompt | KV | llama.cpp plain | llama.cpp MTP | streamdense plain (2026-11-16/17) | streamdense best (2026-11-16/17) | Peak RAM, MTP (llama.cpp / ours) |
|---|---|---|---|---|---|---|
| ~12,200 summarize | 16-bit | 8.88 tok/s | 14.27 tok/s | 12.17 tok/s | 15.77 tok/s (MTP) | 17.26 / 16.14 GB |
| ~32,560 summarize | 16-bit | 8.43 tok/s | over the cap (18.35 GB at load) | 11.33 tok/s | 14.49 tok/s (MTP) | – / 17.56 GB |
| ~32,560 summarize | 8-bit | 8.81 tok/s | 9.98 tok/s | 11.34 tok/s | 13.70 tok/s (MTP) | 17.60 / 16.56 GB |
| ~32,560 edit | 8-bit | 8.98 tok/s | 12.63 tok/s | 11.27 tok/s | 25.81 tok/s (MTP) · 32.32 tok/s (context drafts) | 17.60 / 16.58 GB |

Plain llama.cpp decodes at 0.7–0.8x the plain speed of that streamdense build under the same RAM cap; its prompt read
(72–79 tok/s, 426–455 s at 32K) was about the same as that build's, and about 10% slower with MTP on. With MTP on both
sides, streamdense (2026-11-16/17) vs llama.cpp is 1.10x faster at 12K (15.77 / 14.27) and 1.4x (prose, 13.70 / 9.98)
to 2.0x (edit, 25.81 / 12.63) faster at 32K (2.6x on the edit with context drafts, 32.32 / 12.63), using about 1 GB
less RAM. llama.cpp's MTP output equals its plain output. Its tokenizer gives the same token ids; the two
quantizations differ, so greedy outputs share the first tokens and then diverge (first difference at token 10 of the
12K prompt). The current build is faster than these streamdense columns: plain on the summarize prompt 13.0–13.6 tok/s
instead of 11.3–12.2, and MTP the same or faster (tables above; the edit prompt wording has changed since).

## Requirements

- A Mac with Apple Silicon (Metal GPU) and enough unified memory for the 16 GB cap (18 GB for 32K
  context) plus room for the OS.
- Rust (stable; CI pins 1.97.1). Xcode / Swift for the app (macOS 14+).
- About 16 GB of disk for the 4-bit model.

## Build

```sh
cd engine && cargo build --release
```

Binaries in `engine/target/release/`: `streamdense` (subcommands include `gateway`, `up`, `config`, `qwen`),
`sd-watchdog` (RAM cap guard) and `sd-fetch` (parallel Hugging Face downloader).

## Get the model

Weights are not part of this repository. Download the 4-bit MLX package
([p4ik/Qwen3.8-27B-MLX-4bit](https://huggingface.co/p4ik/Qwen3.8-27B-MLX-4bit)) into `models/qwen38_27b_mlx4`:

```sh
engine/target/release/sd-fetch repo --repo p4ik/Qwen3.8-27B-MLX-4bit --out models/qwen38_27b_mlx4 --resume
```

## Run

Gateway (Anthropic Messages API on `127.0.0.1:8898`), with every limit taken from `streamdense.toml`:

```sh
engine/target/release/streamdense up --log /tmp/gw.jsonl
```

`streamdense up` starts `sd-watchdog` + `nice` + `streamdense gateway` with the values from the config file; extra
arguments go to the gateway and win over the file (e.g. `streamdense up --max-ctx 12288 --no-mtp`). The long form:

```sh
B=engine/target/release
$B/sd-watchdog --cap-gb 16 --margin-gb 0 --swap-gb 7 -- nice -n 10 \
  $B/streamdense gateway --model models/qwen38_27b_mlx4 --port 8898 --max-ctx 8192 --mtp --log /tmp/gw.jsonl
```

Point Claude Code at it:

```sh
eval "$(engine/target/release/streamdense gateway --print-env --port 8898)"
claude --bare
```

Options, snapshots and the request log are described in [docs/GATEWAY.md](docs/GATEWAY.md).

## Check the numbers yourself

The numbers above come from the commands below. Speeds depend on the Mac (memory bandwidth); the table numbers are
from a Mac mini M4 Pro 48 GB, and repeated runs vary by up to about 7%. Run one model process at a time; the 27B steps
peak at 15.4 GB (short prompts) to 17.6 GB (32K, bf16 KV), so leave that much free plus room for the OS (we kept 22 GB
free on the 48 GB Mac).

**1. Attention kernels are bit-identical (no model, about 0.3 GB, about 10 s after the build)**

```sh
cd engine && cargo test --release -p streamdense-model --lib verify_attn_long_bit_identical -- --nocapture
```

**2. MTP output is identical to plain greedy decoding (27B, about 1 minute per run)**

Each run compares the f32 logits of every MTP-verified position, bit for bit, with plain one-token decode, at draft
depths 2, 4, 7 and auto, on the four built-in prompts (prose, code, arithmetic, repetitive):

```sh
cd engine
cargo build --release
T=$(cargo test --release -p streamdense-model --test mtp_exact_27b --no-run 2>&1 | grep -o 'target/release/deps/mtp_exact_27b-[0-9a-f]*' | head -1)
target/release/sd-watchdog --cap-gb 17 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1
SD_VERIFY_FUSED=0 target/release/sd-watchdog --cap-gb 17 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1   # without fused verify
```

The table at the end counts bit-identical positions per prompt and depth; any mismatch fails the test. Long-context
exactness uses the same binary with a prompt file (see step 3), e.g.
`SD_EXACT_PROMPT_FILE=testdata/prompts/summarize_8k.ids SD_EXACT_MAX_CTX=10240`. Results: [docs/EXACTNESS.md](docs/EXACTNESS.md).

**3. Decode speed, plain vs MTP (27B)**

Same harness in speed mode: plain greedy, then MTP auto, token ids only, with decode tok/s, acceptance and a check
that the MTP tokens equal the plain ones:

```sh
SD_EXACT_BENCH=1 SD_EXACT_N=128 target/release/sd-watchdog --cap-gb 17 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1
SD_EXACT_BENCH=1 SD_EXACT_N=128 SD_EXACT_KV=q8 target/release/sd-watchdog --cap-gb 17 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1   # 8-bit KV
SD_EXACT_BENCH=1 SD_EXACT_N=128 SD_EXACT_KV=q8 SD_VERIFY_FUSED=0 target/release/sd-watchdog --cap-gb 17 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1   # compare without fused verify
```

The long-context rows use the same harness with a prompt file of chat-templated token ids (whitespace separated).
The files are in the repo, in `engine/testdata/prompts/` (`summarize_1k`, `summarize_4k`, `summarize_8k`,
`summarize_12k`, `summarize_32k`, `edit_12k`, `edit_32k`, `.ids`), built from a fixed list of this repo's source files
by `cargo run --release -p streamdense-tokenizer --example make_prompts` (from `engine/`; rerunning it on a later
tree gives different ids). The 32K summarize row with 8-bit KV, from `engine/`:

```sh
SD_EXACT_BENCH=1 SD_EXACT_N=128 SD_EXACT_KV=q8 SD_EXACT_PROMPT_FILE=testdata/prompts/summarize_32k.ids \
  SD_EXACT_MAX_CTX=32768 SD_EXACT_CAP_GB=18 target/release/sd-watchdog --cap-gb 18 --margin-gb 0 -- $T --ignored --nocapture --test-threads 1
```

Drop `SD_EXACT_KV=q8` for the bf16 rows, use `edit_32k.ids` / `edit_12k.ids` for the edit rows and add
`SD_EXACT_CTX_DRAFT=7` for the context-draft rows.

**4. Through the gateway, as a client sees it**

Start the gateway (see [Run](#run)), send one request, and read the timing from the request log:

```sh
curl -sN http://127.0.0.1:8898/v1/messages -H 'content-type: application/json' -d '{"model": "qwen38-27b",
  "max_tokens": 256, "stream": true, "messages": [{"role": "user",
  "content": "Write a Rust function that checks whether a string is a palindrome."}]}'
tail -1 /tmp/gw.jsonl    # ttft_s (first token), decode_tok_s, n_prompt, spec (MTP passes / acceptance)
```

## Supported models

The gateway above (MTP speculative decoding) is built for Qwen3.8-27B. Other dense models run through
`sd-model-layer`, plain greedy decoding, raw prompt (`--prompt`) or the model's chat template (`--chat`, every family below
except the StarCoder2 base model). Head dims 64 / 96 / 128 / 160 / 256.
Full guide, limits and example output: [engine/model_layer/README.md](engine/model_layer/README.md).

| Family | `model_type` | Engine | Notes |
|---|---|---|---|
| Qwen2 / Qwen2.5 dense | `qwen2` | [engine/dense-engine](engine/dense-engine/README.md) | head dim 64 / 128 (0.5B and up); checked against MLX on Qwen2.5-1.5B-Instruct and Qwen2.5-0.5B-Instruct |
| Qwen3 dense | `qwen3` | [engine/dense-engine](engine/dense-engine/README.md) | head dim 128; checked against MLX on Qwen3-1.7B and Qwen3-0.6B |
| Qwen3.5 / Qwen3.8 hybrid | `qwen3_5`, `qwen3_5_text` | main engine (`engine/crates/streamdense-model`) | Qwen3.8-27B; full features through the gateway; small models run through `sd-model-layer` (tied embeddings, no MTP): checked against MLX on Qwen3.5-0.8B |
| Llama (Llama 3.x, SmolLM) | `llama` | [engine/dense-engine](engine/dense-engine/README.md) | head dim 64 / 128 / 256, llama3 RoPE; checked against MLX on Llama-3.2-1B-Instruct and SmolLM-135M-Instruct ([results](engine/model_layer/README.md#llama-granite-gemma-vs-mlx-2026-11-14)) |
| Granite (dense) | `granite` | [engine/dense-engine](engine/dense-engine/README.md) | Granite multipliers; checked against MLX on granite-4.2-3b ([results](engine/model_layer/README.md#llama-granite-gemma-vs-mlx-2026-11-14)); MoE / Mamba-hybrid Granite refused |
| Gemma 1 | `gemma` | [engine/dense-engine](engine/dense-engine/README.md) | tanh GELU (per config); checked against MLX on gemma-1.1-2b-it ([results](engine/model_layer/README.md#llama-granite-gemma-vs-mlx-2026-11-14)) |
| Gemma 2 | `gemma2` | [engine/dense-engine](engine/dense-engine/README.md) | soft caps, sliding window; checked against MLX on gemma-2-2b-it, also past the 4096-token window (16 / 16 at 4331 prompt tokens vs a correctly windowed reference) ([results](engine/model_layer/README.md#llama-granite-gemma-vs-mlx-2026-11-14)) |
| Gemma 3 (text) | `gemma3_text` | [engine/dense-engine](engine/dense-engine/README.md) | head dim 256, sliding window; checked against MLX on gemma-3-270m-it; past the 512-token window the misses are bf16 near-ties (layer-by-layer check, no bug found) ([results](engine/model_layer/README.md#llama-granite-gemma-vs-mlx-2026-11-14)) |
| Mistral | `mistral` | [engine/dense-engine](engine/dense-engine/README.md) | Llama layer math, `[INST]` chat templates (v0.3, Nemo, Tekken); checked against MLX on Mistral-7B-Instruct-v0.3 ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| Phi-3 / Phi-3.5 / Phi-4-mini | `phi3` | [engine/dense-engine](engine/dense-engine/README.md) | fused qkv / gate_up, partial rotary, LongRoPE (as mlx_lm), head dim 96 / 128; checked against MLX on Phi-4-mini-instruct and Phi-3.5-mini-instruct; prompts over 4096 tokens not exercised ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| OLMo 2 | `olmo2` | [engine/dense-engine](engine/dense-engine/README.md) | post-norm layers, q / k norm over the whole projection; checked against MLX on OLMo-2-1124-7B-Instruct ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| SmolLM3 | `smollm3` | [engine/dense-engine](engine/dense-engine/README.md) | no-RoPE layers; chat template with the local date (as HF); checked against MLX on SmolLM3-3B ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| GLM-4 (0414) | `glm4` | [engine/dense-engine](engine/dense-engine/README.md) | four norms, fused gate_up, interleaved partial RoPE; checked against MLX on GLM-4-9B-0414 ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| StableLM 2 | `stablelm` | [engine/dense-engine](engine/dense-engine/README.md) | LayerNorm, sequential or parallel residual, per-head LayerNorm QK-norm, partial RoPE, head dim 64 / 160 (160 synthetic-tested only); checked against MLX on stablelm-2-1_6b-chat ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| Command R7B | `cohere2` | [engine/dense-engine](engine/dense-engine/README.md) | LayerNorm, parallel block, sliding layers + no-RoPE full layers, logit scale; checked against MLX on c4ai-command-r7b-12-2024 ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |
| StarCoder2 | `starcoder2` | [engine/dense-engine](engine/dense-engine/README.md) | LayerNorm, non-gated GELU MLP, biases; base model, `--prompt` only (no chat template); checked against MLX on starcoder2-3b ([results](engine/model_layer/README.md#more-families-vs-mlx-2026-11-15)) |

MLX 4-bit (group 64) weights only. MoE models and other families are refused by name.

```sh
cd engine/model_layer && cargo build --release
B=engine/model_layer/target/release
$B/sd-model-layer inspect models/<model_dir>                                  # family, engine, what applies; reads no weights
$B/sd-model-layer run models/<model_dir> --prompt "def fibonacci(n):" --max-tokens 48
$B/sd-model-layer run models/<model_dir> --chat "Name three primary colors." --max-tokens 32   # all families
```

## Configuration

`streamdense.toml` at the repo root holds the RAM cap and the run settings for every model run (gateway, `qwen serve`,
the app): `[ram]` (`cap_gb = 16.0`, `swap_gb = 7`, `margin_gb = 0`, `nice = 10`), `[gateway]` (model, port 8898,
max_ctx 8192, MTP, speculative depth, matmul family), `[watcher]`, `[snapshots]` and `[history]`. The cap is enforced on the real footprint: `sd-watchdog` stops the process and the
engine aborts itself above it.

`streamdense config` prints the resolved values and where they came from; command-line flags override the file.

Profiles: `[profile] name = "coding"` (or `streamdense up --profile coding`) applies a named set of defaults under the
file's explicit values (flags still win). `coding` = 32K context, 8-bit KV, MTP auto + context drafts,
4 rewind checkpoints (one pinned at the end of the system + tools turn), 18 GB cap (17.5 GB startup estimate),
thinking off, snapshot files capped at 8 GB, saves of the live chat and of each new system + tools prefix evict old
files first instead of being skipped by the free-disk floor. See
[docs/GATEWAY.md](docs/GATEWAY.md#profiles).
Search order: `$SD_CONFIG`, `./streamdense.toml`, the repo root, `~/.config/streamdense/config.toml`.

## App

Native SwiftUI chat app (`app/`, macOS 14+). It starts the engine itself under `sd-watchdog` (cap from
`streamdense.toml`) and talks to it over the JSON-lines protocol in [docs/SERVE_PROTOCOL.md](docs/SERVE_PROTOCOL.md).

```sh
cd engine && cargo build --release      # engine binaries the app spawns
app/run.sh                              # RAM gate, builds the app if needed, opens the window
app/run.sh --autoload                   # same, and loads the 27B at startup
```

Quitting the app stops the engine and frees its RAM.

## Tests

Fast set (no `models/`, no GPU; what CI runs, `.github/workflows/ci.yml`):

```sh
cd engine && cargo fast          # alias in engine/.cargo/config.toml; add `-- --show-output` to see SKIP lines
```

Plain `cargo test` in `engine/` also runs the Metal GPU tests and the tests that use a small test model in `models/`;
without weights they print `SKIP: ...` and return. Lints: `cargo clippy --workspace --all-targets --locked -- -D warnings`
(allowed style lints and why are listed in `engine/Cargo.toml`).

## History

Development started on 2026-10-31. The public git history begins on 2026-11-14, when the code was first published.

## License

[PolyForm Strict License 1.0.0](https://polyformproject.org/licenses/strict/1.0.0): see [`LICENSE`](LICENSE). You may
download, build and run streamdense for noncommercial purposes. Commercial use, modification and redistribution are not
permitted without written permission from the copyright holder. Third-party code, crates and models keep their own
licenses: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Model weights are not part of this repo.
