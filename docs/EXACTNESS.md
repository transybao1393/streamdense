# Exactness of MTP speculative decoding

MTP speculative decoding in streamdense is lossless: every policy produces the same tokens as plain greedy decoding.
This page lists what was checked on Qwen3.8-27B (MLX 4-bit) and the results. All runs on a Mac mini M4 Pro 48 GB.
How to re-run the checks: steps 1–3 of [Check the numbers yourself](../README.md#check-the-numbers-yourself).

## What is checked

The 27B harness ([`mtp_exact_27b.rs`](../engine/crates/streamdense-model/tests/mtp_exact_27b.rs)) first decodes
plain greedy (one token per pass) and records the f32 logits row of every generated position. Then, from the same
prompt, it runs MTP speculative decode at draft depths 2, 4, 7 and auto, and compares the f32 logits row of every
MTP-verified position bit for bit with the plain row of the same position. Any mismatch fails the test. 47 positions
are compared per prompt and depth.

Engine setups:

- default: the gateway defaults of the day. Since 2026-11-29 the default includes fused verify; in the 2026-11-15
  runs it did not.
- fused verify: fused matmuls for check passes of 3..8 rows (`SD_VERIFY_FUSED=1`; `SD_VERIFY_FUSED=0` turns it off
  now that it is the default).
- batched verify attention, once on its short-context path and once with its batched two-pass kernels forced on.

## Short prompts

2026-11-15, four built-in prompts, 47 positions x 4 depths x 4 setups per prompt (default; fused verify; batched
verify attention on its short-context path; batched two-pass kernels forced on). All 3,008 verified positions had
f32 logits bit-identical to plain one-token decode, including positions where the top-2 logit gap was 0.04.

| Prompt | Logits bit-identical (4 setups) | MTP acceptance, depth 2 / 4 / 7 / auto |
|---|---|---|
| Prose | 752 / 752 | 0.48 / 0.30 / 0.18 / 0.30 |
| Code | 752 / 752 | 1.00 / 0.91 / 0.84 / 0.75 |
| Arithmetic | 752 / 752 | 0.88 / 0.86 / 0.64 / 0.51 |
| Repetitive | 752 / 752 | 1.00 / 1.00 / 1.00 / 0.86 |

Acceptance is for the default setup (forcing the two-pass kernels changes attention rounding for plain and MTP decode
alike, so the prose reply and its acceptance differ there). Peak RAM 15.4 GB (15.38 GB), about 1 minute per run
including the model load.

2026-11-29 re-runs: the default and fused-verify setups, then, after fused verify became the default, again with
`SD_VERIFY_FUSED=0`. In every run all 16 prompt x depth rows were 47 / 47 bit-identical.

## Long contexts

Decode here crosses the 1,024-key switch to two-pass attention and the 8,192-key switch to the split-K path. Prompts
are built from this repo's source; 47 decode positions x 4 depths per run and setup. bf16 KV unless noted.

| Date | Prompt tokens | Setups | Keys at decode: <1,024 / 1,024–8,192 / >8,192 | Logits bit-identical | Smallest top-2 gap |
|---|---|---|---|---|---|
| 2026-11-15 | ~1,000 | default, batched verify attention | 23 / 24 / 0 | 376 / 376 | 0.034 |
| 2026-11-15 | ~4,000 | default | 0 / 47 / 0 | 188 / 188 | 0.0099 |
| 2026-11-15 | ~8,170 | default, batched verify attention, fused verify | 0 / 22 / 25 | 564 / 564 | 0.34 |
| 2026-11-15 | ~12,200 | default | 0 / 0 / 47 | 188 / 188 | 0.13 |
| 2026-11-15 | ~32,560 | default | 0 / 0 / 47 | 188 / 188 | 0.16 |
| 2026-11-29 | `summarize_8k.ids`, max_ctx 10240 | default | 0 / 32 / 15 | 188 / 188 | 0.1842 |
| 2026-11-29 | `summarize_32k.ids` (32,537), 8-bit KV, max_ctx 32768, cap 18 GB | default | 0 / 0 / 47 | 188 / 188 | 0.0452 |

The 2026-11-15 rows used the original prompt files, which were not kept. The 2026-11-29 rows use the committed files
in [`engine/testdata/prompts/`](../engine/testdata/prompts).

## Totals

2026-11-15: 4,512 verified positions (3,008 short, 1,504 long). 2026-11-29: 376 more long-context positions with the
committed prompt files, plus the short-prompt re-runs above. Zero mismatches.

## Attention kernels on their own

The attention kernels are also checked without the model (0.26 GB): verify passes of 1–8 rows are bit-identical to
one-row passes at 221 (position, row count) pairs up to 32,768 keys, each in bf16 and 8-bit KV (442 passes),
including the split-K chunk edges (`verify_attn_long_bit_identical` in `verify_bench.rs`; step 1 of
[Check the numbers yourself](../README.md#check-the-numbers-yourself)).
