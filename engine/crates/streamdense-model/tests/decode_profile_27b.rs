//! Plain greedy decode profile on the REAL 27B (models/qwen38_27b_mlx4): per token, wall time (on_tok timestamps)
//! vs the command buffer's GPU time (`StreamStats.gpu_ms`, GPUEndTime - GPUStartTime of the one decode CB per token
//! in `feed_stream`). Engine options as the mtp_exact_27b bench (MTP engine, q8 KV, max_ctx 2048, activity + read
//! mask hooks on, gemv mma). SD_PROF_FUSED=1 also opens a second engine (the first dropped) with `decode_fused`.
//! Env: SD_PROF_N (tokens per run, default 64), SD_PROF_ROUNDS (runs per engine, default 3).
//! Run (under sd-watchdog): decode_profile_27b-<hash> --ignored --nocapture --test-threads 1
use std::time::Instant;

use streamdense_model::{KvFormat, QwenEngine, QwenOptions};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
// "prose" prompt of mtp_exact_27b (chat-templated)
const PROSE: &[u32] = &[248045, 846, 198, 7734, 264, 2716, 13901, 883, 264, 11012, 6353, 4088, 539, 264, 21128, 303, 40297, 13, 248046, 198,
                        248045, 74455, 198, 248068, 271, 248069, 271];

fn profile(d: &str, fused: bool, n: usize, rounds: usize) {
    let vk = format!("{}/draft_vocab.keep", d);
    let opt = QwenOptions {
        max_ctx: 2048, kv: KvFormat::Q8, mtp: true, spec_depth: 7, spec_auto: true, activity: true, activity_batch: true, read_mask: true,
        draft_vocab: std::path::Path::new(&vk).exists().then(|| vk.clone().into()), decode_fused: fused, ..Default::default()
    };
    let t = Instant::now();
    let e = QwenEngine::open(d, opt).unwrap();
    eprintln!("decode_fused {}: open {:.1} s, gemv {}", fused, t.elapsed().as_secs_f64(), e.opt.gemv.name());
    for r in 0..=rounds {
        e.reset();
        let mut ts: Vec<Instant> = vec![];
        let st = e.feed_stream(PROSE, n, &[], &mut |_| { ts.push(Instant::now()); true }).unwrap();
        // the first on_tok is the prefill's token; the decode passes are the gaps after it (st.gen - 1 passes)
        let passes = ts.len() - 1;
        let wall: Vec<f64> = ts.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1e3).collect();
        let wall_ms = wall.iter().sum::<f64>() / passes as f64;
        let gpu = st.gpu_ms / passes as f64;
        let mut s = wall.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("{} round {}: {} decode passes (1 CB / commit / wait each) | wall {:.2} ms/token (median {:.2}, min {:.2}) | GPU {:.2} ms/token | wall - GPU {:.2} ms | {:.2} tok/s",
                  if fused { "fused" } else { "plain" }, if r == 0 { "warmup".to_string() } else { r.to_string() }, passes, wall_ms, s[passes / 2], s[0], gpu,
                  wall_ms - gpu, 1e3 / wall_ms);
    }
}

#[test]
#[ignore]
fn decode_profile_27b() {
    let d = format!("{}/models/qwen38_27b_mlx4", ROOT);
    if !std::path::Path::new(&format!("{}/config.json", d)).exists() { eprintln!("SKIP: needs {}", d); return; }
    let n: usize = std::env::var("SD_PROF_N").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let rounds: usize = std::env::var("SD_PROF_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
    profile(&d, false, n, rounds);
    if std::env::var("SD_PROF_FUSED").is_ok_and(|s| s == "1") { profile(&d, true, n, rounds); }
}
