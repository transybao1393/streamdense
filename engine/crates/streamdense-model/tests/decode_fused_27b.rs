//! `QwenOptions.decode_fused` on the REAL 27B (models/qwen38_27b_mlx4): plain greedy decode (`feed_stream`) with
//! decode_fused OFF and ON must give BIT-IDENTICAL f32 logits rows at every position (position 0 = the prompt read's
//! row). One engine at a time: the OFF engine writes every row to SD_DF_DIR/off_<prompt>.f32 and is dropped, then the
//! ON engine compares each row against the file. Options as mtp_exact_27b (MTP engine, gemv mma, fast prefill, draft
//! vocab, activity + read mask hooks on = the gateway's full mode; with the read-mask region the encode-ahead half is
//! skipped, only the MmaD twins change). SD_DF_RM=0: read mask off (the encode-ahead runs too; `qwen serve` options).
//! Env: SD_EXACT_MODEL, SD_EXACT_N (tokens per prompt, default 48), SD_EXACT_KV (bf16 | q8, default bf16),
//! SD_EXACT_MAX_CTX (default 2048), SD_EXACT_PROMPT_FILE (u32 token ids, whitespace separated: one prompt instead of
//! the 4 built-in ones), SD_DF_DIR (scratch dir for the rows; default $TMPDIR/sd_decode_fused).
//! Run (under sd-watchdog): decode_fused_27b-<hash> --ignored --nocapture --test-threads 1
use std::io::{Read, Write};
use std::time::Instant;

use streamdense_model::{KvFormat, QwenEngine, QwenOptions};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
// the 4 chat-templated prompts of mtp_exact_27b
const PROMPTS: [(&str, &[u32]); 4] = [
    ("prose", &[248045, 846, 198, 7734, 264, 2716, 13901, 883, 264, 11012, 6353, 4088, 539, 264, 21128, 303, 40297, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]),
    ("code", &[248045, 846, 198, 7734, 264, 12654, 709, 421, 4523, 279, 307, 7324, 76938, 1324, 5199, 7638, 11, 440, 264, 4479, 889, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]),
    ("arith", &[248045, 846, 198, 44712, 220, 18, 23, 19, 22, 348, 220, 17, 21, 2923, 539, 2923, 11, 1179, 884, 220, 16, 17, 24, 20, 310, 279, 1067, 13, 6712, 1754, 2923, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]),
    ("repeat", &[248045, 846, 198, 37436, 279, 2614, 1500, 6681, 4097, 2942, 11, 799, 791, 1500, 25, 561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]),
];

fn logits0(e: &QwenEngine) -> &[f32] {
    let v = e.w.lm_head.rows;
    unsafe { std::slice::from_raw_parts(e.arena.base().add(e.io().logits) as *const f32, v) }
}

#[test]
#[ignore]
fn decode_fused_27b_bit_identical() {
    let d = std::env::var("SD_EXACT_MODEL").unwrap_or_else(|_| format!("{}/models/qwen38_27b_mlx4", ROOT));
    if !std::path::Path::new(&d).exists() { eprintln!("SKIP: no model at {}", d); return; }
    let n: usize = std::env::var("SD_EXACT_N").ok().and_then(|s| s.parse().ok()).unwrap_or(48);
    let max_ctx: usize = std::env::var("SD_EXACT_MAX_CTX").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
    let kv = match std::env::var("SD_EXACT_KV").as_deref() { Ok("q8") => KvFormat::Q8, _ => KvFormat::Bf16 };
    let rm = std::env::var("SD_DF_RM").map_or(true, |s| s != "0");
    let sdir = std::path::PathBuf::from(std::env::var("SD_DF_DIR").unwrap_or_else(|_| std::env::temp_dir().join("sd_decode_fused").display().to_string()));
    std::fs::create_dir_all(&sdir).unwrap();
    let prompts: Vec<(String, Vec<u32>)> = match std::env::var("SD_EXACT_PROMPT_FILE") {
        Ok(p) => vec![("file".into(), std::fs::read_to_string(&p).unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect())],
        Err(_) => PROMPTS.iter().map(|(a, b)| (a.to_string(), b.to_vec())).collect(),
    };
    let vk = format!("{}/draft_vocab.keep", d);
    let mk = |fused: bool| QwenOptions {
        max_ctx, kv, mtp: true, spec_depth: 7, spec_auto: true, activity: true, activity_batch: true, read_mask: rm,
        draft_vocab: std::path::Path::new(&vk).exists().then(|| vk.clone().into()), decode_fused: fused, ..Default::default()
    };
    let mut toks_off: Vec<Vec<u32>> = vec![];
    let (mut compared, mut bad) = (0usize, 0usize);
    for fused in [false, true] {
        let t = Instant::now();
        let e = QwenEngine::open(&d, mk(fused)).unwrap();
        eprintln!("decode_fused {} (opt {}): open {:.1} s, gemv {}, kv {:?}, read_mask {}, max_ctx {}", fused, e.opt.decode_fused,
                  t.elapsed().as_secs_f64(), e.opt.gemv.name(), e.opt.kv, rm, max_ctx);
        assert_eq!(e.opt.decode_fused, fused, "SD_DECODE_FUSED must not be set for this test");
        let v = e.w.lm_head.rows;
        for (pi, (name, ids)) in prompts.iter().enumerate() {
            let path = sdir.join(format!("off_{}.f32", name));
            e.reset();
            let mut toks: Vec<u32> = vec![];
            let mut first: Option<(usize, f32)> = None;
            let (mut cmp, mut mism) = (0usize, 0usize);
            let t = Instant::now();
            if !fused {
                let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
                e.feed_stream(ids, n, &[], &mut |tk| {
                    let l = logits0(&e);
                    f.write_all(unsafe { std::slice::from_raw_parts(l.as_ptr() as *const u8, v * 4) }).unwrap();
                    toks.push(tk);
                    true
                }).unwrap();
                f.flush().unwrap();
                eprintln!("off {}: prompt {} tokens, {} tokens in {:.1} s", name, ids.len(), toks.len(), t.elapsed().as_secs_f64());
                toks_off.push(toks);
            } else {
                let mut f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
                let mut buf = vec![0u8; v * 4];
                e.feed_stream(ids, n, &[], &mut |tk| {
                    let pos = toks.len();
                    toks.push(tk);
                    if f.read_exact(&mut buf).is_err() { return false; }
                    let l = logits0(&e);
                    let lb = unsafe { std::slice::from_raw_parts(l.as_ptr() as *const u8, v * 4) };
                    cmp += 1;
                    if lb != &buf[..] {
                        mism += 1;
                        if first.is_none() {
                            let r: &[f32] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const f32, v) };
                            let md = l.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                            first = Some((pos, md));
                        }
                    }
                    true
                }).unwrap();
                let same = toks == toks_off[pi];
                eprintln!("on {}: {} tokens in {:.1} s; logits rows compared {}, bit-identical {}, mismatches {}{}; tokens equal off: {}",
                          name, toks.len(), t.elapsed().as_secs_f64(), cmp, cmp - mism, mism,
                          first.map_or(String::new(), |(p, md)| format!(" (first at position {}, max |diff| {:e})", p, md)), same);
                compared += cmp;
                bad += mism + usize::from(!same || cmp != toks_off[pi].len());
                let _ = std::fs::remove_file(&path);
            }
        }
        drop(e);
    }
    eprintln!("decode_fused 27B: {} positions compared, {} mismatches", compared, bad);
    assert_eq!(bad, 0, "decode_fused changed the output");
}
