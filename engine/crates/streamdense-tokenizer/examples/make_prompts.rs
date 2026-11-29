//! Long-context prompt files for the 27B harness (tests/mtp_exact_27b.rs, `SD_EXACT_PROMPT_FILE`): chat-templated
//! token ids, whitespace-separated u32, the same template as the harness's built-in PROMPTS:
//!   [248045, 846, 198] ("<|im_start|>user\n") + body + [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
//!   ("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n").
//! The body is built from a FIXED list of repo source files (`FILES`, sorted by path), each preceded by a
//! `// ===== <path> =====` line, concatenated and cut at a line boundary so the whole prompt is at most the target
//! length (12 template tokens included):
//! - summarize_{1k,4k,8k,12k,32k} (targets 1,000 / 4,000 / 8,170 / 12,200 / 32,560 tokens):
//!   "Summarize what this Rust code does, file by file.\n\n" + code.
//! - edit_{12k,32k} (targets 12,200 / 32,560): code + an instruction to rewrite the last 80 lines replacing eprintln!
//!   with log::info!, keeping the code otherwise identical. The code is the same sorted list with `EDIT_LAST` moved to
//!   the end (whole file), so the last 80 lines always hold eprintln! calls; the other files fill the rest. The
//!   instruction names that file and its two eprintln! calls: with "the last 80 lines" alone the 27B (greedy, q8 KV)
//!   copied the code at ~12K but at ~32K answered that those lines hold no eprintln! (prose, no copy).
//! The generated files are committed in engine/testdata/prompts/ (each < 300 KB), so the measurements stay
//! reproducible after the source files change; rerunning this on a later tree gives different ids.
//! Run (from engine/): cargo run --release -p streamdense-tokenizer --example make_prompts -- [--model DIR] [--out DIR]
//!   --model: tokenizer dir (default models/qwen38_27b_mlx4 at the repo root); --out: default engine/testdata/prompts.
//!   --decode FILE: print the text of a whitespace-separated id file instead (e.g. the harness's SD_EXACT_SAVE_IDS output).
//! Use: SD_EXACT_PROMPT_FILE=testdata/prompts/summarize_8k.ids SD_EXACT_MAX_CTX=10240 <mtp_exact_27b test binary> ...
use std::io::Write;
use streamdense_tokenizer::Tokenizer;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../..");
const HEAD: [u32; 3] = [248045, 846, 198];
const TAIL: [u32; 9] = [248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271];
/// Source files, paths relative to the repo root, in sorted order.
const FILES: [&str; 16] = [
    "engine/crates/streamdense-core/src/alloc.rs",
    "engine/crates/streamdense-core/src/arena.rs",
    "engine/crates/streamdense-core/src/budget.rs",
    "engine/crates/streamdense-core/src/f16.rs",
    "engine/crates/streamdense-core/src/footprint.rs",
    "engine/crates/streamdense-core/src/io.rs",
    "engine/crates/streamdense-core/src/safetensors.rs",
    "engine/crates/streamdense-gateway/src/chatmap.rs",
    "engine/crates/streamdense-gateway/src/client.rs",
    "engine/crates/streamdense-gateway/src/compact.rs",
    "engine/crates/streamdense-gateway/src/http.rs",
    "engine/crates/streamdense-gateway/src/planner.rs",
    "engine/crates/streamdense-gateway/src/snap.rs",
    "engine/crates/streamdense-tokenizer/src/chat.rs",
    "engine/crates/streamdense-tokenizer/src/pipeline.rs",
    "engine/crates/streamdense-tokenizer/src/tools.rs",
];
/// The edit prompts end with this file (84 lines, eprintln! at lines 37 and 48).
const EDIT_LAST: &str = "engine/crates/streamdense-core/src/footprint.rs";
const SUMMARIZE: &str = "Summarize what this Rust code does, file by file.\n\n";
const EDIT: &str = "\n\nRewrite the last 80 lines of the code above (the end of engine/crates/streamdense-core/src/footprint.rs, \
which has two eprintln! calls): replace every eprintln! with log::info! and keep the code otherwise identical. Output only the \
rewritten 80 lines.";
const SUMMARIZE_TARGETS: [(&str, usize); 5] = [("1k", 1000), ("4k", 4000), ("8k", 8170), ("12k", 12200), ("32k", 32560)];
const EDIT_TARGETS: [(&str, usize); 2] = [("12k", 12200), ("32k", 32560)];
const MAX_FILE_BYTES: u64 = 300_000;

fn file_lines(path: &str) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(format!("{}/{}", ROOT, path)).map_err(|e| format!("read {}: {}", path, e))?;
    let mut v = vec![format!("// ===== {} =====", path)];
    v.extend(text.lines().map(|l| l.to_string()));
    Ok(v)
}

/// Largest n such that encode(pre + lines[..n] + fixed + post) fits `body` tokens (binary search; checked at the end).
fn fit(tk: &Tokenizer, pre: &str, lines: &[String], fixed: &str, post: &str, body: usize) -> Result<(Vec<u32>, usize), String> {
    let make = |n: usize| -> String {
        let mut s = String::from(pre);
        for l in &lines[..n] { s.push_str(l); s.push('\n'); }
        s.push_str(fixed);
        s.push_str(post);
        s
    };
    let (mut lo, mut hi) = (0usize, lines.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if tk.encode(&make(mid)).len() <= body { lo = mid; } else { hi = mid - 1; }
    }
    let ids = tk.encode(&make(lo));
    if ids.len() > body || lo == 0 { return Err(format!("cannot fit {} body tokens (lines {})", body, lo)); }
    Ok((ids, lo))
}

fn write_ids(dir: &str, name: &str, body: &[u32]) -> Result<u64, String> {
    let ids: Vec<u32> = HEAD.iter().chain(body).chain(TAIL.iter()).copied().collect();
    let path = format!("{}/{}.ids", dir, name);
    let mut f = std::fs::File::create(&path).map_err(|e| format!("{}: {}", path, e))?;
    for chunk in ids.chunks(20) {
        let line: Vec<String> = chunk.iter().map(|x| x.to_string()).collect();
        writeln!(f, "{}", line.join(" ")).map_err(|e| e.to_string())?;
    }
    drop(f);
    let bytes = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
    if bytes >= MAX_FILE_BYTES { return Err(format!("{}: {} bytes >= {}", path, bytes, MAX_FILE_BYTES)); }
    println!("{:<14} {:>6} tokens {:>7} bytes", name, ids.len(), bytes);
    Ok(bytes)
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = arg("--model").unwrap_or_else(|| format!("{}/models/qwen38_27b_mlx4", ROOT));
    let out = arg("--out").unwrap_or_else(|| format!("{}/engine/testdata/prompts", ROOT));
    let tk = Tokenizer::from_path(&model)?;
    if let Some(f) = arg("--decode") {
        let t = std::fs::read_to_string(&f).map_err(|e| format!("{}: {}", f, e))?;
        let ids: Vec<u32> = t.split_whitespace().map(|x| x.parse().map_err(|e| format!("{}: {:?}: {}", f, x, e))).collect::<Result<_, _>>()?;
        println!("{}", tk.decode(&ids));
        return Ok(());
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {}", out, e))?;
    let fixed_len = HEAD.len() + TAIL.len();

    let mut all = Vec::new();
    for p in FILES { all.extend(file_lines(p)?); }
    for (tag, target) in SUMMARIZE_TARGETS {
        let (body, n) = fit(&tk, SUMMARIZE, &all, "", "", target - fixed_len)?;
        write_ids(&out, &format!("summarize_{}", tag), &body)?;
        eprintln!("  summarize_{}: {} of {} code lines", tag, n, all.len());
    }

    let mut rest = Vec::new();
    for p in FILES.iter().filter(|p| **p != EDIT_LAST) { rest.extend(file_lines(p)?); }
    let mut last = file_lines(EDIT_LAST)?.join("\n");
    last.push('\n');
    for (tag, target) in EDIT_TARGETS {
        let (body, n) = fit(&tk, "", &rest, &last, EDIT, target - fixed_len)?;
        write_ids(&out, &format!("edit_{}", tag), &body)?;
        eprintln!("  edit_{}: {} of {} code lines + {}", tag, n, rest.len(), EDIT_LAST);
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("make_prompts: {}", e); std::process::exit(1); }
}
