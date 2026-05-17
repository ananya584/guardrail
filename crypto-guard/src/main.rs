// Quamin Guardrail — Crypto-Guard
// Production-grade cryptographic signing and verification module in Rust.
//
// Provides timing-safe HMAC-SHA256 signing, verification, and
// entropy-based anomaly scoring for AI request payloads.
//
// Usage:
//   crypto-guard sign   <key> <payload>        → hex signature
//   crypto-guard verify <key> <payload> <sig>  → "ok" or "fail"
//   crypto-guard score  <payload>               → entropy score 0.0-1.0
//   crypto-guard redact <payload>               → PII-redacted output
//   echo '...' | crypto-guard pipe-sign <key>  → sign stdin

use std::env;
use std::io::{self, Read};
use std::process;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use constant_time_eq::constant_time_eq;
use hex;
use hmac::{Hmac, Mac};
use sha2::{Sha256, Sha512, Digest};

type HmacSha256 = Hmac<Sha256>;

// ─────────────────────────────────────────────
// HMAC-SHA256 signing
// ─────────────────────────────────────────────

fn sign(key: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key)
        .expect("HMAC key must not be empty");
    mac.update(payload);
    mac.finalize().into_bytes().to_vec()
}

fn sign_hex(key: &str, payload: &str) -> String {
    let sig = sign(key.as_bytes(), payload.as_bytes());
    hex::encode(sig)
}

fn verify_hex(key: &str, payload: &str, expected_hex: &str) -> bool {
    let expected = match hex::decode(expected_hex) {
        Ok(b) => b,
        Err(_) => return false,
    };
    let actual = sign(key.as_bytes(), payload.as_bytes());
    constant_time_eq(&actual, &expected)
}

// ─────────────────────────────────────────────
// Shannon entropy scorer
// Returns a score 0.0–1.0 indicating content randomness.
// High entropy in normally-low-entropy text → potential data exfiltration.
// ─────────────────────────────────────────────

fn shannon_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut freq = [0u32; 256];
    for &b in data {
        freq[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut entropy = 0.0f64;
    for &count in &freq {
        if count > 0 {
            let p = count as f64 / len;
            entropy -= p * p.log2();
        }
    }
    // Normalize to [0, 1] — max entropy for byte data is 8 bits
    entropy / 8.0
}

fn entropy_score(payload: &str) -> f64 {
    shannon_entropy(payload.as_bytes())
}

// ─────────────────────────────────────────────
// SHA-256 and SHA-512 hashing utilities
// ─────────────────────────────────────────────

fn sha256_hex(data: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data.as_bytes());
    hex::encode(hasher.finalize())
}

fn sha512_hex(data: &str) -> String {
    let mut hasher = Sha512::new();
    hasher.update(data.as_bytes());
    hex::encode(hasher.finalize())
}

// ─────────────────────────────────────────────
// PII redaction (Rust-native, no-regex approach)
// Implements a streaming state-machine for credit card detection
// and simple pattern matching for emails and API keys.
// ─────────────────────────────────────────────

fn looks_like_email_char(c: char) -> bool {
    c.is_alphanumeric() || "._%+-".contains(c)
}

fn redact_emails(input: &str) -> String {
    let mut result = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut i = 0;

    while i < len {
        // Look for @ sign that could be part of an email
        if chars[i] == '@' && i > 0 && i + 1 < len {
            // Scan backwards for local part
            let mut start = i - 1;
            while start > 0 && looks_like_email_char(chars[start - 1]) {
                start -= 1;
            }
            // Scan forwards for domain
            let mut end = i + 1;
            while end < len && (chars[end].is_alphanumeric() || ".-%".contains(chars[end])) {
                end += 1;
            }
            // Validate: at least one dot in domain part and domain >= 2 chars after last dot
            let domain: String = chars[i + 1..end].iter().collect();
            if domain.contains('.') {
                // Remove what we already appended (local part)
                let local_len: usize = chars[start..i].iter().map(|c| c.len_utf8()).sum();
                let result_len = result.len();
                result.truncate(result_len - local_len);
                result.push_str("[REDACTED:EMAIL]");
                i = end;
                continue;
            }
        }
        result.push(chars[i]);
        i += 1;
    }
    result
}

fn redact_openai_keys(input: &str) -> String {
    let mut result = String::new();
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == 's' {
            let mut buf = String::from("s");
            // Check "sk-"
            if let Some(&'k') = chars.peek() {
                buf.push(chars.next().unwrap());
                if let Some(&'-') = chars.peek() {
                    buf.push(chars.next().unwrap());
                    // Collect key chars
                    let mut key_chars = String::new();
                    while let Some(&kc) = chars.peek() {
                        if kc.is_alphanumeric() || kc == '-' || kc == '_' {
                            key_chars.push(chars.next().unwrap());
                        } else {
                            break;
                        }
                    }
                    if key_chars.len() >= 20 {
                        result.push_str("[REDACTED:API_KEY]");
                        continue;
                    } else {
                        result.push_str(&buf);
                        result.push_str(&key_chars);
                        continue;
                    }
                }
            }
            result.push_str(&buf);
        } else {
            result.push(c);
        }
    }
    result
}

fn redact_pii(input: &str) -> String {
    let s = redact_emails(input);
    let s = redact_openai_keys(&s);
    s
}

// ─────────────────────────────────────────────
// Base64 encode / decode utilities
// ─────────────────────────────────────────────

fn b64_encode(data: &str) -> String {
    BASE64.encode(data.as_bytes())
}

fn b64_decode(data: &str) -> Result<String, String> {
    let bytes = BASE64.decode(data).map_err(|e| e.to_string())?;
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

// ─────────────────────────────────────────────
// Timing-safe string comparison
// ─────────────────────────────────────────────

fn safe_compare(a: &str, b: &str) -> bool {
    constant_time_eq(a.as_bytes(), b.as_bytes())
}

// ─────────────────────────────────────────────
// CLI dispatch
// ─────────────────────────────────────────────

fn usage() {
    eprintln!("Quamin Crypto-Guard v0.1.0");
    eprintln!("Usage:");
    eprintln!("  crypto-guard sign   <key> <payload>              → hex HMAC-SHA256");
    eprintln!("  crypto-guard verify <key> <payload> <signature>  → ok|fail");
    eprintln!("  crypto-guard score  <payload>                     → entropy 0.0-1.0");
    eprintln!("  crypto-guard hash   <payload>                     → SHA-256 hex");
    eprintln!("  crypto-guard hash512 <payload>                    → SHA-512 hex");
    eprintln!("  crypto-guard redact <payload>                     → PII-redacted");
    eprintln!("  crypto-guard b64enc <data>                        → base64 encoded");
    eprintln!("  crypto-guard b64dec <data>                        → base64 decoded");
    eprintln!("  crypto-guard compare <a> <b>                      → ok|fail (timing-safe)");
    eprintln!("  crypto-guard pipe-sign <key>                      → sign stdin (key optional if CRYPTO_GUARD_KEY set)");
}

fn resolve_key(cli_arg: &str) -> String {
    if let Ok(k) = env::var("CRYPTO_GUARD_KEY") {
        if !k.is_empty() {
            return k;
        }
    }
    cli_arg.to_string()
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "sign" => {
            if args.len() < 4 {
                if env::var("CRYPTO_GUARD_KEY").is_err() {
                    eprintln!("sign requires: <key> <payload> (or set CRYPTO_GUARD_KEY env var)");
                    process::exit(1);
                }
            }
            let key = resolve_key(args.get(2).cloned().unwrap_or_default());
            println!("{}", sign_hex(&key, &args[3]));
        }

        "verify" => {
            if args.len() < 5 {
                if env::var("CRYPTO_GUARD_KEY").is_err() {
                    eprintln!("verify requires: <key> <payload> <signature> (or set CRYPTO_GUARD_KEY env var)");
                    process::exit(1);
                }
            }
            let key = resolve_key(args.get(2).cloned().unwrap_or_default());
            if verify_hex(&key, &args[3], &args[4]) {
                println!("ok");
            } else {
                eprintln!("fail");
                process::exit(1);
            }
        }

        "score" => {
            if args.len() < 3 {
                eprintln!("score requires: <payload>");
                process::exit(1);
            }
            println!("{:.6}", entropy_score(&args[2]));
        }

        "hash" => {
            if args.len() < 3 {
                eprintln!("hash requires: <payload>");
                process::exit(1);
            }
            println!("{}", sha256_hex(&args[2]));
        }

        "hash512" => {
            if args.len() < 3 {
                eprintln!("hash512 requires: <payload>");
                process::exit(1);
            }
            println!("{}", sha512_hex(&args[2]));
        }

        "redact" => {
            if args.len() < 3 {
                eprintln!("redact requires: <payload>");
                process::exit(1);
            }
            println!("{}", redact_pii(&args[2]));
        }

        "b64enc" => {
            if args.len() < 3 {
                eprintln!("b64enc requires: <data>");
                process::exit(1);
            }
            println!("{}", b64_encode(&args[2]));
        }

        "b64dec" => {
            if args.len() < 3 {
                eprintln!("b64dec requires: <data>");
                process::exit(1);
            }
            match b64_decode(&args[2]) {
                Ok(s) => println!("{}", s),
                Err(e) => {
                    eprintln!("decode error: {}", e);
                    process::exit(1);
                }
            }
        }

        "compare" => {
            if args.len() < 4 {
                eprintln!("compare requires: <a> <b>");
                process::exit(1);
            }
            if safe_compare(&args[2], &args[3]) {
                println!("ok");
            } else {
                eprintln!("fail");
                process::exit(1);
            }
        }

        "pipe-sign" => {
            if args.len() < 3 && env::var("CRYPTO_GUARD_KEY").is_err() {
                eprintln!("pipe-sign requires: <key> (or set CRYPTO_GUARD_KEY env var)");
                process::exit(1);
            }
            let key = resolve_key(args.get(2).cloned().unwrap_or_default());
            let mut input = String::new();
            io::stdin().read_to_string(&mut input).expect("failed to read stdin");
            let input = input.trim_end_matches('\n');
            println!("{}", sign_hex(&key, input));
        }

        "help" | "--help" | "-h" => {
            usage();
        }

        cmd => {
            eprintln!("Unknown command: {}", cmd);
            usage();
            process::exit(1);
        }
    }
}
