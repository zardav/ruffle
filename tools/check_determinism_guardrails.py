#!/usr/bin/env python3
"""Static determinism guardrails for Ruffle deterministic VM & Web controller.

Fails CI if banned non-deterministic APIs (HashMap/HashSet, Instant::now,
SystemTime, chrono::Utc/Local::now, web_time::Instant/SystemTime, OS RNG,
getrandom/fastrand/ahash, js_sys Date/Math.random, std::env, Math.random,
crypto.getRandomValues) are introduced into deterministic production code
without an explicit `// det-allow: <reason>` annotation.

With `--diff-core <base-ref>`, additionally scans newly added production lines
in `core/src/` (e.g. from upstream Ruffle merges or PRs) for all banned
nondeterministic APIs plus platform-specific `target_family`/`target_os`/
`target_arch`/`target_pointer_width`/`target_endian` cfgs.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

RUST_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("HashMap", re.compile(r"\b(?:std::collections::)?HashMap\b"), "Use BTreeMap or deterministic IndexMap instead of HashMap"),
    ("HashSet", re.compile(r"\b(?:std::collections::)?HashSet\b"), "Use BTreeSet instead of HashSet"),
    ("Instant::now", re.compile(r"\bInstant::now\s*\("), "Use virtual clock instead of Instant::now()"),
    ("SystemTime", re.compile(r"\b(?:std::time::)?SystemTime\b"), "Use virtual clock instead of SystemTime"),
    ("chrono_clock", re.compile(r"\bchrono::(?:Utc|Local)::now\s*\("), "Use virtual clock instead of chrono::Utc/Local::now()"),
    ("web_time", re.compile(r"\bweb_time::(?:Instant|SystemTime)\b"), "Use virtual clock instead of web_time::Instant/SystemTime"),
    ("rand_os_rng", re.compile(r"\brand::(?:thread_rng|rng|random)\b|\bOsRng\b|\bfrom_os_rng\b"), "Use seeded deterministic PRNG instead of OS RNG"),
    ("getrandom_fastrand_ahash", re.compile(r"\b(?:getrandom|fastrand|ahash)::"), "Do not use OS-seeded RNG or randomized hashing (getrandom/fastrand/ahash)"),
    ("js_sys_clock_rng", re.compile(r"\bjs_sys::(?:Date|Math::random)\b"), "Do not read JS wall-clock or Math.random inside deterministic Rust"),
    ("std::env", re.compile(r"\bstd::env::(?:var|vars|var_os)\b"), "Host environment variables must not leak into deterministic VM"),
]

DIFF_CRATE_PREFIXES: tuple[str, ...] = (
    "core/src/",
    "core/common/",
    "render/",
    "swf/",
    "wstr/",
    "flv/",
    "video/",
)

CORE_DIFF_EXTRA_RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "platform_cfg",
        re.compile(
            r"\btarget_(?:family|os|arch|pointer_width|endian|vendor)\b"
            r"|\bcfg!?\s*\([^)]*\b(?:windows|unix|macos|ios|android|linux)\b"
            r"|^\s*(?:windows|unix|macos|ios|android|linux)\s*(?:,|\))"
        ),
        "Platform-specific cfg in linked crate risks Native-vs-WASM divergence (audit & annotate with `// det-allow:` if safe)",
    ),
    (
        "cpu_feature_detect",
        re.compile(r"\bis_(?:x86|aarch64|arm|riscv|powerpc|mips)_feature_detected!\s*\("),
        "Runtime CPU feature detection risks cross-CPU divergence (use scalar deterministic path or annotate with `// det-allow:`)",
    ),
    (
        "raw_ptr_hash",
        re.compile(r"\b(?:Gc|Rc|Arc)::as_ptr\s*\("),
        "Raw pointer access (`as_ptr`) must not leak into hashing or ordering (audit & annotate with `// det-allow:` if identity-only)",
    ),
    (
        "global_mutable_state",
        re.compile(
            r"\bstatic\s+[A-Z0-9_]+\s*:[^=]*\bAtomic(?:Bool|I8|I16|I32|I64|Isize|U8|U16|U32|U64|Usize|Ptr)\b"
            r"|\bthread_local!\s*\{"
            r"|\b(?:LazyLock|OnceLock)\s*::"
        ),
        "Process-global/thread-local mutable state can leak across VM instances (route via VirtualClock or annotate with `// det-allow:`)",
    ),
    (
        "hashbrown_map",
        re.compile(r"\bhashbrown::(?:HashMap|HashSet|HashTable|raw::RawTable)\b"),
        "hashbrown HashMap/HashSet uses randomized hashing by default (use BTreeMap/IndexMap or annotate with `// det-allow:`)",
    ),
]

TS_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("Math.random", re.compile(r"\bMath\.random\s*\("), "Math.random() is forbidden in deterministic core"),
    ("Date.now", re.compile(r"\bDate\.now\s*\("), "Date.now() requires explicit `// det-allow:` if used for host-only metadata/pacing"),
    ("new Date", re.compile(r"\bnew\s+Date\s*\("), "new Date() requires explicit `// det-allow:` in deterministic core"),
    ("performance.now", re.compile(r"\bperformance\.now\s*\("), "performance.now() requires explicit `// det-allow:` (host rAF pacing only)"),
    ("crypto.getRandomValues", re.compile(r"\bcrypto\.(?:getRandomValues|randomUUID)\s*\("), "OS crypto randomness is forbidden in deterministic core"),
]

CFG_TEST_RE = re.compile(r"^#\[\s*cfg\s*\(\s*test\s*\)\s*\]")


class RustLexerState:
    """Minimal stateful Rust lexer to count `{` / `}` and strip comments accurately."""

    def __init__(self) -> None:
        self.block_comment_depth: int = 0
        self.in_string: bool = False
        self.raw_string_hashes: int | None = None

    def analyze_line(self, line: str) -> tuple[int, str]:
        """Returns `(brace_delta, code_without_comments)` for `line`."""
        delta = 0
        out: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if self.block_comment_depth > 0:
                if line.startswith("/*", i):
                    self.block_comment_depth += 1
                    out.append("  ")
                    i += 2
                elif line.startswith("*/", i):
                    self.block_comment_depth -= 1
                    out.append("  ")
                    i += 2
                else:
                    out.append(" ")
                    i += 1
                continue
            if self.raw_string_hashes is not None:
                if line[i] == '"':
                    end_hashes = 0
                    j = i + 1
                    while j < n and line[j] == "#" and end_hashes < self.raw_string_hashes:
                        end_hashes += 1
                        j += 1
                    if end_hashes == self.raw_string_hashes:
                        self.raw_string_hashes = None
                        out.append(line[i:j])
                        i = j
                        continue
                out.append(line[i])
                i += 1
                continue
            if self.in_string:
                if line[i] == "\\" and i + 1 < n:
                    out.append(line[i : i + 2])
                    i += 2
                    continue
                if line[i] == '"':
                    self.in_string = False
                out.append(line[i])
                i += 1
                continue

            # Normal code state
            if line.startswith("//", i):
                break
            if line.startswith("/*", i):
                self.block_comment_depth += 1
                out.append("  ")
                i += 2
                continue
            # Raw string literal: r"...", r#"..."#, br#"..."#
            if line[i] in ("r", "b"):
                start = i + 1 if line[i] == "r" else (i + 2 if line.startswith("br", i) else -1)
                if start != -1 and start < n:
                    j = start
                    while j < n and line[j] == "#":
                        j += 1
                    if j < n and line[j] == '"':
                        # Ensure `r` is not part of an identifier
                        if i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_"):
                            self.raw_string_hashes = j - start
                            out.append(line[i : j + 1])
                            i = j + 1
                            continue
            if line[i] == '"':
                self.in_string = True
                out.append('"')
                i += 1
                continue
            # Char literal (distinguished from lifetime `'a`)
            if line[i] == "'" and i + 1 < n:
                if line[i + 1] == "\\":
                    end_q = line.find("'", i + 3)
                    if end_q != -1 and end_q - i <= 12:
                        out.append(line[i : end_q + 1])
                        i = end_q + 1
                        continue
                elif i + 2 < n and line[i + 2] == "'":
                    out.append(line[i : i + 3])
                    i += 3
                    continue
            ch = line[i]
            if ch == "{":
                delta += 1
            elif ch == "}":
                delta -= 1
            out.append(ch)
            i += 1
        return delta, "".join(out)


def strip_rust_test_module(lines: list[str]) -> list[tuple[int, str]]:
    """Return `(1-based line_no, code_without_comments)` excluding `#[cfg(test)]` items
    (`mod ... { ... }`, standalone `fn ... { ... }`, `impl`/`struct`/`enum`, `use ...;`).
    """
    out: list[tuple[int, str]] = []
    lexer = RustLexerState()
    in_test_block = False
    pending_cfg_test = False
    brace_depth = 0

    for idx, line in enumerate(lines, start=1):
        delta, code = lexer.analyze_line(line)
        stripped = code.strip()

        if in_test_block:
            brace_depth += delta
            if brace_depth <= 0:
                in_test_block = False
            continue

        if not pending_cfg_test:
            m = CFG_TEST_RE.match(stripped)
            if m:
                rest = stripped[m.end() :].strip()
                if not rest:
                    pending_cfg_test = True
                    continue
                # Same-line `#[cfg(test)] fn foo() { ... }` or `#[cfg(test)] use ...;`
                if delta > 0:
                    in_test_block = True
                    brace_depth = delta
                elif "{" in rest and delta == 0:
                    # Single-line braced test item opened and closed on the same line
                    pass
                elif ";" in rest:
                    # Single-line statement item (`use`, `mod foo;`, `const`)
                    pass
                else:
                    pending_cfg_test = True
                continue
            out.append((idx, code))
            continue

        # pending_cfg_test == True: waiting for the item attached to #[cfg(test)] to finish
        if not stripped or stripped.startswith("#["):
            continue
        if delta > 0:
            in_test_block = True
            brace_depth = delta
            pending_cfg_test = False
        elif "{" in stripped and delta == 0:
            # Single-line braced item (e.g. `fn helper() { ... }`)
            pending_cfg_test = False
        elif ";" in stripped:
            # Statement item (e.g. `mod tests;`, `use ...;`, `const ...;`)
            pending_cfg_test = False
        # Otherwise: multi-line signature before `{` or `;` — stay in pending_cfg_test
    return out


def strip_comment(line: str) -> str:
    # Remove single-line // comments (avoiding string literals with :// like file://)
    idx = line.find("//")
    while idx != -1:
        if idx > 0 and line[idx - 1] == ":":
            idx = line.find("//", idx + 2)
            continue
        return line[:idx]
    return line


def has_allow(lines: list[str], lineno: int) -> bool:
    cur = lines[lineno - 1]
    prev = lines[lineno - 2] if lineno >= 2 else ""
    return ("det-allow:" in cur) or ("det-allow:" in prev)


def scan_text(rel_label: str, text: str, rules: list[tuple[str, re.Pattern[str], str]], rust: bool) -> list[str]:
    all_lines = text.splitlines()
    violations: list[str] = []
    if rust:
        entries = strip_rust_test_module(all_lines)
        for lineno, code in entries:
            if not code.strip():
                continue
            raw = all_lines[lineno - 1]
            for name, pat, msg in rules:
                if pat.search(code) and not has_allow(all_lines, lineno):
                    violations.append(f"{rel_label}:{lineno}: [{name}] {msg}\n    {raw.strip()}")
        return violations

    in_block_comment = False
    for lineno, raw in enumerate(all_lines, start=1):
        line = raw
        if in_block_comment:
            end = line.find("*/")
            if end == -1:
                continue
            line = line[end + 2 :]
            in_block_comment = False
        while "/*" in line:
            start = line.find("/*")
            end = line.find("*/", start + 2)
            if end == -1:
                line = line[:start]
                in_block_comment = True
                break
            line = line[:start] + line[end + 2 :]
        code = strip_comment(line)
        if not code.strip():
            continue
        for name, pat, msg in rules:
            if pat.search(code) and not has_allow(all_lines, lineno):
                violations.append(f"{rel_label}:{lineno}: [{name}] {msg}\n    {raw.strip()}")
    return violations


def scan_file(path: pathlib.Path, rules: list[tuple[str, re.Pattern[str], str]], rust: bool) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return scan_text(str(path.relative_to(ROOT)), text, rules, rust=rust)


def scan_core_diff_text(
    diff_text: str,
    file_texts: dict[str, str] | None = None,
) -> list[str]:
    """Scans newly added production lines in `core/src/` from a unified-0 git diff."""
    rules = RUST_RULES + CORE_DIFF_EXTRA_RULES
    violations: list[str] = []
    current_file: str | None = None
    cur_line = 0
    prod_code_cache: dict[str, dict[int, str] | None] = {}
    all_lines_cache: dict[str, list[str] | None] = {}
    fallback_lexers: dict[str, RustLexerState] = {}

    def load_file_info(rel_path: str) -> tuple[dict[int, str] | None, list[str] | None]:
        if rel_path in prod_code_cache:
            return prod_code_cache[rel_path], all_lines_cache[rel_path]
        text: str | None = None
        if file_texts is not None and rel_path in file_texts:
            text = file_texts[rel_path]
        elif file_texts is None:
            full = ROOT / rel_path
            if full.is_file():
                text = full.read_text(encoding="utf-8", errors="replace")
        if text is None:
            prod_code_cache[rel_path] = None
            all_lines_cache[rel_path] = None
            return None, None
        lines = text.splitlines()
        prod_map = {ln: code for ln, code in strip_rust_test_module(lines)}
        prod_code_cache[rel_path] = prod_map
        all_lines_cache[rel_path] = lines
        return prod_map, lines

    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            rel = raw[6:].strip()
            if rel.startswith(DIFF_CRATE_PREFIXES) and rel.endswith(".rs") and "/tests/" not in rel and not rel.endswith("_test.rs"):
                current_file = rel
                fallback_lexers[rel] = RustLexerState()
            else:
                current_file = None
            continue
        if current_file is None:
            continue
        m = hunk_re.match(raw)
        if m:
            cur_line = int(m.group(1))
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            added = raw[1:]
            lineno = cur_line
            cur_line += 1
            prod_map, all_lines = load_file_info(current_file)
            if prod_map is not None:
                if lineno not in prod_map:
                    continue
                code = prod_map[lineno]
            else:
                _, code = fallback_lexers[current_file].analyze_line(added)
            if not code.strip():
                continue
            allowed = "det-allow:" in added or (
                all_lines is not None and has_allow(all_lines, lineno)
            )
            if allowed:
                continue
            for name, pat, msg in rules:
                if pat.search(code):
                    violations.append(
                        f"{current_file}:{lineno}: [{name}] {msg}\n    {added.strip()}"
                    )
        elif raw.startswith(" "):
            cur_line += 1
    return violations


def run_diff_core(base_ref: str) -> int:
    paths = list(DIFF_CRATE_PREFIXES)
    cmd = ["git", "-C", str(ROOT), "diff", "--unified=0", f"{base_ref}...HEAD", "--", *paths]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Fallback to two-dot diff when shallow clones lack a merge-base
        cmd2 = ["git", "-C", str(ROOT), "diff", "--unified=0", base_ref, "HEAD", "--", *paths]
        proc = subprocess.run(cmd2, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"git diff failed for base ref {base_ref!r}: {proc.stderr}", file=sys.stderr)
            return 2
    violations = scan_core_diff_text(proc.stdout)
    print(f"Upstream linked-crates diff guardrail ({base_ref}..HEAD): {len(violations)} violation(s).")
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


def run_self_test() -> None:
    sample = """
#[cfg(test)]
mod tests {
    fn helper() {
        let _a = "}}}}}";
        let _b = '}';
        let _c = r#"}}}}"#;
        let _m: std::collections::HashMap<u32, u32> = Default::default();
    }
}

#[cfg(test)]
fn standalone_test_helper(
    _x: u32,
) {
    let _t = Instant::now();
    let _m: HashMap<u32, u32> = Default::default();
}

#[cfg(test)]
use std::collections::HashMap;

/*
 * Block comment mentioning HashMap, Instant::now(), and chrono::Utc::now()
 */
pub fn prod_bad() {
    let _t1 = chrono::Utc::now();
    let _t2 = web_time::Instant::now();
    let _t3 = std::time::SystemTime::UNIX_EPOCH;
    let _r1 = getrandom::fill(&mut []);
    let _r2 = fastrand::u32(..);
    let _h1 = ahash::AHashMap::new();
}
"""
    hits = scan_text("sample.rs", sample, RUST_RULES, rust=True)
    assert len(hits) == 7, f"Expected 7 violations in self-test, got {len(hits)}: {hits}"

    sample_file = """/*
 * Leading block comment:
 * HashMap::new()
 * Instant::now()
 * target_arch = "wasm32"
 */
#[cfg(test)]
fn test_only_helper() {
    let _t = Instant::now();
}
#[cfg(all(
    target_family = "wasm",
    feature = "foo"
))]
pub fn wasm_only() {}
#[cfg(target_pointer_width = "32")]
pub fn ptr32() {}
#[cfg(windows)]
pub fn win_only() {}
#[cfg(target_vendor = "apple")]
pub fn apple_only() {}
static GLOBAL_COUNTER: AtomicU32 = AtomicU32::new(1);
pub fn ok_prod() {
    let _t = Instant::now();
    let _avx = is_x86_feature_detected!("avx2");
    let _ptr = Gc::as_ptr(x);
    let _hb = hashbrown::HashTable::<u32>::new();
    let _allowed = Instant::now(); // det-allow: non-deterministic host path only
}
"""
    sample_diff = """+++ b/render/src/example.rs
@@ -1,0 +1,29 @@
+/*
+ * Leading block comment:
+ * HashMap::new()
+ * Instant::now()
+ * target_arch = "wasm32"
+ */
+#[cfg(test)]
+fn test_only_helper() {
+    let _t = Instant::now();
+}
+#[cfg(all(
+    target_family = "wasm",
+    feature = "foo"
+))]
+pub fn wasm_only() {}
+#[cfg(target_pointer_width = "32")]
+pub fn ptr32() {}
+#[cfg(windows)]
+pub fn win_only() {}
+#[cfg(target_vendor = "apple")]
+pub fn apple_only() {}
+static GLOBAL_COUNTER: AtomicU32 = AtomicU32::new(1);
+pub fn ok_prod() {
+    let _t = Instant::now();
+    let _avx = is_x86_feature_detected!("avx2");
+    let _ptr = Gc::as_ptr(x);
+    let _hb = hashbrown::HashTable::<u32>::new();
+    let _allowed = Instant::now(); // det-allow: non-deterministic host path only
+}
-let _old = HashMap::new();
"""
    diff_hits = scan_core_diff_text(
        sample_diff,
        file_texts={"render/src/example.rs": sample_file},
    )
    assert len(diff_hits) == 9, f"Expected 9 diff-core violations, got {len(diff_hits)}: {diff_hits}"
    print("Guardrail self-test passed (7/7 full-scan + 9/9 linked-crate diff detections, 0 false positives).")


def main() -> int:
    if "--self-test" in sys.argv:
        run_self_test()
        return 0
    if "--diff-core" in sys.argv:
        idx = sys.argv.index("--diff-core")
        if idx + 1 >= len(sys.argv):
            print("Usage: check_determinism_guardrails.py --diff-core <base-ref>", file=sys.stderr)
            return 2
        return run_diff_core(sys.argv[idx + 1])

    violations: list[str] = []

    rust_files = sorted((ROOT / "det-vm" / "src").rglob("*.rs"))
    det_rs = ROOT / "core" / "src" / "determinism.rs"
    if det_rs.exists():
        rust_files.append(det_rs)

    for f in rust_files:
        violations.extend(scan_file(f, RUST_RULES, rust=True))

    ts_dir = ROOT / "web" / "packages" / "core" / "src" / "deterministic"
    ts_files = sorted(ts_dir.rglob("*.ts"))
    for f in ts_files:
        violations.extend(scan_file(f, TS_RULES, rust=False))

    print(
        f"Determinism guardrail scan checked {len(rust_files)} Rust files and {len(ts_files)} TypeScript files: "
        f"{len(violations)} violation(s)."
    )
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
