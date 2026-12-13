#!/usr/bin/env python3
"""Static determinism guardrail scanner for deterministic Ruffle (`det-vm`, `core`, `web`).

Fails CI (exit 1) if banned non-deterministic APIs are introduced into deterministic
runtime code without an explicit `// det-allow: <reason>` justification.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

RUST_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("HashMap", re.compile(r"\b(?:std::collections::)?HashMap\b"), "Use BTreeMap or deterministic IndexMap instead of HashMap"),
    ("HashSet", re.compile(r"\b(?:std::collections::)?HashSet\b"), "Use BTreeSet instead of HashSet"),
    ("Instant::now", re.compile(r"\bInstant::now\s*\("), "Use virtual clock instead of Instant::now()"),
    ("SystemTime::now", re.compile(r"\bSystemTime::now\s*\("), "Use virtual clock instead of SystemTime::now()"),
    ("rand::thread_rng", re.compile(r"\brand::(?:thread_rng|rng|random)\b|\bOsRng\b|\bfrom_os_rng\b"), "Use seeded deterministic PRNG instead of OS RNG"),
    ("js_sys_clock_rng", re.compile(r"\bjs_sys::(?:Date|Math::random)\b"), "Do not read JS wall-clock or Math.random inside deterministic Rust"),
    ("std::env", re.compile(r"\bstd::env::(?:var|vars|var_os)\b"), "Host environment variables must not leak into deterministic VM"),
]

TS_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("Math.random", re.compile(r"\bMath\.random\s*\("), "Math.random() is forbidden in deterministic core"),
    ("Date.now", re.compile(r"\bDate\.now\s*\("), "Date.now() requires explicit `// det-allow:` if used for host-only metadata/pacing"),
    ("new Date", re.compile(r"\bnew\s+Date\s*\("), "new Date() requires explicit `// det-allow:` in deterministic core"),
    ("performance.now", re.compile(r"\bperformance\.now\s*\("), "performance.now() requires explicit `// det-allow:` (host rAF pacing only)"),
    ("crypto.getRandomValues", re.compile(r"\bcrypto\.(?:getRandomValues|randomUUID)\s*\("), "OS crypto randomness is forbidden in deterministic core"),
]


def strip_rust_test_module(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based line_no, text) excluding `#[cfg(test)] mod ... { ... }` blocks."""
    out: list[tuple[int, str]] = []
    in_test_mod = False
    pending_cfg_test = False
    brace_depth = 0
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not in_test_mod:
            if stripped.startswith("#[cfg(test)]"):
                pending_cfg_test = True
                continue
            if pending_cfg_test:
                if "mod " in stripped and "{" in stripped:
                    in_test_mod = True
                    brace_depth = line.count("{") - line.count("}")
                    pending_cfg_test = False
                    if brace_depth <= 0:
                        in_test_mod = False
                    continue
                elif stripped.startswith("#[") or stripped == "":
                    continue
                else:
                    # Single #[cfg(test)] item; skip until matching block closes if any
                    pending_cfg_test = False
            out.append((idx, line))
        else:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0:
                in_test_mod = False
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


def scan_file(path: pathlib.Path, rules: list[tuple[str, re.Pattern[str], str]], rust: bool) -> list[str]:
    text = path.read_text(encoding="utf-8")
    all_lines = text.splitlines()
    entries = strip_rust_test_module(all_lines) if rust else list(enumerate(all_lines, start=1))
    violations: list[str] = []
    in_block_comment = False
    for lineno, raw in entries:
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
                rel = path.relative_to(ROOT)
                violations.append(f"{rel}:{lineno}: [{name}] {msg}\n    {raw.strip()}")
    return violations


def main() -> int:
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
