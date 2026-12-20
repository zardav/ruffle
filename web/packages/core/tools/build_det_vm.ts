import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const corePkgDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(corePkgDir, "../../..");
const outDir = path.join(corePkgDir, "dist", "det-vm");

function run(cmd: string, args: string[], cwd: string): void {
    console.log(`> ${cmd} ${args.join(" ")}`);
    execFileSync(cmd, args, {
        cwd,
        stdio: "inherit",
        env: {
            ...process.env,
            RUSTFLAGS: [
                process.env["DET_VM_RUSTFLAGS"] ??
                    process.env["RUSTFLAGS"] ??
                    "",
                '--cfg getrandom_backend="custom"',
                // Match upstream ruffle_web fast WASM codegen (all deterministic,
                // IEEE-754 bit-exact features — no relaxed-simd).
                "-C target-feature=+bulk-memory,+simd128,+nontrapping-fptoint,+sign-ext",
            ]
                .filter((x) => x.length > 0)
                .join(" "),
        },
    });
}

function hasCommand(cmd: string): boolean {
    try {
        execFileSync(cmd, ["--version"], { stdio: "ignore" });
        return true;
    } catch {
        return false;
    }
}

const profile = process.env["DET_VM_PROFILE"] ?? "det-vm-wasm";
const cargoArgs = [
    "build",
    "--package",
    "ruffle_det_vm",
    "--target",
    "wasm32-unknown-unknown",
    "--profile",
    profile,
];

run("cargo", cargoArgs, repoRoot);

const targetProfileDir = profile === "dev" ? "debug" : profile;
const wasmInput = path.join(
    repoRoot,
    "target",
    "wasm32-unknown-unknown",
    targetProfileDir,
    "ruffle_det_vm.wasm",
);

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

run(
    "wasm-bindgen",
    [
        wasmInput,
        "--target",
        "web",
        "--out-dir",
        outDir,
        "--out-name",
        "ruffle_det_vm",
    ],
    repoRoot,
);

// Append a tiny reset hook so `DeterministicController` can reuse an imported
// ES module slot across reboots/seeks (spawning a fresh WebAssembly.Instance +
// clean linear memory each time) without leaking `?detInstance=N` module entries.
const outJs = path.join(outDir, "ruffle_det_vm.js");
const jsSource = readFileSync(outJs, "utf8");
const outWasm = path.join(outDir, "ruffle_det_vm_bg.wasm");
if (process.env["SKIP_WASM_OPT"] !== "1" && hasCommand("wasm-opt")) {
    // Use speed-oriented `-O3` (deterministic IEEE-754 optimizations only; no fast-math)
    // so hot AVM1/AVM2 interpreter and sync mixer loops match/beat upstream throughput.
    run(
        "wasm-opt",
        [
            "-O3",
            "--enable-bulk-memory",
            "--enable-nontrapping-float-to-int",
            "--enable-sign-ext",
            "--enable-simd",
            "-o",
            outWasm,
            outWasm,
        ],
        repoRoot,
    );
}

const wasmBytes = readFileSync(outWasm);

// 1. Strict WASM Import Allowlist & JS Glue Clock/Entropy Audit:
//    Turns any upstream host wall-clock, timezone, performance.now, Math.random, or
//    crypto.getRandomValues leak (direct or transitive) into a hard build error.
const wasmMod = new WebAssembly.Module(wasmBytes);
const wasmImports = WebAssembly.Module.imports(wasmMod);
const ALLOWED_IMPORT_MODULES = [
    /^\.\/ruffle_det_vm_bg\.js$/,
    /^\.\/snippets\/ruffle_det_vm-[0-9a-f]+\/inline0\.js$/,
];
const BANNED_IMPORT_NAME =
    /(?:performance|(?<![a-z])now(?![a-z])|getTime|getTimezoneOffset|Date|random|crypto|getRandomValues|Math)/i;
const ALLOWED_IMPORT_NAME =
    /^(?:det_has_trace_observer_js|det_has_fscommand_handler_js|__wbg_det_emit_trace_js_[0-9a-f]+|__wbg_det_emit_fscommand_js_[0-9a-f]+|__wbg_new_[0-9a-f]+|__wbg_stack_[0-9a-f]+|__wbg_error_[0-9a-f]+|__wbg_resolve_[0-9a-f]+|__wbg_then_[0-9a-f]+|__wbg_queueMicrotask_[0-9a-f]+|__wbg_static_accessor_(?:GLOBAL|GLOBAL_THIS|SELF|WINDOW)_[0-9a-f]+|__wbg___wbindgen_[a-zA-Z0-9_]+|__wbg__wbg_cb_unref_[0-9a-f]+|__wbindgen_[a-zA-Z0-9_]+)$/;

const forbiddenImports: string[] = [];
for (const imp of wasmImports) {
    const modOk = ALLOWED_IMPORT_MODULES.some((re) => re.test(imp.module));
    const nameOk =
        !BANNED_IMPORT_NAME.test(imp.name) && ALLOWED_IMPORT_NAME.test(imp.name);
    if (!modOk || !nameOk) {
        forbiddenImports.push(`${imp.module} :: ${imp.name} (${imp.kind})`);
    }
}
if (forbiddenImports.length > 0) {
    throw new Error(
        `Deterministic WASM import allowlist violation (${forbiddenImports.length} forbidden import(s))!\n` +
            forbiddenImports.map((x) => `  - ${x}`).join("\n") +
            `\nFull import table (${wasmImports.length}): ` +
            wasmImports.map((i) => `${i.module}:${i.name}`).join(", "),
    );
}
// Also audit the wasm-bindgen generated `__wbg_get_imports()` body so generic wrapper names
// like `__wbg_new_0_*` cannot smuggle `new Date()`, `performance.now()`, or `crypto.getRandomValues()`.
const importsFnMatch = jsSource.match(
    /function __wbg_get_imports\([^)]*\)\s*\{[\s\S]*?^\}/m,
);
if (importsFnMatch) {
    const glueBody = importsFnMatch[0];
    const BANNED_GLUE_PATTERNS: Array<[string, RegExp]> = [
        ["Date", /\bDate\b/],
        ["performance", /\bperformance\b/],
        ["getTimezoneOffset", /\bgetTimezoneOffset\b/],
        ["getTime", /\bgetTime\b/],
        ["Math.random", /\bMath\.random\b/],
        ["crypto.getRandomValues", /\bgetRandomValues\b/],
    ];
    const glueHits = BANNED_GLUE_PATTERNS.filter(([, re]) => re.test(glueBody)).map(
        ([label]) => label,
    );
    if (glueHits.length > 0) {
        throw new Error(
            `Deterministic WASM JS glue (__wbg_get_imports) contains forbidden host clock/entropy API(s): ${glueHits.join(", ")}`,
        );
    }
}
console.log(
    `Verified deterministic WASM import allowlist: ${wasmImports.length} clean imports, 0 clock/entropy shims.`,
);

const wasmSha256 = createHash("sha256").update(wasmBytes).digest("hex");
const computedWasmBuildId = `ruffle-det-vm-${wasmSha256.slice(0, 16)}`;

// 2. Validate wasm-bindgen generated module globals before injecting reset hook so
//    upstream wasm-bindgen codegen changes fail loudly instead of leaking state.
const hasWasmGlobal = /\blet\s+[^;]*\bwasm\b/.test(jsSource);
const hasWasmInstanceGlobal = /\blet\s+[^;]*\bwasmInstance\b/.test(jsSource);
const hasCachedDv = /\blet\s+cachedDataViewMemory0\b/.test(jsSource);
const hasCachedU8 = /\blet\s+cachedUint8ArrayMemory0\b/.test(jsSource);
if (!hasWasmGlobal) {
    throw new Error(
        "wasm-bindgen codegen changed: expected module-level `let ... wasm` declaration in ruffle_det_vm.js",
    );
}
const resetStmts = ["    wasm = undefined;"];
if (hasWasmInstanceGlobal) resetStmts.push("    wasmInstance = undefined;");
if (hasCachedDv) resetStmts.push("    cachedDataViewMemory0 = null;");
if (hasCachedU8) resetStmts.push("    cachedUint8ArrayMemory0 = null;");

let patchedJs = jsSource;
if (!patchedJs.includes("__ruffle_det_reset_instance")) {
    patchedJs += `\nexport function __ruffle_det_reset_instance() {\n${resetStmts.join("\n")}\n}\n`;
}
if (!patchedJs.includes("__ruffle_det_wasm_build_id")) {
    patchedJs += `\nexport const __ruffle_det_wasm_build_id = ${JSON.stringify(computedWasmBuildId)};\n`;
}
if (patchedJs !== jsSource) {
    writeFileSync(outJs, patchedJs);
}
let gitCommit = process.env["GITHUB_SHA"] ?? "unknown";
if (gitCommit === "unknown") {
    try {
        gitCommit = execFileSync("git", ["rev-parse", "--short", "HEAD"], {
            cwd: repoRoot,
            encoding: "utf8",
        }).trim();
    } catch {
        gitCommit = "unknown";
    }
}

const manifest = {
    wasmBuildId: `ruffle-det-vm-${wasmSha256.slice(0, 16)}`,
    wasmSha256,
    wasmBytes: wasmBytes.byteLength,
    ruffleCommit: gitCommit,
};
writeFileSync(
    path.join(outDir, "det-vm-manifest.json"),
    JSON.stringify(manifest, null, 2) + "\n",
);

console.log(
    `Built deterministic WASM VM: ${outWasm} (${(wasmBytes.byteLength / 1024).toFixed(1)} KB, id=${manifest.wasmBuildId})`,
);
