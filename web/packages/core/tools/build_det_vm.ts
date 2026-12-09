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

const profile = process.env["DET_VM_PROFILE"] ?? "release";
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
    run("wasm-opt", ["-Oz", "-o", outWasm, outWasm], repoRoot);
}

const wasmBytes = readFileSync(outWasm);
const wasmSha256 = createHash("sha256").update(wasmBytes).digest("hex");
const computedWasmBuildId = `ruffle-det-vm-${wasmSha256.slice(0, 16)}`;

let patchedJs = jsSource;
if (!patchedJs.includes("__ruffle_det_reset_instance")) {
    patchedJs +=
        "\nexport function __ruffle_det_reset_instance() {\n    wasm = undefined;\n}\n";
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
