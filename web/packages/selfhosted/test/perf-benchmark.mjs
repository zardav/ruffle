#!/usr/bin/env node
/**
 * Manual Head-to-Head Performance & Smoothness Benchmark CLI
 *
 * Benchmarks Upstream Ruffle vs Deterministic VM (`det-live`, `det-worker`, `det+rb`)
 * on any real SWF file inside real Playwright browser engine(s), measuring:
 *   - Effective visual FPS (rAF rate) & VM step FPS
 *   - rAF frame-time distribution (p50 / p95 / p99 / max)
 *   - Jank frame counts (>33.3ms and >50ms)
 *   - Cadence smoothness (zero-step / double-step ratios & max stall run)
 *   - Synchronous stepFrame(render:true), getLogicalStateHash(), getStateHash() latency
 *
 * Usage:
 *   node web/packages/selfhosted/test/perf-benchmark.mjs \
 *     --dist=web/packages/selfhosted/dist \
 *     --swf=/path/to/orbox-2.swf \
 *     --click=250,285@1500 \
 *     --seconds=4 \
 *     --browsers=chromium
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const repoRoot = path.resolve(__dirname, "../../../..");

function getArg(prefix, envKey, fallback) {
    const found = process.argv.find((a) => a.startsWith(prefix));
    if (found) {
        return found.slice(prefix.length);
    }
    if (envKey && process.env[envKey]) {
        return process.env[envKey];
    }
    return fallback;
}

function getAllArgs(prefix) {
    return process.argv
        .filter((a) => a.startsWith(prefix))
        .map((a) => a.slice(prefix.length));
}

function hasFlag(flag) {
    return process.argv.includes(flag);
}

const DIST_DIR = path.resolve(
    getArg("--dist=", "RUFFLE_DIST_DIR", path.resolve(__dirname, "../dist")),
);
const SWF_PATH = path.resolve(
    getArg(
        "--swf=",
        "RUFFLE_BENCH_SWF",
        path.join(repoRoot, "tests/tests/swfs/visual/heavy_tesselation/test.swf"),
    ),
);
const FIXED_FPS_RAW = getArg("--fps=", "RUFFLE_BENCH_FPS", "");
const FIXED_FPS = FIXED_FPS_RAW ? Number.parseFloat(FIXED_FPS_RAW) : null;
const MEASURE_SECONDS = Math.max(
    1,
    Number.parseFloat(getArg("--seconds=", "RUFFLE_BENCH_SECONDS", "4")) || 4,
);
const WARMUP_MS = Math.max(
    0,
    Number.parseInt(getArg("--warmup-ms=", "RUFFLE_BENCH_WARMUP_MS", "800"), 10) ||
        800,
);
const BROWSERS = getArg("--browsers=", "PLAYWRIGHT_BROWSERS", "chromium")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
const MODES = getArg(
    "--modes=",
    "RUFFLE_BENCH_MODES",
    "upstream,det-live,det-worker,det+rb",
)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
const JSON_OUT = getArg("--json=", "RUFFLE_BENCH_JSON", "");
const STRICT = !hasFlag("--no-strict");

// Parse `--click=x,y@ms` scripted clicks (stage coordinates relative to canvas)
const SCRIPTED_CLICKS = getAllArgs("--click=").map((spec) => {
    const m = /^(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)@(\d+)$/.exec(spec.trim());
    if (!m) {
        throw new Error(
            `Invalid --click spec "${spec}". Expected format: --click=x,y@delayMs (e.g. --click=250,285@1500)`,
        );
    }
    return {
        x: Number.parseFloat(m[1]),
        y: Number.parseFloat(m[2]),
        delayMs: Number.parseInt(m[3], 10),
    };
});

async function loadPlaywright() {
    const explicit = process.env.PLAYWRIGHT_MODULE;
    if (explicit) {
        const req = createRequire(import.meta.url);
        return req(explicit);
    }
    try {
        return await import("playwright");
    } catch {
        const req = createRequire(
            path.join(repoRoot, "web/packages/selfhosted/package.json"),
        );
        return req("playwright");
    }
}

const MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json; charset=utf-8",
    ".swf": "application/x-shockwave-flash",
    ".map": "application/json; charset=utf-8",
};

function startServer(distDir, swfPath) {
    const swfBytes = fs.readFileSync(swfPath);
    const server = http.createServer((req, res) => {
        const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
        const pathname = decodeURIComponent(reqUrl.pathname);

        if (pathname === "/" || pathname === "/index.html") {
            res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
            res.end(`<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Ruffle Det-VM Perf Benchmark</title>
  <style>
    html, body { margin: 0; padding: 0; background: #0b0f17; width: 100%; height: 100%; overflow: hidden; }
    #stage { width: 800px; height: 600px; position: relative; }
    ruffle-player { display: block; width: 100%; height: 100%; }
  </style>
  <script>
    window.RufflePlayer = window.RufflePlayer || {};
    window.RufflePlayer.config = { publicPath: "/ruffle/", polyfills: false };
  </script>
  <script src="/ruffle/ruffle.js"></script>
</head>
<body>
  <div id="stage"></div>
</body>
</html>`);
            return;
        }

        if (pathname === "/game.swf") {
            res.writeHead(200, {
                "Content-Type": "application/x-shockwave-flash",
                "Cache-Control": "no-store",
            });
            res.end(swfBytes);
            return;
        }

        if (pathname.startsWith("/ruffle/")) {
            const rel = pathname.slice("/ruffle/".length);
            const full = path.resolve(distDir, rel);
            if (!full.startsWith(distDir) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
                res.writeHead(404);
                res.end("Not found");
                return;
            }
            const ext = path.extname(full);
            res.writeHead(200, {
                "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
                "Cache-Control": "no-store",
            });
            fs.createReadStream(full).pipe(res);
            return;
        }

        res.writeHead(404);
        res.end("Not found");
    });

    return new Promise((resolve) => {
        server.listen(0, "127.0.0.1", () => {
            const addr = server.address();
            resolve({ server, baseUrl: `http://127.0.0.1:${addr.port}` });
        });
    });
}

async function runModeBenchmark(browser, baseUrl, mode) {
    const context = await browser.newContext({
        viewport: { width: 960, height: 720 },
    });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));

    await page.goto(baseUrl, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => Boolean(window.RufflePlayer?.newest));

    // Boot player in the requested mode
    const bootMs = await page.evaluate(
        async ({ modeName, fixedFps }) => {
            const t0 = performance.now();
            const stage = document.getElementById("stage");
            const player = window.RufflePlayer.newest().createPlayer();
            stage.appendChild(player);
            window.__benchPlayer = player;

            if (modeName === "upstream") {
                await player.load({
                    url: "/game.swf",
                    autoplay: "on",
                    unmuteOverlay: "hidden",
                });
            } else {
                const cfg = {
                    seed: 1337n,
                    startEpochMs: 1_700_000_000_000,
                    worker: modeName === "det-worker",
                    checkpointIntervalFrames: 300,
                    rollbackSnapshotInterval: 30,
                };
                if (typeof fixedFps === "number" && Number.isFinite(fixedFps) && fixedFps > 0) {
                    cfg.fixedFps = fixedFps;
                }
                player.configureDeterminism(cfg);
                await player.load({ url: "/game.swf" });
                if (modeName === "det+rb") {
                    player.enableRollbackBuffer(180, 30);
                }
                player.play();
            }
            return performance.now() - t0;
        },
        { modeName: mode, fixedFps: FIXED_FPS },
    );

    // Execute optional scripted clicks (e.g. clicking "START GAME" on Orbox 2)
    let elapsedClickMs = 0;
    for (const click of SCRIPTED_CLICKS) {
        const waitMs = Math.max(0, click.delayMs - elapsedClickMs);
        if (waitMs > 0) {
            await page.waitForTimeout(waitMs);
            elapsedClickMs += waitMs;
        }
        const box = await page.evaluate(() => {
            const player = window.__benchPlayer;
            const canvas = player?.shadowRoot?.querySelector("canvas");
            const el = canvas || player;
            const r = el.getBoundingClientRect();
            return {
                left: r.left,
                top: r.top,
                width: r.width,
                height: r.height,
                cw: canvas ? canvas.width : r.width,
                ch: canvas ? canvas.height : r.height,
            };
        });
        const scaleX = box.width / Math.max(1, box.cw);
        const scaleY = box.height / Math.max(1, box.ch);
        const cx = box.left + click.x * scaleX;
        const cy = box.top + click.y * scaleY;
        await page.mouse.move(cx, cy);
        await page.mouse.down();
        await page.waitForTimeout(60);
        await page.mouse.up();
        elapsedClickMs += 60;
    }

    if (WARMUP_MS > 0) {
        await page.waitForTimeout(WARMUP_MS);
    }

    // Measure live rAF smoothness & VM cadence
    const live = await page.evaluate(
        async ({ durationMs, isDet }) => {
            const player = window.__benchPlayer;
            const rafDeltas = [];
            const vmStepsPerRaf = [];
            const logicalHashTimes = [];
            const ramHashTimes = [];

            let prevTime = 0;
            let prevVmFrame = isDet ? player.getFrameIndex() : 0;
            const startTime = performance.now();

            await new Promise((resolve) => {
                function tick(now) {
                    if (prevTime > 0) {
                        rafDeltas.push(now - prevTime);
                        if (isDet) {
                            const cur = player.getFrameIndex();
                            vmStepsPerRaf.push(Math.max(0, cur - prevVmFrame));
                            prevVmFrame = cur;
                        }
                    }
                    prevTime = now;
                    if (now - startTime >= durationMs) {
                        resolve();
                    } else {
                        requestAnimationFrame(tick);
                    }
                }
                requestAnimationFrame(tick);
            });

            const elapsedMs = performance.now() - startTime;
            const sorted = [...rafDeltas].sort((a, b) => a - b);
            const pct = (arr, p) => {
                if (arr.length === 0) return 0;
                const idx = Math.min(arr.length - 1, Math.floor(arr.length * p));
                return arr[idx];
            };

            let syncStepP50 = 0;
            let syncStepP95 = 0;
            let syncStepMax = 0;
            if (isDet) {
                player.pause();
                for (let i = 0; i < 10; i++) {
                    const t0 = performance.now();
                    player.getLogicalStateHash();
                    logicalHashTimes.push(performance.now() - t0);
                }
                for (let i = 0; i < 5; i++) {
                    const t0 = performance.now();
                    player.getStateHash();
                    ramHashTimes.push(performance.now() - t0);
                }
                // Measure synchronous single-frame step+render latency on non-worker modes
                if (typeof player.stepFrame === "function") {
                    const stepTimes = [];
                    try {
                        for (let i = 0; i < 30; i++) {
                            const t0 = performance.now();
                            player.stepFrame([], { render: true, playAudio: false });
                            stepTimes.push(performance.now() - t0);
                        }
                        stepTimes.sort((a, b) => a - b);
                        syncStepP50 = pct(stepTimes, 0.5);
                        syncStepP95 = pct(stepTimes, 0.95);
                        syncStepMax = stepTimes[stepTimes.length - 1] || 0;
                    } catch {
                        // worker mode forbids sync stepFrame; measure stepFrameAsync instead
                        for (let i = 0; i < 20; i++) {
                            const t0 = performance.now();
                            await player.stepFrameAsync([], { render: true, playAudio: false });
                            stepTimes.push(performance.now() - t0);
                        }
                        stepTimes.sort((a, b) => a - b);
                        syncStepP50 = pct(stepTimes, 0.5);
                        syncStepP95 = pct(stepTimes, 0.95);
                        syncStepMax = stepTimes[stepTimes.length - 1] || 0;
                    }
                }
            }

            let zeroSteps = 0;
            let doubleSteps = 0;
            let maxZeroRun = 0;
            let curZeroRun = 0;
            let totalVmSteps = 0;
            for (const s of vmStepsPerRaf) {
                totalVmSteps += s;
                if (s === 0) {
                    zeroSteps++;
                    curZeroRun++;
                    if (curZeroRun > maxZeroRun) maxZeroRun = curZeroRun;
                } else {
                    curZeroRun = 0;
                    if (s >= 2) doubleSteps++;
                }
            }

            logicalHashTimes.sort((a, b) => a - b);
            ramHashTimes.sort((a, b) => a - b);

            return {
                rafCount: rafDeltas.length,
                rafFps: (rafDeltas.length / Math.max(1, elapsedMs)) * 1000,
                vmFps: isDet ? (totalVmSteps / Math.max(1, elapsedMs)) * 1000 : null,
                p50: pct(sorted, 0.5),
                p95: pct(sorted, 0.95),
                p99: pct(sorted, 0.99),
                max: sorted[sorted.length - 1] || 0,
                jank33: rafDeltas.filter((d) => d > 33.3).length,
                jank50: rafDeltas.filter((d) => d > 50).length,
                doubleRatio: vmStepsPerRaf.length > 0 ? doubleSteps / vmStepsPerRaf.length : 0,
                maxZeroRun,
                logicalHashP95: pct(logicalHashTimes, 0.95),
                ramHashP95: pct(ramHashTimes, 0.95),
                syncStepP50,
                syncStepP95,
                syncStepMax,
            };
        },
        { durationMs: MEASURE_SECONDS * 1000, isDet: mode !== "upstream" },
    );

    await context.close();
    return { mode, bootMs, errors, ...live };
}

function fmt(n, digits = 2) {
    return typeof n === "number" && Number.isFinite(n) ? n.toFixed(digits) : "—";
}

async function main() {
    if (!fs.existsSync(DIST_DIR)) {
        throw new Error(`Dist directory not found: ${DIST_DIR}`);
    }
    if (!fs.existsSync(SWF_PATH)) {
        throw new Error(`SWF file not found: ${SWF_PATH}`);
    }

    const playwright = await loadPlaywright();
    const { server, baseUrl } = await startServer(DIST_DIR, SWF_PATH);
    const report = {
        swf: SWF_PATH,
        fixedFps: FIXED_FPS,
        measureSeconds: MEASURE_SECONDS,
        browsers: {},
        failures: [],
    };

    try {
        console.log(
            `\n=== Ruffle Det-VM Head-to-Head Benchmark ===\n` +
                `SWF:      ${SWF_PATH}\n` +
                `Dist:     ${DIST_DIR}\n` +
                `FPS:      ${FIXED_FPS ?? "native"} | Window: ${MEASURE_SECONDS}s (warmup ${WARMUP_MS}ms)\n` +
                `Browsers: ${BROWSERS.join(", ")} | Modes: ${MODES.join(", ")}\n`,
        );

        for (const browserName of BROWSERS) {
            const launcher = playwright[browserName];
            if (!launcher) {
                throw new Error(`Unknown Playwright browser: ${browserName}`);
            }
            const browser = await launcher.launch({ headless: true });
            const results = {};
            try {
                for (const mode of MODES) {
                    results[mode] = await runModeBenchmark(browser, baseUrl, mode);
                }
            } finally {
                await browser.close();
            }

            report.browsers[browserName] = results;

            console.log(`--- Browser: ${browserName} ---`);
            console.log(
                "Mode        | Boot ms | rAF FPS | VM FPS | p50 ms | p95 ms | max ms | >33ms | >50ms | Step p50 | 2xRatio | Max0Run",
            );
            console.log(
                "------------+---------+---------+--------+--------+--------+--------+-------+-------+----------+---------+--------",
            );
            for (const mode of MODES) {
                const r = results[mode];
                console.log(
                    `${mode.padEnd(11)} | ${fmt(r.bootMs, 0).padStart(7)} | ${fmt(r.rafFps, 1).padStart(7)} | ${fmt(r.vmFps, 1).padStart(6)} | ${fmt(r.p50, 2).padStart(6)} | ${fmt(r.p95, 2).padStart(6)} | ${fmt(r.max, 1).padStart(6)} | ${String(r.jank33).padStart(5)} | ${String(r.jank50).padStart(5)} | ${fmt(r.syncStepP50, 2).padStart(8)} | ${fmt(r.doubleRatio, 3).padStart(7)} | ${String(r.maxZeroRun).padStart(7)}`,
                );
                if (r.errors.length > 0) {
                    report.failures.push(`${browserName}/${mode}: page errors: ${r.errors.join("; ")}`);
                }
            }

            const up = results["upstream"];
            if (STRICT && up) {
                const gates = [
                    { mode: "det-live", minRatio: 0.8, p95Cap: Math.max(up.p95 * 1.6 + 10, 34) },
                    { mode: "det-worker", minRatio: 0.85, p95Cap: Math.max(up.p95 * 1.5 + 8, 30) },
                    { mode: "det+rb", minRatio: 0.75, p95Cap: Math.max(up.p95 * 1.8 + 12, 40) },
                ];
                for (const g of gates) {
                    const r = results[g.mode];
                    if (!r) continue;
                    const ratio = r.rafFps / Math.max(1, up.rafFps);
                    if (ratio < g.minRatio) {
                        report.failures.push(
                            `${browserName}/${g.mode}: rAF FPS ${fmt(r.rafFps, 1)} is ${fmt(ratio * 100, 1)}% of upstream ${fmt(up.rafFps, 1)} (min ${g.minRatio * 100}%)`,
                        );
                    }
                    if (r.p95 > g.p95Cap) {
                        report.failures.push(
                            `${browserName}/${g.mode}: p95 rAF delta ${fmt(r.p95, 2)}ms exceeds cap ${fmt(g.p95Cap, 2)}ms`,
                        );
                    }
                    if (r.logicalHashP95 > 2.0) {
                        report.failures.push(
                            `${browserName}/${g.mode}: getLogicalStateHash p95 ${fmt(r.logicalHashP95, 2)}ms > 2.0ms`,
                        );
                    }
                    if (r.ramHashP95 > 25.0) {
                        report.failures.push(
                            `${browserName}/${g.mode}: getStateHash p95 ${fmt(r.ramHashP95, 2)}ms > 25.0ms`,
                        );
                    }
                }
            }
            console.log("");
        }

        if (JSON_OUT) {
            fs.writeFileSync(JSON_OUT, JSON.stringify(report, null, 2));
            console.log(`Wrote JSON benchmark report to ${JSON_OUT}`);
        }

        if (report.failures.length > 0) {
            console.error("STRICT PERFORMANCE GATES FAILED:");
            for (const f of report.failures) {
                console.error(`  - ${f}`);
            }
            process.exitCode = 1;
        } else {
            console.log("ALL STRICT PERFORMANCE GATES PASSED.");
        }
    } finally {
        server.close();
    }
}

main().catch((err) => {
    console.error(err);
    process.exit(1);
});
