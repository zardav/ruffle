#!/usr/bin/env node
/**
 * Real Multi-Browser & Cross-Session Playwright E2E Test Suite
 * for the drop-in self-hosted Deterministic Ruffle Web bundle (`ruffle.js` + `det-vm/`).
 *
 * Verifies across independent browser engines (Chromium, Firefox, WebKit) and
 * completely terminated/separate browser sessions:
 *   1. Drop-in `<script src="/ruffle/ruffle.js">` auto-resolves `det-vm/` from nested paths
 *      and mounts a visible Shadow DOM `<canvas>` (550x400) with real rendered pixels.
 *   2. Cross-session `saveStateDelta()` -> `loadStateDelta()` (`fast-delta`, <1 MB) parity.
 *   3. Bidirectional cross-browser `saveStateDelta()` transfer (Chromium <-> Firefox <-> WebKit)
 *      with 100% bit-for-bit identical raw WASM RAM (`getStateHash`) & `getLogicalStateHash`,
 *      continuing deterministically for +60/+40 frames post-restore.
 *   4. Cross-browser replay transfer (`exportReplay()` <10 KB/min -> `loadReplay()` + `seekReplay()`
 *      + `takeOverReplay()`) including real DOM `page.mouse` & `page.keyboard` input capture.
 *   5. Cross-version save-state survival (tampered `wasm_build_id` -> Layer-1 recipe recovery).
 *   6. Cross-browser `rollbackAndResimulate()` bit-for-bit raw WASM RAM match vs clean reference.
 *   7. Normal non-deterministic `<ruffle-player>` regression check in every browser engine.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { strict as assert } from "node:assert";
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

const DIST_DIR = path.resolve(
    getArg(
        "--dist=",
        "RUFFLE_DIST_DIR",
        path.resolve(__dirname, "../dist"),
    ),
);
const SWF_ROOT = path.resolve(
    getArg(
        "--swfs=",
        "RUFFLE_SWF_ROOT",
        path.join(repoRoot, "tests/tests/swfs"),
    ),
);
const BROWSERS = getArg(
    "--browsers=",
    "PLAYWRIGHT_BROWSERS",
    "chromium,firefox,webkit",
)
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
const CORPUS_DIR_RAW = getArg("--corpus=", "RUFFLE_CORPUS_DIR", "");
const CORPUS_DIR = CORPUS_DIR_RAW ? path.resolve(CORPUS_DIR_RAW) : "";
const SOAK_FRAMES = Math.max(
    10,
    Number.parseInt(getArg("--soak-frames=", "RUFFLE_SOAK_FRAMES", "180"), 10) ||
        180,
);
const COMPARE_NATIVE_HASHES = getArg(
    "--compare-native-hashes=",
    "COMPARE_NATIVE_HASHES",
    "",
);
const EXPORT_WASM_HASHES = getArg(
    "--export-wasm-hashes=",
    "EXPORT_WASM_HASHES",
    "",
);
const CHAOS_FRAMES = Math.max(
    0,
    Number.parseInt(getArg("--chaos-frames=", "RUFFLE_CHAOS_FRAMES", "300"), 10) || 0,
);

async function loadPlaywright() {
    const explicit = process.env.PLAYWRIGHT_MODULE;
    if (explicit) {
        const req = createRequire(import.meta.url);
        return req(explicit);
    }
    for (const modName of ["playwright-core", "playwright"]) {
        try {
            return await import(modName);
        } catch {
            // try next
        }
    }
    throw new Error(
        "Could not import playwright-core or playwright. Install playwright-core or set PLAYWRIGHT_MODULE.",
    );
}

const playwright = await loadPlaywright();

if (!fs.existsSync(path.join(DIST_DIR, "ruffle.js"))) {
    throw new Error(`Missing ruffle.js in DIST_DIR: ${DIST_DIR}`);
}
if (!fs.existsSync(path.join(DIST_DIR, "det-vm", "ruffle_det_vm_bg.wasm"))) {
    throw new Error(`Missing det-vm/ruffle_det_vm_bg.wasm in DIST_DIR: ${DIST_DIR}`);
}

const MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".wasm": "application/wasm",
    ".json": "application/json",
    ".swf": "application/x-shockwave-flash",
};

const HARNESS_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Deterministic Ruffle Cross-Browser Harness</title>
  <style>
    body { margin: 0; background: #111; }
    #stage { width: 550px; height: 400px; display: block; }
  </style>
  <script src="/ruffle/ruffle.js"></script>
</head>
<body>
  <div id="mount"></div>
  <script>
    window.__bootDet = async ({ swfUrl, seed, startEpochMs, fixedFps }) => {
      const mount = document.getElementById("mount");
      mount.innerHTML = "";
      const p = window.RufflePlayer.newest().createPlayer();
      p.id = "stage";
      mount.appendChild(p);
      p.configureDeterminism({ seed: BigInt(seed), startEpochMs, fixedFps });
      await p.load({ url: swfUrl });
      window.__p = p;
      return {
        stateHash: p.getStateHash(),
        frameIndex: p.getFrameIndex(),
      };
    };

    window.__bootNormal = async (swfUrl) => {
      const mount = document.getElementById("mount");
      mount.innerHTML = "";
      const p = window.RufflePlayer.newest().createPlayer();
      p.id = "stage";
      mount.appendChild(p);
      await p.load({ url: swfUrl });
      window.__p = p;
      return { loaded: true, hasShadow: Boolean(p.shadowRoot) };
    };

    window.__toB64 = (u8) => {
      let s = "";
      for (let i = 0; i < u8.length; i += 0x8000) {
        s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
      }
      return btoa(s);
    };

    window.__fromB64 = (b64) => {
      const bin = atob(b64);
      const u = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
      return u;
    };

    window.__stepRange = (startFrame, count, renderLastOnly = true) => {
      const p = window.__p;
      for (let i = 0; i < count; i++) {
        const f = startFrame + i;
        const evs = [];
        if (f % 15 === 2) evs.push({ kind: "mouse_move", x: (f * 11) % 500, y: (f * 7) % 350 });
        if (f % 40 === 10) evs.push({ kind: "mouse_down", x: 120, y: 90, button: 0 });
        if (f % 40 === 14) evs.push({ kind: "mouse_up", x: 120, y: 90, button: 0 });
        if (f % 50 === 20) evs.push({ kind: "key_down", code: "Space", key: " ", location: 0 });
        if (f % 50 === 25) evs.push({ kind: "key_up", code: "Space", key: " ", location: 0 });
        const render = renderLastOnly ? (i === count - 1) : true;
        p.stepFrame(evs, { render });
      }
      return {
        stateHash: p.getStateHash(),
        logicalHash: p.getLogicalStateHash(),
        frameIndex: p.getFrameIndex(),
      };
    };

    window.__canvasStats = () => {
      const p = window.__p;
      const c = p.shadowRoot?.querySelector("canvas") || p.querySelector("canvas");
      if (!c) return { found: false };
      const rect = c.getBoundingClientRect();
      let nonZeroSampled = 0;
      if (c.width > 0 && c.height > 0) {
        let data = null;
        const ctx = c.getContext("2d");
        if (ctx) {
          data = ctx.getImageData(0, 0, c.width, c.height).data;
        } else {
          const probe = document.createElement("canvas");
          probe.width = c.width;
          probe.height = c.height;
          const pctx = probe.getContext("2d");
          if (pctx) {
            pctx.drawImage(c, 0, 0);
            data = pctx.getImageData(0, 0, probe.width, probe.height).data;
          }
        }
        if (data) {
          for (let i = 0; i < data.length; i += 16) {
            if (data[i] || data[i + 1] || data[i + 2] || data[i + 3]) {
              nonZeroSampled++;
            }
          }
        }
      }
      return {
        found: true,
        inShadow: Boolean(p.shadowRoot?.contains(c)),
        w: c.width,
        h: c.height,
        rectW: Math.round(rect.width),
        rectH: Math.round(rect.height),
        nonZeroSampled,
      };
    };
  </script>
</body>
</html>`;

const server = http.createServer((req, res) => {
    const cleanUrl = (req.url || "/").split("?")[0];
    if (cleanUrl === "/" || cleanUrl === "/app/play/index.html") {
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(HARNESS_HTML);
        return;
    }
    const fp = cleanUrl.startsWith("/ruffle/")
        ? path.join(DIST_DIR, cleanUrl.slice("/ruffle/".length))
        : cleanUrl.startsWith("/swfs/")
          ? path.join(SWF_ROOT, cleanUrl.slice("/swfs/".length))
          : CORPUS_DIR && cleanUrl.startsWith("/corpus/")
            ? path.join(CORPUS_DIR, decodeURIComponent(cleanUrl.slice("/corpus/".length)))
            : null;
    if (!fp || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) {
        res.writeHead(404);
        res.end("Not Found: " + cleanUrl);
        return;
    }
    res.writeHead(200, {
        "Content-Type": MIME[path.extname(fp)] || "application/octet-stream",
    });
    fs.createReadStream(fp).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const baseUrl = `http://127.0.0.1:${server.address().port}`;

async function runInBrowser(engineName, pagePath, fn, contextOptions = {}) {
    const launcher = playwright[engineName];
    if (!launcher) {
        throw new Error(`Unknown Playwright browser engine: ${engineName}`);
    }
    const browser = await launcher.launch();
    try {
        const ctx = await browser.newContext({
            viewport: { width: 800, height: 600 },
            ...contextOptions,
        });
        const page = await ctx.newPage();
        const errs = [];
        page.on("pageerror", (e) => errs.push(`pageerror: ${e.message}`));
        page.on("console", (m) => {
            if (m.type() === "error") {
                errs.push(`console.error: ${m.text()}`);
            }
        });
        await page.goto(`${baseUrl}${pagePath}`, { waitUntil: "load" });
        const out = await fn(page);
        assert.strictEqual(
            errs.length,
            0,
            `${engineName} runtime errors: ${errs.join(" | ")}`,
        );
        await ctx.close();
        return out;
    } finally {
        await browser.close();
    }
}

const SWFS = [
    { name: "AVM1-mouse_events", url: "/swfs/avm1/mouse_events/test.swf" },
    {
        name: "AVM2-dictionary_foreach",
        url: "/swfs/avm2/dictionary_foreach/test.swf",
    },
    {
        name: "AVM2-bitmapdata_colortransform",
        url: "/swfs/avm2/bitmapdata_colortransform/test.swf",
    },
    {
        name: "AVM2-bitmapdata_draw",
        url: "/swfs/avm2/bitmapdata_draw/test.swf",
    },
];

const primaryEngine = BROWSERS[0];
const peerEngines = BROWSERS.slice(1);

console.log(
    `Starting Cross-Browser Deterministic Ruffle Playwright E2E Suite`,
);
console.log(`  DIST_DIR : ${DIST_DIR}`);
console.log(`  SWF_ROOT : ${SWF_ROOT}`);
console.log(`  BROWSERS : ${BROWSERS.join(", ")}`);

try {
    for (const swf of SWFS) {
        console.log(`\n=== SWF: ${swf.name} (${swf.url}) ===`);
        const cfg = {
            swfUrl: swf.url,
            seed: "777777123456",
            startEpochMs: 1712345678900,
            fixedFps: 60,
        };

        // 1. Primary browser Session 1 (nested page path /app/play/index.html to verify drop-in URL resolution)
        const s1 = await runInBrowser(
            primaryEngine,
            "/app/play/index.html",
            async (page) => {
                await page.evaluate((c) => window.__bootDet(c), cfg);
                const { step180, canvas180 } = await page.evaluate(() => {
                    const s = window.__stepRange(0, 180, true);
                    return { step180: s, canvas180: window.__canvasStats() };
                });
                const exported = await page.evaluate(async () => {
                    const rp = await window.__p.exportReplay();
                    window.__p.captureReplayCheckpoint();
                    const rpCp = await window.__p.exportReplay();
                    const st = await window.__p.saveStateDelta();
                    return {
                        stB64: window.__toB64(st),
                        stLen: st.byteLength,
                        rpB64: window.__toB64(rp),
                        rpLen: rp.byteLength,
                        rpCpB64: window.__toB64(rpCp),
                        rpCpLen: rpCp.byteLength,
                    };
                });

                // Real DOM user input capture on visible Shadow DOM <canvas> -> exportReplay()
                await page.evaluate((c) => window.__bootDet(c), cfg);
                await page.evaluate(() => window.__p.stepFrame([], { render: true }));
                await page.mouse.move(140, 110);
                await page.mouse.click(140, 110);
                await page.evaluate(() => window.__p.stepFrame(undefined, { render: true }));
                await page.keyboard.down("Space");
                await page.evaluate(() => window.__p.stepFrame(undefined, { render: true }));
                await page.keyboard.up("Space");
                const domRec = await page.evaluate(async () => {
                    for (let i = 0; i < 12; i++) {
                        window.__p.stepFrame(undefined, { render: true });
                    }
                    const rp = await window.__p.exportReplay();
                    return {
                        logicalHash: window.__p.getLogicalStateHash(),
                        frameIndex: window.__p.getFrameIndex(),
                        rpB64: window.__toB64(rp),
                        rpLen: rp.byteLength,
                    };
                });

                // Clean reference run for rollback comparison (30 frames)
                await page.evaluate((c) => window.__bootDet(c), cfg);
                const rbRef = await page.evaluate(() => {
                    const p = window.__p;
                    for (let f = 0; f < 30; f++) {
                        const evs =
                            f === 22
                                ? [
                                      {
                                          kind: "key_down",
                                          code: "ArrowRight",
                                          key: "ArrowRight",
                                          location: 0,
                                      },
                                  ]
                                : [];
                        p.stepFrame(evs, { render: f === 29 });
                    }
                    return {
                        stateHash: p.getStateHash(),
                        logicalHash: p.getLogicalStateHash(),
                    };
                });

                return { step180, canvas180, exported, domRec, rbRef };
            },
        );

        assert.strictEqual(s1.canvas180.found, true, "Canvas not found");
        assert.strictEqual(
            s1.canvas180.inShadow,
            true,
            "Deterministic canvas must be mounted inside <ruffle-player> Shadow DOM #container",
        );
        assert.strictEqual(
            s1.canvas180.rectW,
            550,
            `Expected visible 550px canvas width, got ${s1.canvas180.rectW}`,
        );
        assert.strictEqual(
            s1.canvas180.rectH,
            400,
            `Expected visible 400px canvas height, got ${s1.canvas180.rectH}`,
        );
        assert.ok(
            s1.canvas180.nonZeroSampled > 0,
            "Expected non-blank rendered pixels on Canvas2D",
        );
        const saveBudget = swf.name.includes("bitmapdata")
            ? 2 * 1024 * 1024
            : 512 * 1024;
        assert.ok(
            s1.exported.stLen < saveBudget,
            `Save state exceeded ${saveBudget}B budget: ${s1.exported.stLen} bytes`,
        );
        assert.ok(
            s1.exported.rpLen < 10 * 1024,
            `Replay exceeded 10 KB budget: ${s1.exported.rpLen} bytes`,
        );
        console.log(
            `  [${primaryEngine} S1] visible ${s1.canvas180.rectW}x${s1.canvas180.rectH} shadow canvas OK, save=${s1.exported.stLen}B, replay=${s1.exported.rpLen}B, domReplay=${s1.domRec.rpLen}B`,
        );

        // 2. Primary browser Session 2 (brand-new process & incognito context): cross-session restore
        const s2 = await runInBrowser(primaryEngine, "/", async (page) => {
            await page.evaluate((c) => window.__bootDet(c), cfg);
            const restored = await page.evaluate(async (b64) => {
                const r = await window.__p.loadStateDelta(
                    window.__fromB64(b64),
                );
                return {
                    r,
                    stateHash: window.__p.getStateHash(),
                    logicalHash: window.__p.getLogicalStateHash(),
                    canvas: window.__canvasStats(),
                };
            }, s1.exported.stB64);
            const step240 = await page.evaluate(() =>
                window.__stepRange(180, 60, true),
            );
            return { restored, step240 };
        });

        assert.strictEqual(s2.restored.r.mode, "fast-delta");
        assert.strictEqual(s2.restored.r.frameIndex, 180);
        assert.strictEqual(s2.restored.logicalHash, s1.step180.logicalHash);
        assert.ok(s2.restored.canvas.nonZeroSampled > 0);
        console.log(
            `  [${primaryEngine} S2] cross-session fast-delta OK: hash=${s2.restored.stateHash}, @240=${s2.step240.stateHash}`,
        );

        // 3. Every peer browser engine (Firefox, WebKit):
        //    - Cross-browser saveStateDelta transfer (primary -> peer) + +60 frames
        //    - Reverse saveStateDelta transfer (peer -> primary) + +40 frames
        //    - Cross-browser replay transfer (programmatic AND real DOM mouse/key replay!) + seek + takeOver
        //    - Cross-version Layer-1 recipe recovery
        //    - Cross-browser rollbackAndResimulate vs primary clean reference
        for (const peer of peerEngines) {
            const peerRes = await runInBrowser(
                peer,
                "/app/play/index.html",
                async (page) => {
                    // 3a. Load primary's saveStateDelta -> verify bit-for-bit parity at 180 & 240
                    await page.evaluate((c) => window.__bootDet(c), cfg);
                    const restored = await page.evaluate(async (b64) => {
                        const r = await window.__p.loadStateDelta(
                            window.__fromB64(b64),
                        );
                        return {
                            r,
                            stateHash: window.__p.getStateHash(),
                            logicalHash: window.__p.getLogicalStateHash(),
                            canvas: window.__canvasStats(),
                        };
                    }, s1.exported.stB64);
                    const step240 = await page.evaluate(() =>
                        window.__stepRange(180, 60, true),
                    );

                    // Export peer's saveStateDelta at frame 240 for reverse transfer back to primary
                    const peerSave240 = await page.evaluate(async () => {
                        const st = await window.__p.saveStateDelta();
                        return {
                            stB64: window.__toB64(st),
                            stLen: st.byteLength,
                        };
                    });
                    const peerPostRev280 = await page.evaluate(async (b64) => {
                        await window.__p.loadStateDelta(window.__fromB64(b64));
                        return window.__stepRange(240, 40, true);
                    }, peerSave240.stB64);

                    // 3b. Cross-browser replay transfer (starting from deliberately different initial seed/fps!)
                    await page.evaluate(
                        (c) =>
                            window.__bootDet({
                                ...c,
                                seed: "1",
                                startEpochMs: 0,
                                fixedFps: 30,
                            }),
                        cfg,
                    );
                    const replayRes = await page.evaluate(async (b64) => {
                        const p = window.__p;
                        const header = await p.loadReplay(
                            window.__fromB64(b64),
                        );
                        await p.seekReplay(180);
                        const stateHash = p.getStateHash();
                        const logicalHash = p.getLogicalStateHash();
                        p.takeOverReplay();
                        const rs = p.getReplayState();
                        return {
                            totalFrames: header.total_frames,
                            stateHash,
                            logicalHash,
                            takenOver: rs.takenOver,
                        };
                    }, s1.exported.rpB64);

                    // 3b2. Cross-browser checkpoint-accelerated seekReplay(180) + playReplay / loadStateDelta replay clear
                    const cpReplayRes = await page.evaluate(async (b64) => {
                        const p = window.__p;
                        const header = await p.loadReplay(
                            window.__fromB64(b64),
                        );
                        await p.seekReplay(180);
                        const seekedFrameIndex = p.getFrameIndex();
                        const rs = p.getReplayState();
                        const stateHash = p.getStateHash();
                        const logicalHash = p.getLogicalStateHash();
                        // Verify playReplay() starts live rAF playback on <ruffle-player>
                        await p.seekReplay(0);
                        p.playReplay();
                        const playingDuringReplay = p.isPlaying;
                        const playDeadline = Date.now() + 1500;
                        while (
                            p.getFrameIndex() < 2 &&
                            Date.now() < playDeadline
                        ) {
                            await new Promise((r) => setTimeout(r, 25));
                        }
                        p.pause();
                        const frameAfterPlayReplay = p.getFrameIndex();
                        const playingAfterPause = p.isPlaying;
                        // Verify volume getter/setter delegates to deterministic bridge
                        p.volume = 0.25;
                        const vol = p.volume;
                        return {
                            wasmBuildId: header.wasm_build_id,
                            checkpointCount: header.checkpoint_count,
                            usedCheckpoint: rs.lastSeekUsedCheckpoint,
                            frameIndex: seekedFrameIndex,
                            stateHash,
                            logicalHash,
                            playingDuringReplay,
                            frameAfterPlayReplay,
                            playingAfterPause,
                            vol,
                        };
                    }, s1.exported.rpCpB64);

                    // 3c. Cross-browser real DOM input replay transfer!
                    const domReplayRes = await page.evaluate(async (b64) => {
                        const p = window.__p;
                        const header = await p.loadReplay(
                            window.__fromB64(b64),
                        );
                        await p.seekReplay(header.total_frames);
                        return {
                            totalFrames: header.total_frames,
                            logicalHash: p.getLogicalStateHash(),
                        };
                    }, s1.domRec.rpB64);

                    // 3d. Cross-version Layer-1 recovery (tampered wasm_build_id)
                    const crossVer = await page.evaluate(async (b64) => {
                        const bytes = window.__fromB64(b64);
                        const needle = new TextEncoder().encode(
                            "ruffle-det-vm-",
                        );
                        let idx = -1;
                        for (
                            let i = 6;
                            i < Math.min(bytes.length - needle.length, 64);
                            i++
                        ) {
                            let ok = true;
                            for (let j = 0; j < needle.length; j++) {
                                if (bytes[i + j] !== needle[j]) {
                                    ok = false;
                                    break;
                                }
                            }
                            if (ok) {
                                idx = i;
                                break;
                            }
                        }
                        if (idx < 0) {
                            throw new Error("Missing wasm_build_id in RFSS");
                        }
                        bytes[idx + needle.length] ^= 0x01;
                        const r = await window.__p.loadStateDelta(bytes);
                        return {
                            r,
                            stateHash: window.__p.getStateHash(),
                            logicalHash: window.__p.getLogicalStateHash(),
                        };
                    }, s1.exported.stB64);

                    // 3e. Cross-browser rollback & resimulate
                    await page.evaluate((c) => window.__bootDet(c), cfg);
                    const rb = await page.evaluate(async () => {
                        const p = window.__p;
                        p.enableRollbackBuffer(20, 4);
                        for (let f = 0; f < 30; f++) {
                            const evs =
                                f >= 20
                                    ? [{ kind: "mouse_move", x: 400, y: 300 }]
                                    : [];
                            p.stepFrame(evs, { render: false });
                        }
                        const corrected = {};
                        for (let f = 20; f < 30; f++) {
                            corrected[f] =
                                f === 22
                                    ? [
                                          {
                                              kind: "key_down",
                                              code: "ArrowRight",
                                              key: "ArrowRight",
                                              location: 0,
                                          },
                                      ]
                                    : [];
                        }
                        await p.rollbackAndResimulate(20, corrected);
                        return {
                            stateHash: p.getStateHash(),
                            logicalHash: p.getLogicalStateHash(),
                        };
                    });

                    return {
                        restored,
                        step240,
                        peerSave240,
                        peerPostRev280,
                        replayRes,
                        cpReplayRes,
                        domReplayRes,
                        crossVer,
                        rb,
                    };
                },
            );

            assert.strictEqual(peerRes.restored.r.mode, "fast-delta");
            assert.strictEqual(peerRes.restored.r.frameIndex, 180);
            assert.strictEqual(peerRes.restored.canvas.inShadow, true);
            assert.strictEqual(peerRes.restored.canvas.rectW, 550);
            assert.strictEqual(peerRes.restored.canvas.rectH, 400);
            assert.ok(peerRes.restored.canvas.nonZeroSampled > 0);
            assert.strictEqual(
                peerRes.restored.stateHash,
                s2.restored.stateHash,
                `${primaryEngine} -> ${peer} loadStateDelta raw RAM hash mismatch`,
            );
            assert.strictEqual(
                peerRes.restored.logicalHash,
                s2.restored.logicalHash,
            );
            assert.strictEqual(
                peerRes.step240.stateHash,
                s2.step240.stateHash,
                `${primaryEngine} -> ${peer} diverged at frame 240`,
            );
            assert.strictEqual(peerRes.replayRes.totalFrames, 180);
            assert.strictEqual(
                peerRes.replayRes.stateHash,
                s1.step180.stateHash,
                `${primaryEngine} -> ${peer} replay seek(180) raw RAM hash mismatch`,
            );
            assert.strictEqual(
                peerRes.replayRes.logicalHash,
                s1.step180.logicalHash,
            );
            assert.strictEqual(peerRes.replayRes.takenOver, true);
            assert.strictEqual(
                peerRes.cpReplayRes.checkpointCount,
                1,
                `${peer}: expected 1 replay checkpoint`,
            );
            assert.strictEqual(
                peerRes.cpReplayRes.usedCheckpoint,
                true,
                `${peer}: expected checkpoint-accelerated seekReplay()`,
            );
            assert.strictEqual(peerRes.cpReplayRes.frameIndex, 180);
            assert.match(
                peerRes.cpReplayRes.wasmBuildId,
                /^ruffle-det-vm-[0-9a-f]{16}$/,
                `${peer}: expected content-hashed wasm_build_id`,
            );
            assert.strictEqual(
                peerRes.cpReplayRes.stateHash,
                s1.step180.stateHash,
                `${primaryEngine} -> ${peer} checkpoint seekReplay raw WASM RAM hash mismatch`,
            );
            assert.strictEqual(
                peerRes.cpReplayRes.logicalHash,
                s1.step180.logicalHash,
                `${primaryEngine} -> ${peer} checkpoint seekReplay logical hash mismatch`,
            );
            assert.strictEqual(
                peerRes.cpReplayRes.playingDuringReplay,
                true,
                `${peer}: playReplay() must start live loop on <ruffle-player>`,
            );
            assert.ok(
                peerRes.cpReplayRes.frameAfterPlayReplay > 0,
                `${peer}: playReplay() must advance frames in real browser`,
            );
            assert.strictEqual(
                peerRes.cpReplayRes.playingAfterPause,
                false,
                `${peer}: pause() must halt live loop`,
            );
            assert.strictEqual(peerRes.cpReplayRes.vol, 0.25);
            assert.strictEqual(
                peerRes.domReplayRes.totalFrames,
                s1.domRec.frameIndex,
            );
            assert.strictEqual(
                peerRes.domReplayRes.logicalHash,
                s1.domRec.logicalHash,
                `${primaryEngine} -> ${peer} real DOM input replay mismatch`,
            );
            assert.strictEqual(
                peerRes.crossVer.r.mode,
                "cross-version-recipe",
            );
            assert.strictEqual(
                peerRes.crossVer.stateHash,
                s1.step180.stateHash,
            );
            assert.strictEqual(
                peerRes.rb.stateHash,
                s1.rbRef.stateHash,
                `${peer} rollback raw WASM RAM != ${primaryEngine} clean reference`,
            );
            assert.strictEqual(
                peerRes.rb.logicalHash,
                s1.rbRef.logicalHash,
            );

            // Cross-config saveStateDelta test: peer booted with DIFFERENT seed/epoch/fps loads primary's save!
            const crossCfg = await runInBrowser(peer, "/", async (page) => {
                await page.evaluate(
                    (c) =>
                        window.__bootDet({
                            ...c,
                            seed: "99999999",
                            startEpochMs: 1850000000000,
                            fixedFps: 30,
                        }),
                    cfg,
                );
                return await page.evaluate(async (b64) => {
                    const r = await window.__p.loadStateDelta(
                        window.__fromB64(b64),
                    );
                    const step240 = window.__stepRange(180, 60, true);
                    return { r, step240 };
                }, s1.exported.stB64);
            });
            assert.strictEqual(crossCfg.r.mode, "fast-delta");
            assert.strictEqual(crossCfg.r.frameIndex, 180);
            assert.strictEqual(
                crossCfg.step240.stateHash,
                s2.step240.stateHash,
                `${peer} cross-config loadStateDelta diverged at 240`,
            );
            assert.strictEqual(
                crossCfg.step240.logicalHash,
                s2.step240.logicalHash,
            );

            // Reverse direction: peer's saveStateDelta -> fresh primary session +40 frames!
            const rev = await runInBrowser(primaryEngine, "/", async (page) => {
                await page.evaluate((c) => window.__bootDet(c), cfg);
                return await page.evaluate(async (b64) => {
                    const r = await window.__p.loadStateDelta(
                        window.__fromB64(b64),
                    );
                    const step280 = window.__stepRange(240, 40, true);
                    return { r, step280 };
                }, peerRes.peerSave240.stB64);
            });
            assert.strictEqual(rev.r.mode, "fast-delta");
            assert.strictEqual(rev.r.frameIndex, 240);
            assert.strictEqual(
                rev.step280.stateHash,
                peerRes.peerPostRev280.stateHash,
                `${peer} -> ${primaryEngine} reverse transfer diverged at 280`,
            );
            assert.strictEqual(
                rev.step280.logicalHash,
                peerRes.peerPostRev280.logicalHash,
            );

            console.log(
                `  [${primaryEngine} <-> ${peer}] ALL cross-browser transfers bit-for-bit OK (save=${peerRes.peerSave240.stLen}B, rev@280=${rev.step280.stateHash}, rb=${peerRes.rb.stateHash})`,
            );
        }
    }

    // 3b. Deterministic <ruffle-player> DOM lifecycle invariants in every browser engine:
    // - reload() before first load() is a safe no-op (never falls through to non-det backend)
    // - overlapping load() calls never destroy the active controller
    // - post-load reload() resets cleanly to frame 0 with identical hash
    // - mid-load DOM disconnect does not poison a subsequent <ruffle-player>
    console.log(`\n=== Deterministic <ruffle-player> Lifecycle Invariants ===`);
    for (const engine of BROWSERS) {
        const lc = await runInBrowser(engine, "/", async (page) => {
            return await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "stage";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 123456n,
                    startEpochMs: 1700000000000,
                    fixedFps: 60,
                });

                // 1. reload() before first load() (both element and PlayerV1 API) must be a safe no-op
                await p.reload();
                await p.ruffle(1).reload();

                // 2. Overlapping load() calls must settle cleanly without destroying active controller
                const swf1 = "/swfs/avm1/mouse_events/test.swf";
                const swf2 = "/swfs/avm2/dictionary_foreach/test.swf";
                const l1 = p.load({ url: swf1 });
                const l2 = p.load({ url: swf2 });
                await Promise.all([l1, l2]);

                for (let f = 0; f < 10; f++) {
                    p.stepFrame([], { render: f === 9 });
                }
                const hashRun1 = p.getStateHash();
                const frameRun1 = p.getFrameIndex();

                // 3. Post-load reload() (element and PlayerV1 API) resets to frame 0 and reproduces identical hash at frame 10
                await p.reload();
                const frameAfterReload = p.getFrameIndex();
                for (let f = 0; f < 10; f++) {
                    p.stepFrame([], { render: f === 9 });
                }
                const hashRun2 = p.getStateHash();

                await p.ruffle(1).reload();
                const frameAfterV1Reload = p.getFrameIndex();
                for (let f = 0; f < 10; f++) {
                    p.stepFrame([], { render: f === 9 });
                }
                const hashRunV1 = p.getStateHash();

                // 4. Mid-load DOM disconnect must not corrupt a subsequent <ruffle-player>
                const pAbort = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(pAbort);
                pAbort.configureDeterminism({
                    seed: 999n,
                    startEpochMs: 1700000000000,
                    fixedFps: 60,
                });
                const abortLoad = pAbort.load({ url: swf2 }).catch(() => {});
                pAbort.remove();

                const pNext = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(pNext);
                pNext.configureDeterminism({
                    seed: 123456n,
                    startEpochMs: 1700000000000,
                    fixedFps: 60,
                });
                await pNext.load({ url: swf2 });
                await abortLoad;
                for (let f = 0; f < 10; f++) {
                    pNext.stepFrame([], { render: f === 9 });
                }
                const hashNext = pNext.getStateHash();
                pNext.remove();
                p.remove();

                return {
                    frameRun1,
                    frameAfterReload,
                    frameAfterV1Reload,
                    hashRun1,
                    hashRun2,
                    hashRunV1,
                    hashNext,
                };
            });
        });
        assert.strictEqual(lc.frameRun1, 10, `[${engine}] overlapping load frameRun1`);
        assert.strictEqual(lc.frameAfterReload, 0, `[${engine}] reload did not reset to frame 0`);
        assert.strictEqual(lc.frameAfterV1Reload, 0, `[${engine}] ruffle(1).reload() did not reset to frame 0`);
        assert.strictEqual(lc.hashRun2, lc.hashRun1, `[${engine}] reload diverged`);
        assert.strictEqual(lc.hashRunV1, lc.hashRun1, `[${engine}] ruffle(1).reload() diverged`);
        assert.strictEqual(lc.hashNext, lc.hashRun1, `[${engine}] post-abort player diverged`);
        console.log(
            `  [${engine}] <ruffle-player> lifecycle invariants OK (reload-before-load, overlapping load, reload, mid-load disconnect; hash=${lc.hashRun1})`,
        );
    }

    // 3b. Cross-origin / URL-vs-data canonical parity, metadata/readyState, and quick wins (renderFrameRgba, rewindFrames, exportSols)
    console.log(`\n=== Cross-Origin / Data-Load Parity & Quick Wins E2E ===`);
    const rgbaDigestsByBrowser = {};
    for (const engine of BROWSERS) {
        const qw = await runInBrowser(engine, "/", async (page) => {
            return await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                const swfPath = "/swfs/avm1/date/test.swf";
                const rawBytes = new Uint8Array(
                    await (await fetch(swfPath)).arrayBuffer(),
                );

                // Player A loads via URL with query cache-buster; Player B loads via raw { data: Uint8Array }
                const pUrl = window.RufflePlayer.newest().createPlayer();
                const pData = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(pUrl);
                mount.appendChild(pData);
                const cfg = {
                    seed: 55555n,
                    startEpochMs: 1700000000000,
                    fixedFps: 60,
                    timezoneOffsetSecs: -18000,
                    parameters: { level: "3" },
                };
                pUrl.configureDeterminism(cfg);
                pData.configureDeterminism(cfg);
                // Attach out-of-band traceObserver ONLY to pUrl; pData stays unattached to prove zero WASM RAM perturbation!
                const capturedTraces = [];
                pUrl.traceObserver = (m) => capturedTraces.push(m);
                let loadedMetaEvents = 0;
                let loadedDataEvents = 0;
                pUrl.addEventListener("loadedmetadata", () => loadedMetaEvents++);
                pUrl.addEventListener("loadeddata", () => loadedDataEvents++);
                const readyBefore = pUrl.readyState;
                const pctBefore = pUrl.PercentLoaded();
                await pUrl.load({ url: swfPath + "?mirror=alpha", parameters: { extra: "7" } });
                const detCanvas = pUrl.shadowRoot?.querySelector("canvas");
                const canvasObjectFit = detCanvas ? detCanvas.style.objectFit : "";
                const t0BeforeReload = pUrl.getStateHash();
                await pUrl.reload();
                const t0AfterReload = pUrl.getStateHash();
                await pData.load({ data: rawBytes, parameters: { extra: "7" } });

                const readyAfter = pUrl.readyState;
                const v1ReadyAfter = pUrl.ruffle(1).readyState;
                const pctAfter = pUrl.PercentLoaded();
                const meta = pUrl.metadata;

                pUrl.enableRollbackBuffer(20, 1);
                let frameEvents = 0;
                const off = pUrl.on("frame", () => {
                    frameEvents++;
                });
                pUrl.stepFrames(4, { renderLastOnly: false });
                pUrl.stepUntil((ctx) => ctx.frameIndex === 6, { renderLastOnly: false });
                pData.stepFrames(6, { renderLastOnly: false });
                off();

                const urlHash = pUrl.getStateHash();
                const dataHash = pData.getStateHash();
                const vtime = pUrl.getVirtualTimeMs();
                const memStats = pUrl.getMemoryStats();

                // Record a stray future input on pData, then load delta-only save from pUrl -> must clear stale events!
                pData.stepFrame([{ kind: "mouse_move", x: 11, y: 22 }], { render: true });
                const saveBlob = await pUrl.saveStateDelta({ includeRecipe: false });
                const loadRes = await pData.loadStateDelta(saveBlob);
                const eventsAfterDeltaOnly = pData.getRecordedEvents().length;

                // Advance pUrl with render:false and pData with render:true, then verify renderFrameRgba() matches bit-for-bit!
                pUrl.stepFrame([], { render: false });
                pData.stepFrame([], { render: true });
                const hashBeforeRgba = pUrl.getStateHash();
                const rgbaRes = await pUrl.renderFrameRgba();
                const rgbaDataRes = await pData.renderFrameRgba();
                let fnv = 2166136261 >>> 0;
                let rgbaMatchesPeer = rgbaRes.rgba.length === rgbaDataRes.rgba.length;
                for (let i = 0; i < rgbaRes.rgba.length; i++) {
                    if (rgbaRes.rgba[i] !== rgbaDataRes.rgba[i]) {
                        rgbaMatchesPeer = false;
                    }
                    fnv ^= rgbaRes.rgba[i];
                    fnv = Math.imul(fnv, 16777619) >>> 0;
                }
                const rgbaHash = fnv.toString(16).padStart(8, "0");
                const hashAfterRgba = pUrl.getStateHash();

                // exportSols + rewindFrames (from frame 7 -> 5)
                const sols = await pUrl.exportSols();
                const rewoundFrame = await pUrl.rewindFrames(2);

                // Verify predicate stepUntil({ renderLastOnly: true }) scrubs WASM RAM cleanly
                let predObservedHash = "";
                pUrl.stepUntil((ctx) => {
                    if (ctx.frameIndex === 7) {
                        predObservedHash = pUrl.getStateHash();
                        return true;
                    }
                    return false;
                }, { renderLastOnly: true });
                const hashAfterPredStepUntil = pUrl.getStateHash();

                // Verify custom swfUrl TLV 0x0008 survives saveStateDelta -> loadStateDelta on default peer
                const pCustom = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(pCustom);
                pCustom.configureDeterminism({
                    ...cfg,
                    swfUrl: "https://custom.example.org/browser/custom.swf",
                });
                await pCustom.load({ data: rawBytes });
                pCustom.stepFrames(3, { renderLastOnly: false });
                const customSave = await pCustom.saveStateDelta();
                const customHash = pCustom.getStateHash();
                const customLoadRes = await pData.loadStateDelta(customSave);
                const dataAfterCustomLoadHash = pData.getStateHash();

                // Round 5 checks: volume carry-over, playbackSpeed, getLastFrameDigests,
                // preserveLiveState save, and stepUntilAsync
                const pVol = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(pVol);
                pVol.volume = 0.25;
                pVol.configureDeterminism({
                    seed: 777n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                });
                const carriedVolume = pVol.volume;
                pVol.setPlaybackSpeed(0.5);
                const liveSpeed = pVol.getPlaybackSpeed();
                await pVol.load({ data: rawBytes });
                const asyncFrame = await pVol.stepUntilAsync((ctx) => ctx.frameIndex >= 3);
                const lastDigests = pVol.getLastFrameDigests();
                const prePureSaveHash = pVol.getStateHash();
                await pVol.saveStateDelta({ preserveLiveState: true });
                const postPureSaveHash = pVol.getStateHash();
                pVol.remove();

                pCustom.remove();
                pUrl.remove();
                pData.remove();
                return {
                    readyBefore,
                    pctBefore,
                    readyAfter,
                    v1ReadyAfter,
                    pctAfter,
                    loadedMetaEvents,
                    loadedDataEvents,
                    canvasObjectFit,
                    metaWidth: meta ? meta.width : 0,
                    metaHeight: meta ? meta.height : 0,
                    frameEvents,
                    t0BeforeReload,
                    t0AfterReload,
                    traceCount: capturedTraces.length,
                    urlHash,
                    dataHash,
                    vtimeElapsed: vtime.elapsedMs,
                    vtimeEpoch: vtime.epochMs,
                    wasmMemBytes: memStats.wasmBytes,
                    loadMode: loadRes.mode,
                    eventsAfterDeltaOnly,
                    rgbaLen: rgbaRes.rgba.length,
                    expectedRgbaLen: rgbaRes.width * rgbaRes.height * 4,
                    rgbaMatchesPeer,
                    rgbaHash,
                    hashBeforeRgba,
                    hashAfterRgba,
                    solsIsArray: Array.isArray(sols),
                    rewoundFrame,
                    predObservedHash,
                    hashAfterPredStepUntil,
                    customLoadMode: customLoadRes.mode,
                    customHash,
                    dataAfterCustomLoadHash,
                    carriedVolume,
                    liveSpeed,
                    asyncFrame,
                    lastDigestsFrame: lastDigests ? lastDigests.frameIndex : -1,
                    lastDigestsRenderLen: lastDigests ? lastDigests.renderDigest.length : 0,
                    prePureSaveHash,
                    postPureSaveHash,
                };
            });
        });
        assert.strictEqual(qw.readyBefore, 0, `[${engine}] readyState before load`);
        assert.strictEqual(qw.pctBefore, 0, `[${engine}] PercentLoaded before load`);
        assert.strictEqual(qw.readyAfter, 2, `[${engine}] readyState after load`);
        assert.strictEqual(qw.v1ReadyAfter, 2, `[${engine}] ruffle(1).readyState after load`);
        assert.strictEqual(qw.pctAfter, 100, `[${engine}] PercentLoaded after load`);
        assert.ok(qw.metaWidth > 0 && qw.metaHeight > 0, `[${engine}] metadata dimensions missing`);
        assert.strictEqual(qw.frameEvents, 6, `[${engine}] on('frame') count mismatch`);
        assert.strictEqual(qw.t0BeforeReload, qw.t0AfterReload, `[${engine}] reload() with parameters perturbed T0 hash!`);
        assert.ok(qw.traceCount > 0, `[${engine}] out-of-band traceObserver captured 0 traces!`);
        assert.strictEqual(qw.urlHash, qw.dataHash, `[${engine}] URL (+traceObserver) vs data: load diverged!`);
        assert.ok(qw.vtimeElapsed > 0 && qw.vtimeEpoch > 1700000000000, `[${engine}] getVirtualTimeMs() invalid`);
        assert.ok(qw.wasmMemBytes > 0, `[${engine}] getMemoryStats() invalid`);
        assert.strictEqual(qw.rgbaMatchesPeer, true, `[${engine}] renderFrameRgba() after render:false diverged from rendered peer!`);
        assert.strictEqual(qw.loadMode, "fast-delta", `[${engine}] URL -> data save transfer did not use fast-delta!`);
        assert.strictEqual(qw.eventsAfterDeltaOnly, 0, `[${engine}] delta-only loadStateDelta retained stale recorded events!`);
        assert.strictEqual(qw.rgbaLen, qw.expectedRgbaLen, `[${engine}] renderFrameRgba size mismatch`);
        assert.strictEqual(qw.hashAfterRgba, qw.hashBeforeRgba, `[${engine}] renderFrameRgba perturbed getStateHash!`);
        assert.strictEqual(qw.solsIsArray, true, `[${engine}] exportSols failed`);
        assert.strictEqual(qw.rewoundFrame, 5, `[${engine}] rewindFrames(2) from 7 expected 5`);
        assert.ok(qw.loadedMetaEvents >= 2, `[${engine}] loadedmetadata event did not fire on load+reload`);
        assert.ok(qw.loadedDataEvents >= 2, `[${engine}] loadeddata event did not fire on load+reload`);
        assert.strictEqual(qw.canvasObjectFit, "contain", `[${engine}] deterministic canvas objectFit must be contain`);
        assert.strictEqual(qw.hashAfterPredStepUntil, qw.predObservedHash, `[${engine}] predicate stepUntil({ renderLastOnly: true }) leaked unscrubbed RAM`);
        assert.strictEqual(qw.customLoadMode, "fast-delta", `[${engine}] custom swfUrl save transfer did not use fast-delta`);
        assert.strictEqual(qw.dataAfterCustomLoadHash, qw.customHash, `[${engine}] custom swfUrl save transfer hash mismatch`);
        assert.strictEqual(qw.carriedVolume, 0.25, `[${engine}] player.volume did not carry over into configureDeterminism()`);
        assert.strictEqual(qw.liveSpeed, 0.5, `[${engine}] setPlaybackSpeed/getPlaybackSpeed mismatch`);
        assert.strictEqual(qw.asyncFrame, 3, `[${engine}] stepUntilAsync() target mismatch`);
        assert.strictEqual(qw.lastDigestsFrame, 3, `[${engine}] getLastFrameDigests() frameIndex mismatch`);
        assert.strictEqual(qw.lastDigestsRenderLen, 16, `[${engine}] getLastFrameDigests() renderDigest invalid`);
        assert.strictEqual(qw.postPureSaveHash, qw.prePureSaveHash, `[${engine}] saveStateDelta({ preserveLiveState: true }) perturbed live hash`);
        rgbaDigestsByBrowser[engine] = qw.rgbaHash;
        console.log(
            `  [${engine}] URL-vs-data fast-delta parity + metadata + renderFrameRgba (crc=${qw.rgbaHash}) + rewindFrames OK`,
        );
    }
    const uniqueRgbaHashes = new Set(Object.values(rgbaDigestsByBrowser));
    assert.strictEqual(
        uniqueRgbaHashes.size,
        1,
        `renderFrameRgba() must be 100% bit-identical across browsers! Got: ${JSON.stringify(rgbaDigestsByBrowser)}`,
    );
    console.log(`  Cross-browser CPU RGBA bit-identity verified across ${BROWSERS.join(", ")} (fnv=${[...uniqueRgbaHashes][0]})`);

    // 4. Tier 4 Multi-Browser DOM, EditText TextControl, Live Loop, Audio PCM, State-Machine & Concurrency E2E
    console.log(`\n=== Tier 4: DOM object-fit, EditText TextControl, Live Loop, Audio PCM & Concurrency E2E ===`);
    const audioDigestsByBrowser = {};
    const textEditHashesByBrowser = {};
    for (const engine of BROWSERS) {
        const t4 = await runInBrowser(engine, "/", async (page) => {
            // (a) Off-center DOM pointer mapping under letterboxed object-fit: contain + CSS border/padding
            const boxInfo = await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.style.width = "760px";
                p.style.height = "420px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 4242n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                });
                await p.load({ url: "/swfs/avm1/mouse_events/test.swf" });
                const canvas = p.shadowRoot?.querySelector("canvas");
                canvas.style.boxSizing = "border-box";
                canvas.style.padding = "10px";
                canvas.style.border = "10px solid transparent";
                canvas.style.objectFit = "contain";
                canvas.style.objectPosition = "50% 50%";
                window.__pObjFit = p;
                const rect = canvas.getBoundingClientRect();
                // Inner content box is (rect.width - 40) x (rect.height - 40) = 720 x 380 for 550x400 stage
                const boxW = rect.width - 40;
                const boxH = rect.height - 40;
                const scale = Math.min(boxW / 550, boxH / 400);
                const fittedW = 550 * scale;
                const fittedH = 400 * scale;
                const fittedLeft = rect.left + 20 + (boxW - fittedW) * 0.5;
                const fittedTop = rect.top + 20 + (boxH - fittedH) * 0.5;
                // Click off-center target at logical (137.5, 100) = (25%, 25%) of fitted stage
                return {
                    clickX: fittedLeft + fittedW * 0.25,
                    clickY: fittedTop + fittedH * 0.25,
                };
            });
            await page.mouse.move(boxInfo.clickX, boxInfo.clickY);
            await page.mouse.down();
            await page.mouse.up();
            const objFitResult = await page.evaluate(() => {
                const p = window.__pObjFit;
                p.stepFrame(undefined, { render: true });
                const evs = p.getRecordedEvents(0, 0);
                const md = evs.find((e) => e.event.kind === "mouse_down");
                p.remove();
                return {
                    foundMouseDown: Boolean(md),
                    x: md ? md.event.x : -999,
                    y: md ? md.event.y : -999,
                };
            });

            // (b) Real DOM EditText + TextControl capture (Backspace, ArrowLeft, Delete, Enter)
            await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.style.width = "550px";
                p.style.height = "400px";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 6060n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                });
                await p.load({ url: "/swfs/avm2/textfield_input_events/test.swf" });
                const canvas = p.shadowRoot?.querySelector("canvas");
                canvas.focus();
                window.__pEdit = p;
            });
            await page.keyboard.type("ab");
            await page.keyboard.press("Backspace");
            await page.keyboard.press("ArrowLeft");
            await page.keyboard.press("Delete");
            await page.keyboard.press("Enter");
            await page.keyboard.press("Control+a");
            await page.keyboard.press("Control+c");
            await page.keyboard.press("Control+v");
            const editResult = await page.evaluate(() => {
                const p = window.__pEdit;
                p.stepFrame(undefined, { render: true });
                const evs = p.getRecordedEvents(0, 0);
                const tcCodes = evs
                    .filter((e) => e.event.kind === "text_control")
                    .map((e) => e.event.code);
                const tiCount = evs.filter((e) => e.event.kind === "text_input").length;
                const logicalHash = p.getLogicalStateHash();
                p.remove();
                return { tcCodes, tiCount, logicalHash };
            });

            // (c) Live rAF loop + setPlaybackSpeed bounds + takeOverReplay -> seekReplay -> playReplay
            const liveAndStateRes = await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                // bitmapdata_draw/test.swf has native stage dimensions 550x600; match native size so
                // DPR=1 backing canvas isn't downscaled below soft renderFrameRgba dimensions.
                p.style.width = "550px";
                p.style.height = "600px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 7070n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                });
                await p.load({ url: "/swfs/avm2/bitmapdata_draw/test.swf" });

                let badSpeedThrew = 0;
                for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
                    try {
                        p.setPlaybackSpeed(bad);
                    } catch (e) {
                        if (e instanceof RangeError) badSpeedThrew++;
                    }
                }
                p.setPlaybackSpeed(999);
                const clampedHigh = p.getPlaybackSpeed();
                p.setPlaybackSpeed(2);
                p.play();
                await new Promise((r) => setTimeout(r, 120));
                p.pause();
                const framesAfterLivePlay = p.getFrameIndex();
                if (framesAfterLivePlay < 4) {
                    p.stepFrames(4 - framesAfterLivePlay, { renderLastOnly: false });
                }

                // Export replay, seek, takeOverReplay, then seekReplay again -> takenOver must reset to false!
                const rp = await p.exportReplay();
                await p.loadReplay(rp);
                await p.seekReplay(2);
                p.takeOverReplay();
                const takenOverBefore = p.getReplayState().takenOver;
                await p.seekReplay(1);
                const takenOverAfterSeek = p.getReplayState().takenOver;
                p.playReplay();
                const playingAfterReSeek = p.getReplayState().playing;
                p.pauseReplay();

                // SoftCanvas renderFrameRgba vs Shadow DOM Canvas2D pixel check
                const detCanvas = p.shadowRoot?.querySelector("canvas");
                const probe = document.createElement("canvas");
                probe.width = detCanvas.width;
                probe.height = detCanvas.height;
                const pctx = probe.getContext("2d");
                pctx.drawImage(detCanvas, 0, 0);
                const c2dPixels = pctx.getImageData(0, 0, probe.width, probe.height).data;
                const soft = await p.renderFrameRgba();
                let c2dNonEmpty = false;
                let softNonEmpty = false;
                for (let i = 0; i < soft.rgba.length; i += 4) {
                    if (c2dPixels[i + 3] > 0) c2dNonEmpty = true;
                    if (soft.rgba[i + 3] > 0) softNonEmpty = true;
                    if (c2dNonEmpty && softNonEmpty) break;
                }
                p.remove();
                return {
                    badSpeedThrew,
                    clampedHigh,
                    framesAfterLivePlay,
                    takenOverBefore,
                    takenOverAfterSeek,
                    playingAfterReSeek,
                    dimsMatch: soft.width === probe.width && soft.height === probe.height,
                    c2dNonEmpty,
                    softNonEmpty,
                };
            });

            // (d) Audio PCM digest parity on real audio stream SWF
            const audioRes = await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.style.width = "550px";
                p.style.height = "400px";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 8080n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                });
                await p.load({ url: "/swfs/audio/stream_incomplete_loop/test.swf" });
                p.stepFrames(24, { renderLastOnly: false, playAudio: false });
                const digests = p.getLastFrameDigests();
                p.remove();
                return {
                    audioDigest: digests ? digests.audioDigest : "",
                    frameIndex: digests ? digests.frameIndex : -1,
                };
            });

            // (e) Side-by-side multi-instance concurrency check (zero cross-talk)
            const concRes = await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p1 = window.RufflePlayer.newest().createPlayer();
                const p2 = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(p1);
                mount.appendChild(p2);
                const c = {
                    seed: 9191n,
                    startEpochMs: 1_700_000_000_000,
                    fixedFps: 60,
                };
                p1.configureDeterminism(c);
                p2.configureDeterminism(c);
                await Promise.all([
                    p1.load({ url: "/swfs/avm2/bitmapdata_draw/test.swf" }),
                    p2.load({ url: "/swfs/avm2/bitmapdata_draw/test.swf" }),
                ]);
                // Step out of lockstep interleaved
                p1.stepFrames(3, { renderLastOnly: false });
                p2.stepFrames(1, { renderLastOnly: false });
                p2.stepFrames(5, { renderLastOnly: false });
                p1.stepFrames(3, { renderLastOnly: false });
                const sameState = p1.getStateHash() === p2.getStateHash();
                const sameLogical = p1.getLogicalStateHash() === p2.getLogicalStateHash();
                p1.remove();
                p2.remove();
                return { sameState, sameLogical };
            });

            return { objFitResult, editResult, liveAndStateRes, audioRes, concRes };
        });

        assert.strictEqual(t4.objFitResult.foundMouseDown, true, `[${engine}] object-fit mouse_down missing`);
        assert.ok(
            Math.abs(t4.objFitResult.x - 137.5) <= 2.5 && Math.abs(t4.objFitResult.y - 100) <= 2.5,
            `[${engine}] object-fit + border/padding off-center pointer mismatch: got (${t4.objFitResult.x}, ${t4.objFitResult.y}), expected (137.5, 100)`,
        );
        assert.strictEqual(t4.editResult.tiCount, 2, `[${engine}] EditText text_input count expected 2`);
        for (const code of [20, 0, 23, 22, 16, 17, 18]) {
            assert.ok(
                t4.editResult.tcCodes.includes(code),
                `[${engine}] EditText missing TextControl code ${code} (got ${JSON.stringify(t4.editResult.tcCodes)})`,
            );
        }
        textEditHashesByBrowser[engine] = t4.editResult.logicalHash;

        assert.strictEqual(t4.liveAndStateRes.badSpeedThrew, 4, `[${engine}] setPlaybackSpeed must throw RangeError on invalid values`);
        assert.strictEqual(t4.liveAndStateRes.clampedHigh, 16, `[${engine}] setPlaybackSpeed must clamp upper bound to 16`);
        assert.ok(t4.liveAndStateRes.framesAfterLivePlay >= 1, `[${engine}] live rAF play() did not advance frames`);
        assert.strictEqual(t4.liveAndStateRes.takenOverBefore, true, `[${engine}] takeOverReplay() did not set takenOver`);
        assert.strictEqual(t4.liveAndStateRes.takenOverAfterSeek, false, `[${engine}] seekReplay() after takeOverReplay() must clear takenOver`);
        assert.strictEqual(t4.liveAndStateRes.playingAfterReSeek, true, `[${engine}] playReplay() must work after seekReplay()`);
        assert.strictEqual(t4.liveAndStateRes.dimsMatch, true, `[${engine}] SoftCanvas vs Canvas2D dimensions mismatch`);
        assert.strictEqual(t4.liveAndStateRes.c2dNonEmpty && t4.liveAndStateRes.softNonEmpty, true, `[${engine}] painted canvas pixels empty`);

        assert.strictEqual(t4.audioRes.frameIndex, 24, `[${engine}] audio SWF frameIndex mismatch`);
        assert.ok(
            t4.audioRes.audioDigest.length === 16 && t4.audioRes.audioDigest !== "0000000000000000",
            `[${engine}] expected non-zero audioDigest on stream_incomplete_loop, got ${t4.audioRes.audioDigest}`,
        );
        audioDigestsByBrowser[engine] = t4.audioRes.audioDigest;

        assert.strictEqual(t4.concRes.sameState, true, `[${engine}] concurrent players raw state hash diverged`);
        assert.strictEqual(t4.concRes.sameLogical, true, `[${engine}] concurrent players logical hash diverged`);
        console.log(
            `  [${engine}] DOM object-fit (${t4.objFitResult.x.toFixed(1)},${t4.objFitResult.y.toFixed(1)}), EditText TextControl, live rAF loop, audioDigest=${t4.audioRes.audioDigest}, concurrency OK`,
        );
    }
    assert.strictEqual(
        new Set(Object.values(audioDigestsByBrowser)).size,
        1,
        `Audio PCM digest must match across browsers: ${JSON.stringify(audioDigestsByBrowser)}`,
    );
    assert.strictEqual(
        new Set(Object.values(textEditHashesByBrowser)).size,
        1,
        `EditText TextControl logical hash must match across browsers: ${JSON.stringify(textEditHashesByBrowser)}`,
    );

    // Optional Tier 3 local real-game corpus soak (`--corpus=/path/to/games --soak-frames=3600`)
    if (CORPUS_DIR) {
        const corpusSwfs = [];
        const walk = (dir) => {
            for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                const full = path.join(dir, entry.name);
                if (entry.isDirectory()) walk(full);
                else if (entry.name.toLowerCase().endsWith(".swf")) {
                    corpusSwfs.push(path.relative(CORPUS_DIR, full));
                }
            }
        };
        walk(CORPUS_DIR);
        corpusSwfs.sort();
        console.log(`\n=== Tier 3 External Corpus Browser Soak (${corpusSwfs.length} SWFs, ${SOAK_FRAMES} frames) ===`);
        for (const rel of corpusSwfs) {
            const url = "/corpus/" + rel.split(path.sep).map(encodeURIComponent).join("/");
            const digests = {};
            for (const engine of BROWSERS) {
                const r = await runInBrowser(engine, "/", async (page) => {
                    return await page.evaluate(async ({ url, frames }) => {
                        const mount = document.getElementById("mount");
                        mount.innerHTML = "";
                        const p = window.RufflePlayer.newest().createPlayer();
                        mount.appendChild(p);
                        p.configureDeterminism({
                            seed: 1337n,
                            startEpochMs: 1_710_000_000_000,
                            fixedFps: 60,
                        });
                        await p.load({ url });
                        p.stepFrames(frames, { renderLastOnly: true });
                        const mem = p.getMemoryStats();
                        const hash = p.getLogicalStateHash();
                        const stateHash = p.getStateHash();
                        const save = await p.saveStateDelta({ includeRecipe: false });
                        p.remove();
                        return {
                            hash,
                            stateHash,
                            wasmBytes: mem.wasmBytes,
                            dirtyPages: mem.dirtyPages,
                            deltaBytes: save.byteLength,
                        };
                    }, { url, frames: SOAK_FRAMES });
                });
                digests[engine] = r.hash;
                console.log(
                    `  [${engine}] ${rel}: logical=${r.hash}, wasm=${(r.wasmBytes / 1048576).toFixed(1)}MB, dirtyPages=${r.dirtyPages}, delta=${r.deltaBytes}B`,
                );
            }
            assert.strictEqual(
                new Set(Object.values(digests)).size,
                1,
                `Corpus SWF ${rel} diverged across browsers: ${JSON.stringify(digests)}`,
            );
        }
    }

    // 5. Automated Visual Diff Oracle: SoftCanvas (renderFrameRgba) vs Live Browser Canvas2D
    console.log(`\n=== Section 5: Automated Visual Diff Oracle (SoftCanvas vs Live Canvas2D) ===`);
    const VISUAL_ORACLE_SWFS = [
        { rel: "avm1/color/test.swf", ticks: 1, minPsnr: 26.0, maxMae: 4.0 },
        { rel: "avm1/mask_with_drawing/test.swf", ticks: 1, minPsnr: 22.0, maxMae: 5.0 },
        // HTML5 Canvas2D gradients natively support pad spread + sRGB only, whereas SoftCanvas
        // implements Flash reflect/repeat spread & linearRGB (measured ~19.45 dB / MAE 6.25).
        { rel: "avm1/movieclip_begin_gradient_fill/test.swf", ticks: 1, minPsnr: 17.5, maxMae: 9.0 },
        { rel: "avm2/bitmapdata_colortransform/test.swf", ticks: 1, minPsnr: 26.0, maxMae: 4.0 },
        { rel: "avm2/bitmapdata_draw_masks/test.swf", ticks: 1, minPsnr: 22.0, maxMae: 6.0 },
        { rel: "avm2/graphics_gradients/test.swf", ticks: 1, minPsnr: 17.5, maxMae: 12.0 },
        { rel: "avm2/displayobject_blendmode/test.swf", ticks: 1, minPsnr: 18.0, maxMae: 12.0 },
    ];
    const visualSoftHashesByBrowser = {};
    for (const engine of BROWSERS) {
        const res = await runInBrowser(engine, "/", async (page) => {
            return await page.evaluate(async (cases) => {
                const fnv = (u8) => {
                    let h = 2166136261 >>> 0;
                    for (let i = 0; i < u8.length; i++) {
                        h ^= u8[i];
                        h = Math.imul(h, 16777619) >>> 0;
                    }
                    return h.toString(16).padStart(8, "0");
                };
                const results = [];
                const mount = document.getElementById("mount");
                for (const c of cases) {
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    p.style.width = "550px";
                    p.style.height = "400px";
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0x564953550001n,
                        startEpochMs: 1_700_000_000_000,
                        fixedFps: 60,
                    });
                    await p.load({ url: "/swfs/" + c.rel });
                    for (let t = 0; t < c.ticks; t++) {
                        p.stepFrame([], { render: true, playAudio: false });
                    }
                    // Snapshot live GPU/2D canvas synchronously right after stepFrame (before any
                    // async boundary allows the WebGL2 drawing buffer to be cleared by compositor).
                    const canvas = p.shadowRoot.querySelector("canvas");
                    const rawCanvas = document.createElement("canvas");
                    rawCanvas.width = canvas.width;
                    rawCanvas.height = canvas.height;
                    const rawCtx = rawCanvas.getContext("2d", { willReadFrequently: true });
                    rawCtx.drawImage(canvas, 0, 0);
                    const soft = await p.renderFrameRgba();
                    let live;
                    if (rawCanvas.width === soft.width && rawCanvas.height === soft.height) {
                        live = rawCtx.getImageData(0, 0, rawCanvas.width, rawCanvas.height);
                    } else {
                        const scaled = document.createElement("canvas");
                        scaled.width = soft.width;
                        scaled.height = soft.height;
                        const sctx = scaled.getContext("2d", { willReadFrequently: true });
                        sctx.imageSmoothingEnabled = true;
                        sctx.imageSmoothingQuality = "high";
                        sctx.drawImage(rawCanvas, 0, 0, soft.width, soft.height);
                        live = sctx.getImageData(0, 0, soft.width, soft.height);
                    }
                    const a = soft.rgba;
                    const b = live.data;
                    let sumAbs = 0;
                    let sumSq = 0;
                    let mismatch = 0;
                    const len = Math.min(a.length, b.length);
                    for (let i = 0; i < len; i += 4) {
                        let m = 0;
                        for (let k = 0; k < 4; k++) {
                            const d = Math.abs(a[i + k] - b[i + k]);
                            sumAbs += d;
                            sumSq += d * d;
                            if (d > m) m = d;
                        }
                        if (m > 16) mismatch++;
                    }
                    const mae = sumAbs / Math.max(1, len);
                    const mse = sumSq / Math.max(1, len);
                    const psnr = mse === 0 ? 99.9 : 10 * Math.log10((255 * 255) / mse);
                    results.push({
                        rel: c.rel,
                        w: soft.width,
                        h: soft.height,
                        cw: canvas.width,
                        ch: canvas.height,
                        psnr,
                        mae,
                        mismatchPct: (mismatch * 100) / Math.max(1, len / 4),
                        softFnv: fnv(a),
                    });
                    p.remove();
                }
                return results;
            }, VISUAL_ORACLE_SWFS);
        });
        visualSoftHashesByBrowser[engine] = res.map((r) => `${r.rel}:${r.softFnv}`);
        const visualFailures = [];
        for (let i = 0; i < res.length; i++) {
            const r = res[i];
            const c = VISUAL_ORACLE_SWFS[i];
            console.log(
                `    [${engine}] ${r.rel}: ${r.w}x${r.h} PSNR=${r.psnr.toFixed(2)}dB MAE=${r.mae.toFixed(2)} >16px=${r.mismatchPct.toFixed(2)}% soft=${r.softFnv}`,
            );
            assert.ok(r.cw >= r.w, `[${engine}] ${r.rel} canvas width ${r.cw} < stage ${r.w}`);
            assert.ok(r.ch >= r.h, `[${engine}] ${r.rel} canvas height ${r.ch} < stage ${r.h}`);
            const aspectDiff = Math.abs(r.cw / r.ch - r.w / r.h);
            assert.ok(
                aspectDiff < 0.02,
                `[${engine}] ${r.rel} canvas aspect ${r.cw}x${r.ch} diverged from stage ${r.w}x${r.h}`,
            );
            if (r.psnr < c.minPsnr || r.mae > c.maxMae) {
                visualFailures.push(
                    `[${engine}] ${r.rel} SoftCanvas vs Canvas2D diverged: PSNR=${r.psnr.toFixed(2)}dB (min ${c.minPsnr}), MAE=${r.mae.toFixed(2)} (max ${c.maxMae})`,
                );
            }
        }
        assert.strictEqual(visualFailures.length, 0, visualFailures.join("; "));
        console.log(
            `  [${engine}] Visual oracle OK (${res.length} SWFs; min PSNR=${Math.min(...res.map((r) => r.psnr)).toFixed(1)}dB, max MAE=${Math.max(...res.map((r) => r.mae)).toFixed(2)})`,
        );
    }
    const baseVis = visualSoftHashesByBrowser[BROWSERS[0]];
    for (const engine of BROWSERS.slice(1)) {
        assert.deepStrictEqual(
            visualSoftHashesByBrowser[engine],
            baseVis,
            `SoftCanvas RGBA must be bit-identical across ${BROWSERS[0]} and ${engine}`,
        );
    }

    // 5b. HiDPI (2x DPR) Visual Parity Gate: Standard Ruffle (wgpu) vs Deterministic Web (wgpu-webgl presenter)
    console.log(
        `\n=== Section 5b: HiDPI (2x DPR) Standard Ruffle vs Deterministic Web Visual Parity (${primaryEngine}) ===`,
    );
    const HIDPI_PARITY_SWFS = [
        { rel: "avm1/color/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "avm1/mask_with_drawing/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/cache_as_bitmap/drawing_api/test.swf", ticks: 3, minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/filters/glow/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/filters/drop_shadow/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/filters/blur_scales_with_screen/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/filters/bevel/test.swf", minPsnr: 45.0, maxMae: 0.5 },
        { rel: "visual/filters/color_matrix/test.swf", minPsnr: 45.0, maxMae: 0.5 },
    ];
    await runInBrowser(
        primaryEngine,
        "/",
        async (page) => {
            const parityFailures = [];
            for (const c of HIDPI_PARITY_SWFS) {
                // 1. Render Deterministic Web at exact stage CSS size x 2x DPR
                const det = await page.evaluate(async ({ rel, ticks }) => {
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    p.style.display = "block";
                    p.style.width = "550px";
                    p.style.height = "400px";
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0x484944500001n,
                        startEpochMs: 1_700_000_000_000,
                        fixedFps: 60,
                    });
                    await p.load({ url: "/swfs/" + rel });
                    const meta = p.metadata;
                    const w = Math.max(1, Math.round(meta?.width || 550));
                    const h = Math.max(1, Math.round(meta?.height || 400));
                    p.style.width = `${w}px`;
                    p.style.height = `${h}px`;
                    await new Promise((r) => requestAnimationFrame(r));
                    await new Promise((r) => requestAnimationFrame(r));
                    for (let t = 0; t < ticks; t++) {
                        p.stepFrame([], { render: t === ticks - 1, playAudio: false });
                    }
                    const canvas = p.shadowRoot?.querySelector("canvas");
                    const cw = canvas?.width ?? 0;
                    const ch = canvas?.height ?? 0;
                    const rect = p.getBoundingClientRect();
                    return {
                        w,
                        h,
                        cw,
                        ch,
                        clip: { x: rect.left, y: rect.top, width: w, height: h },
                    };
                }, { rel: c.rel, ticks: c.ticks ?? 1 });
                const detPng = await page.screenshot({ clip: det.clip });
                await page.evaluate(() => {
                    const m = document.getElementById("mount");
                    if (m) m.innerHTML = "";
                });
                assert.strictEqual(
                    det.cw,
                    det.w * 2,
                    `[HiDPI] ${c.rel} det canvas width ${det.cw} !== ${det.w * 2}`,
                );
                assert.strictEqual(
                    det.ch,
                    det.h * 2,
                    `[HiDPI] ${c.rel} det canvas height ${det.ch} !== ${det.h * 2}`,
                );

                // 2. Render Standard Ruffle (upstream wgpu) at identical CSS size x 2x DPR
                const clip = await page.evaluate(async ({ rel, w, h }) => {
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    p.style.display = "block";
                    p.style.width = `${w}px`;
                    p.style.height = `${h}px`;
                    mount.appendChild(p);
                    await p.load({
                        url: "/swfs/" + rel,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                        allowNetworking: "none",
                    });
                    const sr = p.shadowRoot;
                    if (sr) {
                        const style = document.createElement("style");
                        style.textContent =
                            ":host > :not(#container), #container > :not(canvas), #hardware-acceleration-modal, .modal { display: none !important; }";
                        sr.appendChild(style);
                        const closeBtn = sr.querySelector(".close-modal");
                        if (closeBtn instanceof HTMLElement) {
                            closeBtn.click();
                        }
                    }
                    for (let i = 0; i < 12; i++) {
                        await new Promise((r) => requestAnimationFrame(r));
                    }
                    p.pause();
                    const rect = p.getBoundingClientRect();
                    return { x: rect.left, y: rect.top, width: w, height: h };
                }, { rel: c.rel, w: det.w, h: det.h });

                const stdPng = await page.screenshot({ clip });
                await page.evaluate(() => {
                    const m = document.getElementById("mount");
                    if (m) m.innerHTML = "";
                });
                const diff = await page.evaluate(
                    async ([detUrl, stdB64]) => {
                        const load = (src) =>
                            new Promise((res, rej) => {
                                const img = new Image();
                                img.onload = () => res(img);
                                img.onerror = rej;
                                img.src = src;
                            });
                        const [i1, i2] = await Promise.all([
                            load(detUrl),
                            load("data:image/png;base64," + stdB64),
                        ]);
                        const w = Math.min(i1.width, i2.width);
                        const h = Math.min(i1.height, i2.height);
                        const pix = (img) => {
                            const cv = document.createElement("canvas");
                            cv.width = w;
                            cv.height = h;
                            const cx = cv.getContext("2d");
                            cx.drawImage(img, 0, 0);
                            return cx.getImageData(0, 0, w, h).data;
                        };
                        const p1 = pix(i1);
                        const p2 = pix(i2);
                        let sumAbs = 0;
                        let sumSq = 0;
                        let gt8 = 0;
                        let minX = w, maxX = -1, minY = h, maxY = -1;
                        const samples = [];
                        const n = w * h;
                        for (let idx = 0; idx < n; idx++) {
                            const i = idx * 4;
                            const dr = Math.abs(p1[i] - p2[i]);
                            const dg = Math.abs(p1[i + 1] - p2[i + 1]);
                            const db = Math.abs(p1[i + 2] - p2[i + 2]);
                            const md = Math.max(dr, dg, db);
                            if (md > 8) {
                                gt8++;
                                const x = idx % w;
                                const y = (idx / w) | 0;
                                if (x < minX) minX = x;
                                if (x > maxX) maxX = x;
                                if (y < minY) minY = y;
                                if (y > maxY) maxY = y;
                                if (samples.length < 5) {
                                    samples.push(
                                        `(${x},${y}) det=[${p1[i]},${p1[i + 1]},${p1[i + 2]}] std=[${p2[i]},${p2[i + 1]},${p2[i + 2]}]`,
                                    );
                                }
                            }
                            sumAbs += (dr + dg + db) / 3;
                            sumSq += (dr * dr + dg * dg + db * db) / 3;
                        }
                        const mse = sumSq / Math.max(1, n);
                        return {
                            w,
                            h,
                            psnr: mse === 0 ? 99.9 : 10 * Math.log10((255 * 255) / mse),
                            mae: sumAbs / Math.max(1, n),
                            gt8Pct: (gt8 * 100) / Math.max(1, n),
                            bbox: maxX >= 0 ? `[${minX}..${maxX},${minY}..${maxY}]` : "none",
                            samples,
                        };
                    },
                    ["data:image/png;base64," + detPng.toString("base64"), stdPng.toString("base64")],
                );
                console.log(
                    `    [${primaryEngine} 2x HiDPI] ${c.rel}: ${diff.w}x${diff.h} PSNR=${diff.psnr.toFixed(2)}dB MAE=${diff.mae.toFixed(2)} >8px=${diff.gt8Pct.toFixed(2)}% bbox=${diff.bbox}${diff.samples.length ? " samples=" + diff.samples.join(" | ") : ""}`,
                );
                if (diff.psnr < c.minPsnr || diff.mae > c.maxMae) {
                    parityFailures.push(
                        `[HiDPI] ${c.rel} Standard Ruffle vs Deterministic Web diverged: PSNR=${diff.psnr.toFixed(2)}dB (min ${c.minPsnr}), MAE=${diff.mae.toFixed(2)} (max ${c.maxMae})`,
                    );
                }
            }
            assert.strictEqual(parityFailures.length, 0, parityFailures.join("; "));
        },
        { viewport: { width: 800, height: 700 }, deviceScaleFactor: 2 },
    );

    // 6. Native (x86_64/ARM64) vs Browser wasm32 3-Way Cross-Target Bit-Exact Hash Parity
    if (COMPARE_NATIVE_HASHES || EXPORT_WASM_HASHES) {
        const refPath = COMPARE_NATIVE_HASHES ? path.resolve(COMPARE_NATIVE_HASHES) : null;
        const refManifest = refPath ? JSON.parse(fs.readFileSync(refPath, "utf8")) : null;
        const targetCases = refManifest
            ? refManifest.results.map((r) => ({
                  swf: r.swf,
                  frames: r.frames,
                  load_siblings: Boolean(r.load_siblings),
              }))
            : [
                  { swf: "avm1/mouse_events/test.swf", frames: 20, load_siblings: false },
                  { swf: "avm2/dictionary_foreach/test.swf", frames: 20, load_siblings: false },
                  { swf: "avm2/bitmapdata_colortransform/test.swf", frames: 12, load_siblings: false },
                  { swf: "avm2/bitmapdata_draw/test.swf", frames: 12, load_siblings: false },
              ];

        const casePayloads = targetCases.map((tc) => {
            const fullPath = path.join(SWF_ROOT, tc.swf);
            const swfBytes = fs.readFileSync(fullPath);
            const siblings = {};
            if (tc.load_siblings) {
                const dir = path.dirname(fullPath);
                for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
                    if (!entry.isFile()) continue;
                    const name = entry.name;
                    if (
                        path.join(dir, name) === fullPath ||
                        name === "test.toml" ||
                        name.startsWith("output") ||
                        name.startsWith("expected") ||
                        name.endsWith(".as") ||
                        name.endsWith(".fla") ||
                        name.endsWith(".md")
                    ) {
                        continue;
                    }
                    siblings[name] = fs.readFileSync(path.join(dir, name)).toString("base64");
                }
            }
            return {
                swf: tc.swf,
                frames: tc.frames,
                load_siblings: tc.load_siblings,
                swfB64: swfBytes.toString("base64"),
                siblingsB64: siblings,
            };
        });

        console.log(
            `\n=== Section 6: Cross-Target Native vs wasm32 Bit-Exact Hash Parity (${casePayloads.length} SWFs) ===`,
        );
        const wasmEngine = BROWSERS[0];
        const wasmResults = await runInBrowser(wasmEngine, "/", async (page) => {
            return await page.evaluate(async (items) => {
                const b64ToU8 = (b64) => {
                    const bin = atob(b64);
                    const out = new Uint8Array(bin.length);
                    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
                    return out;
                };
                const fnv = (u8) => {
                    let h = 2166136261 >>> 0;
                    for (let i = 0; i < u8.length; i++) {
                        h ^= u8[i];
                        h = Math.imul(h, 16777619) >>> 0;
                    }
                    return h.toString(16).padStart(8, "0");
                };
                const scriptedInputs = (f) => {
                    switch (f) {
                        case 1:
                            return [
                                { kind: "focus_gained" },
                                { kind: "mouse_move", x: 120.5, y: 80.25 },
                                { kind: "mouse_down", x: 120.5, y: 80.25, button: 0 },
                            ];
                        case 2:
                            return [{ kind: "mouse_up", x: 120.5, y: 80.25, button: 0 }];
                        case 3:
                            return [
                                { kind: "key_down", code: "KeyA", key: "a", location: 0 },
                                { kind: "text_input", codepoint: 97 },
                                { kind: "text_input", codepoint: 98 },
                                { kind: "text_input", codepoint: 99 },
                            ];
                        case 4:
                            return [
                                { kind: "key_up", code: "KeyA", key: "a", location: 0 },
                                { kind: "text_control", code: 20 },
                                { kind: "text_control", code: 0 },
                                { kind: "text_control", code: 16 },
                                { kind: "text_control", code: 17 },
                                { kind: "text_control", code: 18 },
                                { kind: "text_control", code: 22 },
                            ];
                        case 6:
                            return [
                                { kind: "mouse_wheel", delta_lines: -3.0 },
                                { kind: "key_down", code: "ArrowRight", key: "ArrowRight", location: 0 },
                            ];
                        case 8:
                            return [
                                { kind: "key_up", code: "ArrowRight", key: "ArrowRight", location: 0 },
                                { kind: "mouse_move", x: 260.0, y: 180.0 },
                            ];
                        default:
                            return [];
                    }
                };
                const mount = document.getElementById("mount");
                const rows = [];
                for (const item of items) {
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    mount.appendChild(p);
                    const virtualAssets = {};
                    for (const [k, v] of Object.entries(item.siblingsB64)) {
                        virtualAssets[k] = b64ToU8(v);
                    }
                    p.configureDeterminism({
                        seed: 0x544945520001n,
                        startEpochMs: 1_710_000_000_000,
                        fixedFps: 60,
                        timezoneOffsetSecs: -18_000,
                        maxTimeoutChecks: 2_000,
                        ...(Object.keys(virtualAssets).length > 0 ? { virtualAssets } : {}),
                    });
                    await p.load({ data: b64ToU8(item.swfB64) });
                    const traces = [];
                    p.traceObserver = (msg) => {
                        if (traces.length < 4096) {
                            traces.push(msg);
                        }
                    };
                    for (let f = 0; f < item.frames; f++) {
                        p.stepFrame(scriptedInputs(f), {
                            render: f + 1 === item.frames,
                            playAudio: false,
                        });
                    }
                    p.traceObserver = null;
                    const traceBytes = new TextEncoder().encode(traces.join("\n"));
                    const digests = p.getLastFrameDigests();
                    const { rgba } = await p.renderFrameRgba();
                    rows.push({
                        swf: item.swf,
                        frames: item.frames,
                        logical_state_hash: p.getLogicalStateHash(),
                        render_digest: digests ? digests.renderDigest : "0000000000000000",
                        audio_digest: digests ? digests.audioDigest : "0000000000000000",
                        rgba_fnv1a: fnv(rgba),
                        trace_count: traces.length,
                        trace_fnv1a: fnv(traceBytes),
                    });
                    p.remove();
                }
                return rows;
            }, casePayloads);
        });

        if (EXPORT_WASM_HASHES) {
            const outPath = path.resolve(EXPORT_WASM_HASHES);
            fs.writeFileSync(
                outPath,
                JSON.stringify(
                    {
                        arch: "wasm32",
                        browser: wasmEngine,
                        count: wasmResults.length,
                        results: wasmResults,
                    },
                    null,
                    2,
                ),
            );
            console.log(`  Exported ${wasmResults.length} wasm32 hashes to ${outPath}`);
        }

        if (refManifest) {
            const mismatches = [];
            for (let i = 0; i < refManifest.results.length; i++) {
                const nat = refManifest.results[i];
                const wasm = wasmResults[i];
                assert.strictEqual(nat.swf, wasm.swf);
                const compareKeys = [
                    "logical_state_hash",
                    "render_digest",
                    "audio_digest",
                    "rgba_fnv1a",
                    "trace_count",
                    "trace_fnv1a",
                ];
                for (const k of compareKeys) {
                    assert.ok(k in nat, `${nat.swf}: native manifest missing required key "${k}"`);
                    assert.ok(k in wasm, `${wasm.swf}: wasm result missing required key "${k}"`);
                }
                if (nat.expect_nonzero_traces) {
                    assert.ok(
                        nat.trace_count > 0 && wasm.trace_count > 0,
                        `${nat.swf}: expected non-zero traces (native=${nat.trace_count}, wasm=${wasm.trace_count})`,
                    );
                }
                const diffs = compareKeys.filter((k) => nat[k] !== wasm[k]);
                if (diffs.length > 0) {
                    mismatches.push({ swf: nat.swf, diffs, nat, wasm });
                }
            }
            if (mismatches.length > 0) {
                for (const m of mismatches) {
                    console.error(`  MISMATCH ${m.swf}: ${m.diffs.join(", ")}`);
                    for (const k of m.diffs) {
                        console.error(`    ${k}: native(${refManifest.arch})=${m.nat[k]} vs wasm32=${m.wasm[k]}`);
                    }
                }
            }
            assert.strictEqual(
                mismatches.length,
                0,
                `Native (${refManifest.arch}) vs wasm32 (${wasmEngine}) diverged on ${mismatches.length}/${refManifest.results.length} Tier 1 SWFs`,
            );
            console.log(
                `  [${wasmEngine}] 100% bit-exact parity across ALL ${refManifest.results.length} Tier 1 SWFs vs native ${refManifest.arch}!`,
            );
        }
    }

    // 7. Long-Horizon Chaos & Memory-Leak Soak (periodic save/load, rollback, rewind & replay check)
    if (CHAOS_FRAMES > 0) {
        console.log(`\n=== Section 7: Chaos & Memory-Leak Soak (${CHAOS_FRAMES} frames) ===`);
        const chaosEngine = BROWSERS[0];
        const chaosReport = await runInBrowser(chaosEngine, "/", async (page) => {
            return await page.evaluate(async (totalFrames) => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(p);
                const cfg = {
                    seed: 0xc4a05001n,
                    startEpochMs: 1_710_000_000_000,
                    fixedFps: 60,
                    checkpointIntervalFrames: 60,
                };
                p.configureDeterminism(cfg);
                p.enableRollbackBuffer(16, 1);
                await p.load({ url: "/swfs/avm1/mouse_events/test.swf" });

                let warmupWasmBytes = 0;
                let maxShapes = 0;
                let maxBitmaps = 0;
                let saveOps = 0;
                let rollbackOps = 0;

                for (let f = 0; f < totalFrames; f++) {
                    const evs =
                        f % 11 === 0
                            ? [{ kind: "mouse_move", x: (f * 17) % 500, y: (f * 23) % 350 }]
                            : f % 29 === 3
                              ? [{ kind: "mouse_down", x: 150, y: 120, button: 0 }]
                              : f % 29 === 6
                                ? [{ kind: "mouse_up", x: 150, y: 120, button: 0 }]
                                : [];
                    p.stepFrame(evs, { render: f % 10 === 0 || f + 1 === totalFrames, playAudio: false });

                    if (f === Math.min(60, Math.floor(totalFrames / 3))) {
                        warmupWasmBytes = p.getMemoryStats().wasmBytes;
                    }
                    if (f > 20 && f % 75 === 0) {
                        const preHash = p.getLogicalStateHash();
                        const snap = await p.saveStateDelta({ includeRecipe: true });
                        p.stepFrames(3, { renderLastOnly: false, playAudio: false });
                        await p.loadStateDelta(snap);
                        if (p.getLogicalStateHash() !== preHash) {
                            throw new Error(`Chaos save/load diverged at frame ${f}`);
                        }
                        saveOps++;
                    }
                    if (f > 25 && f % 90 === 0) {
                        const cur = p.getFrameIndex();
                        await p.rollbackAndResimulate(
                            cur - 5,
                            { [cur - 4]: [{ kind: "mouse_move", x: 222, y: 144 }] },
                            { renderIntermediate: false },
                        );
                        rollbackOps++;
                    }
                    if (f % 100 === 0) {
                        await p.renderFrameRgba();
                        const m = p.getMemoryStats();
                        maxShapes = Math.max(maxShapes, m.shapeCount);
                        maxBitmaps = Math.max(maxBitmaps, m.bitmapCount);
                    }
                }

                const finalMem = p.getMemoryStats();
                const finalFrame = p.getFrameIndex();
                const finalLogical = p.getLogicalStateHash();
                const { rgba: finalRgba } = await p.renderFrameRgba();
                const replayBlob = await p.exportReplay();
                p.remove();

                // Verify bit-exact replay parity from frame 0 -> finalFrame on a completely fresh player
                const p2 = window.RufflePlayer.newest().createPlayer();
                mount.appendChild(p2);
                p2.configureDeterminism(cfg);
                await p2.load({ url: "/swfs/avm1/mouse_events/test.swf" });
                await p2.loadReplay(replayBlob);
                await p2.seekReplay(finalFrame);
                const replayLogical = p2.getLogicalStateHash();
                const { rgba: replayRgba } = await p2.renderFrameRgba();
                let rgbaDiffs = 0;
                for (let i = 0; i < finalRgba.length; i++) {
                    if (finalRgba[i] !== replayRgba[i]) rgbaDiffs++;
                }
                p2.remove();

                return {
                    finalFrame,
                    finalLogical,
                    replayLogical,
                    rgbaDiffs,
                    replayBytes: replayBlob.byteLength,
                    warmupWasmBytes,
                    finalWasmBytes: finalMem.wasmBytes,
                    maxShapes,
                    maxBitmaps,
                    saveOps,
                    rollbackOps,
                };
            }, CHAOS_FRAMES);
        });
        assert.strictEqual(chaosReport.finalFrame, CHAOS_FRAMES);
        assert.strictEqual(
            chaosReport.replayLogical,
            chaosReport.finalLogical,
            `Chaos soak replay diverged after ${CHAOS_FRAMES} frames`,
        );
        assert.strictEqual(
            chaosReport.rgbaDiffs,
            0,
            `Chaos soak RGBA diverged (${chaosReport.rgbaDiffs} differing bytes)`,
        );
        const memGrowthBytes = chaosReport.finalWasmBytes - chaosReport.warmupWasmBytes;
        assert.ok(
            memGrowthBytes <= 8 * 1024 * 1024,
            `Chaos soak leaked WASM memory: warmup=${chaosReport.warmupWasmBytes}B -> final=${chaosReport.finalWasmBytes}B (+${memGrowthBytes}B)`,
        );
        console.log(
            `  [${chaosEngine}] Chaos soak ${CHAOS_FRAMES}f OK (saves=${chaosReport.saveOps}, rollbacks=${chaosReport.rollbackOps}, replay=${chaosReport.replayBytes}B, wasm=${(chaosReport.finalWasmBytes / 1048576).toFixed(1)}MB, +${(memGrowthBytes / 1024).toFixed(0)}KB post-warmup)`,
        );
    }

    // 8. Cross-Browser Live Rollback Netplay & Mid-Match Drop-In Transfer (Chromium <-> Firefox <-> WebKit)
    if (BROWSERS.length >= 2) {
        console.log(
            `\n=== Section 8: Cross-Browser Live Rollback Netplay & Drop-In Transfer (${BROWSERS.join(" <-> ")}) ===`,
        );
        const netSwfUrl = "/swfs/avm2/textfield_input_events/test.swf";
        const netTotalFrames = 32;
        const netMidFrame = 16;

        // Peer 1 (BROWSERS[0], e.g. Chromium): runs with 3-frame late P2 corrections + exports mid-match save
        const peer1 = await runInBrowser(BROWSERS[0], "/", async (page) => {
            return await page.evaluate(
                async ({ swfUrl, totalFrames, midFrame }) => {
                    const fnv = (u8) => {
                        let h = 2166136261 >>> 0;
                        for (let i = 0; i < u8.length; i++) {
                            h ^= u8[i];
                            h = Math.imul(h, 16777619) >>> 0;
                        }
                        return h.toString(16).padStart(8, "0");
                    };
                    const p1Evs = (f) => {
                        if (f === 2) return [{ kind: "focus_gained" }, { kind: "mouse_down", x: 90.5, y: 60.25, button: 0 }];
                        if (f === 4) return [{ kind: "mouse_up", x: 90.5, y: 60.25, button: 0 }];
                        if (f === 8) return [{ kind: "key_down", code: "KeyX", key: "x", location: 0 }, { kind: "text_input", codepoint: 120 }];
                        if (f === 11) return [{ kind: "key_up", code: "KeyX", key: "x", location: 0 }];
                        if (f === 20) return [{ kind: "key_down", code: "KeyY", key: "y", location: 0 }, { kind: "text_input", codepoint: 121 }];
                        if (f === 23) return [{ kind: "key_up", code: "KeyY", key: "y", location: 0 }];
                        return [];
                    };
                    const p2Evs = (f) => {
                        if (f === 5) return [{ kind: "text_input", codepoint: 49 }];
                        if (f === 10) return [{ kind: "text_input", codepoint: 50 }];
                        if (f === 18) return [{ kind: "text_input", codepoint: 51 }];
                        if (f === 22) return [{ kind: "text_control", code: 20 }];
                        return [];
                    };
                    const truth = (f) => [...p1Evs(f), ...p2Evs(f)];
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const detCfg = {
                        seed: 0x0e7b12345n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps: 60,
                        timezoneOffsetSecs: -18_000,
                    };

                    // Reference oracle: steps authoritative timeline cleanly with zero mispredictions & zero rollbacks
                    const pRef = window.RufflePlayer.newest().createPlayer();
                    mount.appendChild(pRef);
                    pRef.configureDeterminism(detCfg);
                    await pRef.load(swfUrl);
                    for (let f = 0; f < totalFrames; f++) {
                        pRef.stepFrame(truth(f), { render: f + 1 === totalFrames, playAudio: false });
                    }
                    const { rgba: refRgba } = await pRef.renderFrameRgba();
                    const refDigests = pRef.getLastFrameDigests();
                    const refSols = (await pRef.exportSols()).map(([k, v]) => [k, Array.from(v)]);
                    const refOut = {
                        frame: pRef.getFrameIndex(),
                        logical: pRef.getLogicalStateHash(),
                        renderDigest: refDigests?.renderDigest ?? "",
                        audioDigest: refDigests?.audioDigest ?? "",
                        rgbaFnv: fnv(refRgba),
                        sols: refSols,
                    };
                    pRef.remove();

                    const p = window.RufflePlayer.newest().createPlayer();
                    mount.appendChild(p);
                    p.configureDeterminism(detCfg);
                    await p.load(swfUrl);
                    p.enableRollbackBuffer(64, 4);

                    let midSaveB64 = null;
                    for (let f = 0; f < totalFrames; f++) {
                        p.stepFrame(p1Evs(f), { render: f + 1 === totalFrames, playAudio: false });
                        const late = f - 3;
                        if (late >= 0 && p2Evs(late).length > 0) {
                            await p.rollbackAndResimulate(late, { [late]: truth(late) }, { renderFinal: f + 1 === totalFrames });
                        }
                        if (f + 1 === midFrame) {
                            const settle = {};
                            let earliest = midFrame;
                            for (let k = Math.max(0, midFrame - 3); k < midFrame; k++) {
                                if (p2Evs(k).length > 0) {
                                    settle[k] = truth(k);
                                    earliest = Math.min(earliest, k);
                                }
                            }
                            if (Object.keys(settle).length > 0) {
                                await p.rollbackAndResimulate(earliest, settle, { renderFinal: false });
                            }
                            const blob = await p.saveStateDelta({ includeRecipe: true, preserveLiveState: true });
                            let bin = "";
                            for (let i = 0; i < blob.length; i++) bin += String.fromCharCode(blob[i]);
                            midSaveB64 = btoa(bin);
                        }
                    }
                    const tail = {};
                    let earliest = totalFrames;
                    for (let k = Math.max(0, totalFrames - 3); k < totalFrames; k++) {
                        if (p2Evs(k).length > 0) {
                            tail[k] = truth(k);
                            earliest = Math.min(earliest, k);
                        }
                    }
                    if (Object.keys(tail).length > 0) {
                        await p.rollbackAndResimulate(earliest, tail, { renderFinal: true });
                    }
                    const { rgba } = await p.renderFrameRgba();
                    const digests = p.getLastFrameDigests();
                    const sols = (await p.exportSols()).map(([k, v]) => [k, Array.from(v)]);
                    const out = {
                        frame: p.getFrameIndex(),
                        logical: p.getLogicalStateHash(),
                        renderDigest: digests?.renderDigest ?? "",
                        audioDigest: digests?.audioDigest ?? "",
                        rgbaFnv: fnv(rgba),
                        sols,
                        midSaveB64,
                        ref: refOut,
                    };
                    p.remove();
                    return out;
                },
                { swfUrl: netSwfUrl, totalFrames: netTotalFrames, midFrame: netMidFrame },
            );
        });

        // Peer 2 (BROWSERS[1], e.g. Firefox): independent rollback schedule (predicts P1=empty, burst corrections)
        const peer2 = await runInBrowser(BROWSERS[1], "/", async (page) => {
            return await page.evaluate(
                async ({ swfUrl, totalFrames }) => {
                    const fnv = (u8) => {
                        let h = 2166136261 >>> 0;
                        for (let i = 0; i < u8.length; i++) {
                            h ^= u8[i];
                            h = Math.imul(h, 16777619) >>> 0;
                        }
                        return h.toString(16).padStart(8, "0");
                    };
                    const p1Evs = (f) => {
                        if (f === 2) return [{ kind: "focus_gained" }, { kind: "mouse_down", x: 90.5, y: 60.25, button: 0 }];
                        if (f === 4) return [{ kind: "mouse_up", x: 90.5, y: 60.25, button: 0 }];
                        if (f === 8) return [{ kind: "key_down", code: "KeyX", key: "x", location: 0 }, { kind: "text_input", codepoint: 120 }];
                        if (f === 11) return [{ kind: "key_up", code: "KeyX", key: "x", location: 0 }];
                        if (f === 20) return [{ kind: "key_down", code: "KeyY", key: "y", location: 0 }, { kind: "text_input", codepoint: 121 }];
                        if (f === 23) return [{ kind: "key_up", code: "KeyY", key: "y", location: 0 }];
                        return [];
                    };
                    const p2Evs = (f) => {
                        if (f === 5) return [{ kind: "text_input", codepoint: 49 }];
                        if (f === 10) return [{ kind: "text_input", codepoint: 50 }];
                        if (f === 18) return [{ kind: "text_input", codepoint: 51 }];
                        if (f === 22) return [{ kind: "text_control", code: 20 }];
                        return [];
                    };
                    const truth = (f) => [...p1Evs(f), ...p2Evs(f)];
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0x0e7b12345n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps: 60,
                        timezoneOffsetSecs: -18_000,
                    });
                    await p.load(swfUrl);
                    p.enableRollbackBuffer(64, 4);

                    for (let f = 0; f < totalFrames; f++) {
                        p.stepFrame(p2Evs(f), { render: f + 1 === totalFrames, playAudio: false });
                        if ((f + 1) % 6 === 0 || f + 1 === totalFrames) {
                            const corr = {};
                            let earliest = totalFrames;
                            for (let k = Math.max(0, f - 5); k <= f; k++) {
                                if (p1Evs(k).length > 0) {
                                    corr[k] = truth(k);
                                    earliest = Math.min(earliest, k);
                                }
                            }
                            if (Object.keys(corr).length > 0) {
                                await p.rollbackAndResimulate(earliest, corr, { renderFinal: f + 1 === totalFrames });
                            }
                        }
                    }
                    const { rgba } = await p.renderFrameRgba();
                    const digests = p.getLastFrameDigests();
                    const sols = (await p.exportSols()).map(([k, v]) => [k, Array.from(v)]);
                    const out = {
                        frame: p.getFrameIndex(),
                        logical: p.getLogicalStateHash(),
                        renderDigest: digests?.renderDigest ?? "",
                        audioDigest: digests?.audioDigest ?? "",
                        rgbaFnv: fnv(rgba),
                        sols,
                    };
                    p.remove();
                    return out;
                },
                { swfUrl: netSwfUrl, totalFrames: netTotalFrames },
            );
        });

        // First verify Peer 1 (with live rollbacks) matches the zero-rollback reference oracle bit-for-bit
        assert.strictEqual(peer1.frame, peer1.ref.frame);
        assert.strictEqual(peer1.logical, peer1.ref.logical, `${BROWSERS[0]} rollback peer diverged from zero-rollback reference oracle`);
        assert.strictEqual(peer1.renderDigest, peer1.ref.renderDigest, `${BROWSERS[0]} rollback peer renderDigest diverged from reference oracle`);
        assert.strictEqual(peer1.audioDigest, peer1.ref.audioDigest, `${BROWSERS[0]} rollback peer audioDigest diverged from reference oracle`);
        assert.strictEqual(peer1.rgbaFnv, peer1.ref.rgbaFnv, `${BROWSERS[0]} rollback peer RGBA diverged from reference oracle`);
        assert.deepStrictEqual(peer1.sols, peer1.ref.sols);

        assert.strictEqual(peer2.frame, peer1.ref.frame);
        assert.strictEqual(peer2.logical, peer1.ref.logical, `${BROWSERS[0]} vs ${BROWSERS[1]} rollback netplay logical hash diverged`);
        assert.strictEqual(peer2.renderDigest, peer1.ref.renderDigest, `${BROWSERS[0]} vs ${BROWSERS[1]} rollback netplay renderDigest diverged`);
        assert.strictEqual(peer2.audioDigest, peer1.ref.audioDigest, `${BROWSERS[0]} vs ${BROWSERS[1]} rollback netplay audioDigest diverged`);
        assert.strictEqual(peer2.rgbaFnv, peer1.ref.rgbaFnv, `${BROWSERS[0]} vs ${BROWSERS[1]} rollback netplay RGBA diverged`);
        assert.deepStrictEqual(peer2.sols, peer1.ref.sols);

        // Peer 3 (BROWSERS[2] if available, else BROWSERS[1]): drop-in mid-match using Peer 1's save blob + rollback!
        const dropEngine = BROWSERS[2] ?? BROWSERS[1];
        const peer3 = await runInBrowser(dropEngine, "/", async (page) => {
            return await page.evaluate(
                async ({ swfUrl, totalFrames, midFrame, midSaveB64 }) => {
                    const b64ToU8 = (b64) => {
                        const bin = atob(b64);
                        const out = new Uint8Array(bin.length);
                        for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
                        return out;
                    };
                    const fnv = (u8) => {
                        let h = 2166136261 >>> 0;
                        for (let i = 0; i < u8.length; i++) {
                            h ^= u8[i];
                            h = Math.imul(h, 16777619) >>> 0;
                        }
                        return h.toString(16).padStart(8, "0");
                    };
                    const p1Evs = (f) => {
                        if (f === 20) return [{ kind: "key_down", code: "KeyY", key: "y", location: 0 }, { kind: "text_input", codepoint: 121 }];
                        if (f === 23) return [{ kind: "key_up", code: "KeyY", key: "y", location: 0 }];
                        return [];
                    };
                    const p2Evs = (f) => {
                        if (f === 18) return [{ kind: "text_input", codepoint: 51 }];
                        if (f === 22) return [{ kind: "text_control", code: 20 }];
                        return [];
                    };
                    const truth = (f) => [...p1Evs(f), ...p2Evs(f)];
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0x0e7b12345n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps: 60,
                        timezoneOffsetSecs: -18_000,
                    });
                    await p.load(swfUrl);
                    p.enableRollbackBuffer(64, 4);
                    const loadRes = await p.loadStateDelta(b64ToU8(midSaveB64));
                    for (let f = midFrame; f < totalFrames; f++) {
                        const isLast = f + 1 === totalFrames;
                        // Mispredict frame 18 & 22, then roll back at frame 25
                        const evs = f === 18 || f === 22 ? [] : truth(f);
                        p.stepFrame(evs, { render: isLast, playAudio: false });
                        if (f === 25) {
                            await p.rollbackAndResimulate(
                                18,
                                { 18: truth(18), 22: truth(22) },
                                { renderFinal: isLast },
                            );
                        }
                    }
                    const { rgba } = await p.renderFrameRgba();
                    const digests = p.getLastFrameDigests();
                    const sols = (await p.exportSols()).map(([k, v]) => [k, Array.from(v)]);
                    const out = {
                        loadMode: loadRes.mode,
                        frame: p.getFrameIndex(),
                        logical: p.getLogicalStateHash(),
                        renderDigest: digests?.renderDigest ?? "",
                        audioDigest: digests?.audioDigest ?? "",
                        rgbaFnv: fnv(rgba),
                        sols,
                    };
                    p.remove();
                    return out;
                },
                {
                    swfUrl: netSwfUrl,
                    totalFrames: netTotalFrames,
                    midFrame: netMidFrame,
                    midSaveB64: peer1.midSaveB64,
                },
            );
        });

        assert.strictEqual(peer3.loadMode, "fast-delta");
        assert.strictEqual(peer3.frame, peer1.frame);
        assert.strictEqual(peer3.logical, peer1.logical, `${dropEngine} drop-in peer logical hash diverged from ${BROWSERS[0]}`);
        assert.strictEqual(peer3.renderDigest, peer1.renderDigest, `${dropEngine} drop-in peer renderDigest diverged`);
        assert.strictEqual(peer3.audioDigest, peer1.audioDigest, `${dropEngine} drop-in peer audioDigest diverged`);
        assert.strictEqual(peer3.rgbaFnv, peer1.rgbaFnv, `${dropEngine} drop-in peer RGBA diverged`);
        assert.deepStrictEqual(peer3.sols, peer1.sols);
        console.log(
            `  [PASS] Cross-browser rollback netplay (${BROWSERS[0]} ref/rb <-> ${BROWSERS[1]} rb) + mid-match fast-delta drop-in (${dropEngine}): 100% bit-exact (logical=${peer1.logical}, rgba=${peer1.rgbaFnv})`,
        );
    }

    // 5. Normal non-deterministic <ruffle-player> sanity check in every browser engine
    console.log(`\n=== Normal Non-Deterministic <ruffle-player> Check ===`);
    for (const engine of BROWSERS) {
        const res = await runInBrowser(engine, "/", async (page) => {
            return await page.evaluate(() =>
                window.__bootNormal("/swfs/avm1/mouse_events/test.swf"),
            );
        });
        assert.strictEqual(res.loaded, true);
        assert.strictEqual(res.hasShadow, true);
        console.log(
            `  [${engine}] Normal <ruffle-player> loaded cleanly with zero errors`,
        );
    }

    // 6. Real-Browser Smoothness & Upstream Ruffle Parity Gate (Chromium)
    //    Measures real wall-clock rAF smoothness, frame pacing (p50/p95/max),
    //    getStateHash() latency, and live rollback+render throughput side-by-side
    //    against standard upstream <ruffle-player> on identical SWFs.
    console.log(
        `\n=== Real-Browser Smoothness & Upstream Ruffle Parity Gate (${primaryEngine}) ===`,
    );
    const SMOOTHNESS_SWFS = [
        {
            name: "visual/heavy_tesselation@60fps",
            url: "/swfs/visual/simple_shapes/heavy_tesselation/test.swf",
            fixedFps: 60,
            rollbackInterval: 15,
        },
        {
            name: "visual/heavy_tesselation@31fps",
            url: "/swfs/visual/simple_shapes/heavy_tesselation/test.swf",
            fixedFps: 31,
            rollbackInterval: 15,
        },
        {
            name: "shumway/acid-blend@60fps",
            url: "/swfs/from_shumway/acid/acid-blend/test.swf",
            fixedFps: 60,
            rollbackInterval: 15,
        },
        {
            name: "audio/stream_incomplete_loop@60fps",
            url: "/swfs/audio/stream_incomplete_loop/test.swf",
            fixedFps: 60,
            rollbackInterval: 2,
        },
    ];
    for (const swf of SMOOTHNESS_SWFS) {
        const bench = await runInBrowser(primaryEngine, "/", async (page) => {
            return await page.evaluate(
                async ({ swfUrl, fixedFps, rollbackInterval }) => {
                    const percentile = (sorted, pct) => {
                        if (sorted.length === 0) return 0;
                        const idx = Math.min(
                            sorted.length - 1,
                            Math.floor((sorted.length - 1) * pct),
                        );
                        return sorted[idx];
                    };
                    const measureRafWindow = async (
                        warmupMs,
                        windowMs,
                        onTick,
                    ) => {
                        await new Promise((resolve) => {
                            const start = performance.now();
                            const step = (now) => {
                                if (now - start >= warmupMs) {
                                    resolve();
                                    return;
                                }
                                requestAnimationFrame(step);
                            };
                            requestAnimationFrame(step);
                        });
                        const deltas = [];
                        const startWall = performance.now();
                        let lastTs = startWall;
                        await new Promise((resolve) => {
                            const step = (now) => {
                                const dt = now - lastTs;
                                lastTs = now;
                                deltas.push(dt);
                                if (onTick) onTick(now, dt);
                                if (
                                    (now - startWall >= windowMs &&
                                        deltas.length >= 25) ||
                                    now - startWall >= windowMs + 1500
                                ) {
                                    resolve();
                                    return;
                                }
                                requestAnimationFrame(step);
                            };
                            requestAnimationFrame(step);
                        });
                        const elapsedMs = Math.max(
                            1,
                            performance.now() - startWall,
                        );
                        const sorted = [...deltas].sort((a, b) => a - b);
                        return {
                            samples: deltas.length,
                            elapsedMs,
                            achievedFps: (deltas.length * 1000) / elapsedMs,
                            p50Ms: percentile(sorted, 0.5),
                            p95Ms: percentile(sorted, 0.95),
                            p99Ms: percentile(sorted, 0.99),
                            maxMs: sorted[sorted.length - 1] ?? 0,
                            longFrames34Ms: deltas.filter((d) => d > 34).length,
                            longFrames50Ms: deltas.filter((d) => d > 50).length,
                        };
                    };

                    const mount = document.getElementById("mount");

                    // Mode A: Standard upstream <ruffle-player> (non-deterministic baseline)
                    mount.innerHTML = "";
                    const upstream = window.RufflePlayer.newest().createPlayer();
                    upstream.id = "stage";
                    mount.appendChild(upstream);
                    await upstream.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    const upstreamStats = await measureRafWindow(350, 1400);
                    upstream.remove();

                    // Mode B: Deterministic <ruffle-player> (clean main-thread live play)
                    mount.innerHTML = "";
                    const det = window.RufflePlayer.newest().createPlayer();
                    det.id = "stage";
                    mount.appendChild(det);
                    det.configureDeterminism({
                        seed: 0x5544332211n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps,
                    });
                    await det.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    det.play();
                    let prevLiveFrame = det.getFrameIndex();
                    const stepsPerRaf = [];
                    const detStartFrame = prevLiveFrame;
                    const detLiveStats = await measureRafWindow(
                        350,
                        1400,
                        () => {
                            const cur = det.getFrameIndex();
                            stepsPerRaf.push(Math.max(0, cur - prevLiveFrame));
                            prevLiveFrame = cur;
                        },
                    );
                    const detFramesAdvanced =
                        det.getFrameIndex() - detStartFrame;
                    det.remove();

                    const cadenceDoubleTicks = stepsPerRaf.filter(
                        (s) => s >= 2,
                    ).length;
                    let maxZeroStreak = 0;
                    let curZeroStreak = 0;
                    for (const s of stepsPerRaf) {
                        if (s === 0) {
                            curZeroStreak++;
                            if (curZeroStreak > maxZeroStreak) {
                                maxZeroStreak = curZeroStreak;
                            }
                        } else {
                            curZeroStreak = 0;
                        }
                    }

                    // Mode C: Deterministic <ruffle-player> with Dedicated Web Worker (worker: true)
                    // + live rollback buffer (off-main-thread execution!)
                    mount.innerHTML = "";
                    const detWorker = window.RufflePlayer.newest().createPlayer();
                    detWorker.id = "stage";
                    mount.appendChild(detWorker);
                    detWorker.configureDeterminism({
                        seed: 0x5544332211n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps,
                        worker: true,
                    });
                    await detWorker.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    detWorker.enableRollbackBuffer(180, rollbackInterval);
                    detWorker.play();
                    const workerStartFrame = detWorker.getFrameIndex();
                    const detWorkerStats = await measureRafWindow(350, 1400);
                    const workerFramesAdvanced =
                        detWorker.getFrameIndex() - workerStartFrame;
                    detWorker.pause();
                    detWorker.remove();

                    // Mode D: Main-thread Deterministic <ruffle-player> with live rollback buffer
                    // + periodic getLogicalStateHash() (100ms) + getStateHash() (250ms)
                    mount.innerHTML = "";
                    const detRb = window.RufflePlayer.newest().createPlayer();
                    detRb.id = "stage";
                    mount.appendChild(detRb);
                    detRb.configureDeterminism({
                        seed: 0x5544332211n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps,
                    });
                    await detRb.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    detRb.enableRollbackBuffer(180, rollbackInterval);
                    detRb.play();
                    const hashDurations = [];
                    const logicalDurations = [];
                    let lastHashAt = performance.now();
                    let lastLogicalAt = lastHashAt;
                    const rbStartFrame = detRb.getFrameIndex();
                    const detRbStats = await measureRafWindow(
                        350,
                        1400,
                        (now) => {
                            if (now - lastLogicalAt >= 100) {
                                lastLogicalAt = now;
                                const l0 = performance.now();
                                detRb.getLogicalStateHash();
                                logicalDurations.push(performance.now() - l0);
                            }
                            if (now - lastHashAt >= 250) {
                                lastHashAt = now;
                                const h0 = performance.now();
                                detRb.getStateHash();
                                hashDurations.push(performance.now() - h0);
                            }
                        },
                    );
                    const rbFramesAdvanced =
                        detRb.getFrameIndex() - rbStartFrame;
                    detRb.pause();

                    // Mode E: Synchronous step+render+rollback throughput (60 frames, interval=2)
                    detRb.enableRollbackBuffer(60, 2);
                    const stepStart = performance.now();
                    for (let i = 0; i < 60; i++) {
                        detRb.stepFrame([], { render: true, playAudio: false });
                    }
                    const avgStepAndPresentMs =
                        (performance.now() - stepStart) / 60;
                    const memStats = detRb.getMemoryStats();
                    detRb.remove();

                    const sortedHash = [...hashDurations].sort((a, b) => a - b);
                    const sortedLogical = [...logicalDurations].sort(
                        (a, b) => a - b,
                    );
                    return {
                        upstream: upstreamStats,
                        detLive: {
                            ...detLiveStats,
                            framesAdvanced: detFramesAdvanced,
                            cadenceDoubleTicks,
                            cadenceSamples: stepsPerRaf.length,
                            maxZeroStreak,
                        },
                        detWorker: {
                            ...detWorkerStats,
                            framesAdvanced: workerFramesAdvanced,
                        },
                        detRbHash: {
                            ...detRbStats,
                            framesAdvanced: rbFramesAdvanced,
                            hashCalls: hashDurations.length,
                            p95HashMs: percentile(sortedHash, 0.95),
                            maxHashMs:
                                sortedHash[sortedHash.length - 1] ?? 0,
                            p95LogicalMs: percentile(sortedLogical, 0.95),
                        },
                        avgStepAndPresentMs,
                        rollbackRingBytes: memStats.rollbackRingBytes,
                    };
                },
                {
                    swfUrl: swf.url,
                    fixedFps: swf.fixedFps,
                    rollbackInterval: swf.rollbackInterval,
                },
            );
        });
        console.log(
            `  [${swf.name}] upstream:   fps=${bench.upstream.achievedFps.toFixed(1)}, p50=${bench.upstream.p50Ms.toFixed(1)}ms, p95=${bench.upstream.p95Ms.toFixed(1)}ms, p99=${bench.upstream.p99Ms.toFixed(1)}ms, max=${bench.upstream.maxMs.toFixed(1)}ms, >50ms=${bench.upstream.longFrames50Ms}`,
        );
        console.log(
            `  [${swf.name}] det-live:   fps=${bench.detLive.achievedFps.toFixed(1)}, p50=${bench.detLive.p50Ms.toFixed(1)}ms, p95=${bench.detLive.p95Ms.toFixed(1)}ms, p99=${bench.detLive.p99Ms.toFixed(1)}ms, max=${bench.detLive.maxMs.toFixed(1)}ms, >50ms=${bench.detLive.longFrames50Ms} (steps=${bench.detLive.framesAdvanced}, 2xTicks=${bench.detLive.cadenceDoubleTicks}/${bench.detLive.cadenceSamples}, maxZeroStreak=${bench.detLive.maxZeroStreak})`,
        );
        console.log(
            `  [${swf.name}] det-worker: fps=${bench.detWorker.achievedFps.toFixed(1)}, p50=${bench.detWorker.p50Ms.toFixed(1)}ms, p95=${bench.detWorker.p95Ms.toFixed(1)}ms, p99=${bench.detWorker.p99Ms.toFixed(1)}ms, max=${bench.detWorker.maxMs.toFixed(1)}ms, >50ms=${bench.detWorker.longFrames50Ms} (steps=${bench.detWorker.framesAdvanced})`,
        );
        console.log(
            `  [${swf.name}] det+rb+h:   fps=${bench.detRbHash.achievedFps.toFixed(1)}, p50=${bench.detRbHash.p50Ms.toFixed(1)}ms, p95=${bench.detRbHash.p95Ms.toFixed(1)}ms, max=${bench.detRbHash.maxMs.toFixed(1)}ms (steps=${bench.detRbHash.framesAdvanced}, logP95=${bench.detRbHash.p95LogicalMs.toFixed(2)}ms, hashP95=${bench.detRbHash.p95HashMs.toFixed(1)}ms, step+draw(int=2)=${bench.avgStepAndPresentMs.toFixed(2)}ms/f, ring=${(bench.rollbackRingBytes / 1024).toFixed(0)}KB)`,
        );

        // Strict smoothness, frame-pacing & upstream parity assertions (catch jank/lag in CI!)
        const minExpectedFrames = Math.max(
            10,
            Math.min(
                Math.floor(swf.fixedFps * 0.55),
                Math.floor(bench.upstream.achievedFps * 1.4 * 0.65),
            ),
        );
        assert.ok(
            bench.detLive.framesAdvanced >= minExpectedFrames,
            `${swf.name}: det-live barely advanced (${bench.detLive.framesAdvanced} frames in 1.4s; expected >= ${minExpectedFrames})`,
        );
        assert.ok(
            bench.detWorker.framesAdvanced >= minExpectedFrames,
            `${swf.name}: det-worker barely advanced (${bench.detWorker.framesAdvanced} frames in 1.4s; expected >= ${minExpectedFrames})`,
        );
        assert.ok(
            bench.detRbHash.framesAdvanced >= minExpectedFrames,
            `${swf.name}: det+rb+hash barely advanced (${bench.detRbHash.framesAdvanced} frames in 1.4s; expected >= ${minExpectedFrames})`,
        );
        // Frame-time-additive parity gate (eliminates VSync quantization cliff noise
        // on headless SwiftShader while staying strictly tighter than any 2-VSync regression):
        // - Real-time workloads (upstream p50 <= 25ms): <= +3ms live / +2.5ms worker / +4.5ms rb+h
        //   (equivalent to >= 85% / 87% / 79% of 60 FPS upstream!)
        // - SwiftShader GPU-saturated workloads (upstream p50 > 25ms): <= +1 VSync (+22ms live,
        //   +21ms worker, +26ms rb+h) — catches any catch-up spiral (+33ms / 2 VSyncs) immediately!
        const swGpuSaturated = bench.upstream.p50Ms > 25;
        const upMsPerFrame = 1000 / Math.max(1, bench.upstream.achievedFps);
        const minFpsLive = 1000 / (upMsPerFrame + (swGpuSaturated ? 22 : 3.0));
        const minFpsWorker = 1000 / (upMsPerFrame + (swGpuSaturated ? 21 : 2.5));
        const minFpsRb = 1000 / (upMsPerFrame + (swGpuSaturated ? 26 : 4.5));
        assert.ok(
            bench.detLive.achievedFps >= minFpsLive,
            `${swf.name}: det-live FPS (${bench.detLive.achievedFps.toFixed(1)}) fell below strict parity floor ${minFpsLive.toFixed(1)} (upstream=${bench.upstream.achievedFps.toFixed(1)})`,
        );
        assert.ok(
            bench.detWorker.achievedFps >= minFpsWorker,
            `${swf.name}: det-worker FPS (${bench.detWorker.achievedFps.toFixed(1)}) fell below strict parity floor ${minFpsWorker.toFixed(1)} (upstream=${bench.upstream.achievedFps.toFixed(1)})`,
        );
        assert.ok(
            bench.detRbHash.achievedFps >= minFpsRb,
            `${swf.name}: det+rb+hash FPS (${bench.detRbHash.achievedFps.toFixed(1)}) fell below strict parity floor ${minFpsRb.toFixed(1)} (upstream=${bench.upstream.achievedFps.toFixed(1)})`,
        );
        const p50SlackLive = swGpuSaturated ? 22 : 6;
        const p50SlackWorker = swGpuSaturated ? 22 : 5;
        assert.ok(
            bench.detLive.p50Ms <= bench.upstream.p50Ms + p50SlackLive,
            `${swf.name}: det-live p50 (${bench.detLive.p50Ms.toFixed(1)}ms) exceeded upstream (${bench.upstream.p50Ms.toFixed(1)}ms) + ${p50SlackLive}ms`,
        );
        assert.ok(
            bench.detWorker.p50Ms <= bench.upstream.p50Ms + p50SlackWorker,
            `${swf.name}: det-worker p50 (${bench.detWorker.p50Ms.toFixed(1)}ms) exceeded upstream (${bench.upstream.p50Ms.toFixed(1)}ms) + ${p50SlackWorker}ms`,
        );
        const p95BudgetLive = Math.max(bench.upstream.p95Ms * 1.6 + 10, 34);
        const p95BudgetWorker = Math.max(bench.upstream.p95Ms * 1.5 + 8, 30);
        const p95BudgetRb = Math.max(bench.upstream.p95Ms * 1.8 + 12, 40);
        assert.ok(
            bench.detLive.p95Ms <= p95BudgetLive,
            `${swf.name}: det-live p95 frame delta (${bench.detLive.p95Ms.toFixed(1)}ms) exceeded strict parity budget (${p95BudgetLive.toFixed(1)}ms; upstream=${bench.upstream.p95Ms.toFixed(1)}ms)`,
        );
        assert.ok(
            bench.detWorker.p95Ms <= p95BudgetWorker,
            `${swf.name}: det-worker p95 frame delta (${bench.detWorker.p95Ms.toFixed(1)}ms) exceeded strict parity budget (${p95BudgetWorker.toFixed(1)}ms; upstream=${bench.upstream.p95Ms.toFixed(1)}ms)`,
        );
        assert.ok(
            bench.detRbHash.p95Ms <= p95BudgetRb,
            `${swf.name}: det+rb+hash p95 frame delta (${bench.detRbHash.p95Ms.toFixed(1)}ms) exceeded strict parity budget (${p95BudgetRb.toFixed(1)}ms; upstream=${bench.upstream.p95Ms.toFixed(1)}ms)`,
        );
        const maxBudgetLive = Math.max(bench.upstream.maxMs * 2.0 + 40, 120);
        const maxBudgetWorker = Math.max(bench.upstream.maxMs * 2.0 + 35, 110);
        const maxBudgetRb = Math.max(bench.upstream.maxMs * 2.2 + 50, 140);
        assert.ok(
            bench.detLive.maxMs <= maxBudgetLive,
            `${swf.name}: det-live max frame spike (${bench.detLive.maxMs.toFixed(1)}ms) exceeded strict budget (${maxBudgetLive.toFixed(1)}ms)`,
        );
        assert.ok(
            bench.detWorker.maxMs <= maxBudgetWorker,
            `${swf.name}: det-worker max frame spike (${bench.detWorker.maxMs.toFixed(1)}ms) exceeded strict budget (${maxBudgetWorker.toFixed(1)}ms)`,
        );
        assert.ok(
            bench.detRbHash.maxMs <= maxBudgetRb,
            `${swf.name}: det+rb+hash max frame spike (${bench.detRbHash.maxMs.toFixed(1)}ms) exceeded strict budget (${maxBudgetRb.toFixed(1)}ms)`,
        );
        // Only compare raw >50ms jank counts when upstream itself stays below 45ms p50
        // (when upstream p50 sits right on 50.0ms under SwiftShader, 50.0 vs 66.7 flips 0% -> 100%).
        if (bench.upstream.p50Ms < 45) {
            assert.ok(
                bench.detLive.longFrames50Ms <= bench.upstream.longFrames50Ms + 3,
                `${swf.name}: det-live had ${bench.detLive.longFrames50Ms} >50ms jank frames (upstream=${bench.upstream.longFrames50Ms})`,
            );
            assert.ok(
                bench.detWorker.longFrames50Ms <= bench.upstream.longFrames50Ms + 3,
                `${swf.name}: det-worker had ${bench.detWorker.longFrames50Ms} >50ms jank frames (upstream=${bench.upstream.longFrames50Ms})`,
            );
        }
        // Cadence judder gate: when running smoothly at 60 FPS on a 60Hz compositor,
        // early_frame_tolerance must prevent chronic 0-step/2-step alternating stutter.
        if (
            swf.fixedFps === 60 &&
            bench.detLive.achievedFps >= 50 &&
            bench.detLive.cadenceSamples >= 30
        ) {
            const doubleRatio =
                bench.detLive.cadenceDoubleTicks / bench.detLive.cadenceSamples;
            assert.ok(
                doubleRatio < 0.2,
                `${swf.name}: det-live suffered 0/2 alternating pacing judder (${bench.detLive.cadenceDoubleTicks}/${bench.detLive.cadenceSamples} = ${(doubleRatio * 100).toFixed(1)}% double-step ticks)`,
            );
        }
        assert.ok(
            bench.detRbHash.hashCalls >= 3,
            `${swf.name}: expected >= 3 getStateHash() polls during smoothness window`,
        );
        assert.ok(
            bench.detRbHash.p95LogicalMs < 2,
            `${swf.name}: getLogicalStateHash() p95 latency (${bench.detRbHash.p95LogicalMs.toFixed(2)}ms) exceeded 2ms budget`,
        );
        assert.ok(
            bench.detRbHash.p95HashMs < 25,
            `${swf.name}: getStateHash() p95 latency (${bench.detRbHash.p95HashMs.toFixed(1)}ms) exceeded 25ms budget`,
        );
        assert.ok(
            bench.detRbHash.maxHashMs < 60,
            `${swf.name}: getStateHash() max latency (${bench.detRbHash.maxHashMs.toFixed(1)}ms) exceeded 60ms budget`,
        );
        const stepBudgetMs = Math.max(bench.upstream.p50Ms * 1.1 + 8, 22);
        assert.ok(
            bench.avgStepAndPresentMs < stepBudgetMs,
            `${swf.name}: sync step+present+rollback(interval=2) took ${bench.avgStepAndPresentMs.toFixed(2)}ms/frame (strict upstream parity budget < ${stepBudgetMs.toFixed(1)}ms; upstream p50=${bench.upstream.p50Ms.toFixed(1)}ms)`,
        );
    }

    // =========================================================================
    // 7. REAL-BROWSER ALL-FEATURES PERFORMANCE GATE (Chromium)
    //    Enforces immediate feel for Quick Save (including zero rAF frame-drop
    //    spike while playing), Fast Load, Headless Batch Replay (240f), Instant
    //    Replay Export/Load/Checkpoint-Seek/Forward-Scrub, Rewind, Rollback, and
    //    State Hashing in a real browser environment.
    // =========================================================================
    console.log(
        "\n--- Real-Browser All-Features Performance Gate (Chromium) ---",
    );
    const featurePerfSwfs = [
        {
            name: "audio-stream",
            url: "/swfs/audio/stream_incomplete_loop/test.swf",
            // Normal ~15 MiB SWF: every feature must feel single-frame immediate (measured 2-17ms)!
            budgets: {
                quickSaveMedMs: 35,
                fastLoadMedMs: 35,
                maxRafDuringLiveSaveMs: 65,
                headless240Ms: 200,
                exportReplayMs: 40,
                loadReplayMs: 40,
                seekCpMs: 45,
                seekFwdMs: 30,
                seekBackMs: 45,
                rewindMs: 55,
                rewindWarmMs: 20,
                rollbackMs: 95,
                stateHashMedMs: 15,
                logicalHashAvgMs: 2,
            },
        },
        {
            name: "acid-blend",
            url: "/swfs/from_shumway/acid/acid-blend/test.swf",
            // Extreme stress SWF: grows 16->73 MiB RAM (~59 MiB dirty delta, ~128 MiB 3-cp replay).
            budgets: {
                quickSaveMedMs: 200,
                fastLoadMedMs: 185,
                maxRafDuringLiveSaveMs: 320,
                headless240Ms: 350,
                exportReplayMs: 450,
                loadReplayMs: 360,
                seekCpMs: 270,
                seekFwdMs: 45,
                seekBackMs: 220,
                rewindMs: 185,
                rewindWarmMs: 45,
                rollbackMs: 360,
                stateHashMedMs: 22,
                logicalHashAvgMs: 2,
            },
        },
    ];
    for (const swf of featurePerfSwfs) {
        const res = await runInBrowser(primaryEngine, "/", async (page) => {
            return await page.evaluate(
                async ({ swfUrl }) => {
                    const median = (arr) => {
                        const s = [...arr].sort((a, b) => a - b);
                        return s[Math.floor(s.length / 2)] ?? 0;
                    };
                    const ruffle = window.RufflePlayer.newest();
                    const mount = document.getElementById("mount");

                    // 1. Live Quick Save smoothness + immediate latency test
                    const p = ruffle.createPlayer();
                    p.style.width = "550px";
                    p.style.height = "400px";
                    mount.innerHTML = "";
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0x1122334455667788n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps: 60,
                        checkpointIntervalFrames: 60,
                    });
                    await p.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    p.enableRollbackBuffer(90, 1);

                    // Advance 180 frames (creates checkpoints at 60, 120, 180)
                    const logHashes = {};
                    for (let f = 0; f < 180; f++) {
                        p.stepFrame([], { render: f === 179, playAudio: false });
                        const cur = p.getFrameIndex();
                        if (cur === 45 || cur === 135 || cur === 175 || cur === 180) {
                            logHashes[cur] = p.getLogicalStateHash();
                        }
                    }

                    // Measure Replay Export (compression: "none") while checkpoints [60, 120, 180] are active
                    const tExp = performance.now();
                    const fastReplay = await p.exportReplay({
                        compression: "none",
                    });
                    const exportReplayMs = performance.now() - tExp;

                    // Warm up 1 quick save + load
                    const warmSave = await p.saveStateDelta({
                        compression: "none",
                        skipGc: true,
                        preserveLiveState: true,
                    });
                    await p.loadStateDelta(warmSave);

                    // Measure Quick Save latency & observation purity
                    const preSaveHash = p.getStateHash();
                    const preSaveLogical = p.getLogicalStateHash();
                    const quickSaveTimes = [];
                    let quickBlob = null;
                    let savePure = true;
                    for (let i = 0; i < 3; i++) {
                        const t0 = performance.now();
                        quickBlob = await p.saveStateDelta({
                            compression: "none",
                            skipGc: true,
                            preserveLiveState: true,
                        });
                        quickSaveTimes.push(performance.now() - t0);
                        if (p.getStateHash() !== preSaveHash) {
                            savePure = false;
                        }
                    }

                    // Measure Fast Load latency & exactness
                    const fastLoadTimes = [];
                    let loadFastDelta = true;
                    let loadExact = true;
                    let expectedSavedStateHash = null;
                    for (let i = 0; i < 3; i++) {
                        p.stepFrame([], { render: false, playAudio: false });
                        const t0 = performance.now();
                        const lr = await p.loadStateDelta(quickBlob);
                        fastLoadTimes.push(performance.now() - t0);
                        if (lr.mode !== "fast-delta") loadFastDelta = false;
                        const loadedHash = p.getStateHash();
                        if (expectedSavedStateHash === null) {
                            expectedSavedStateHash = loadedHash;
                        }
                        if (
                            p.getLogicalStateHash() !== preSaveLogical ||
                            loadedHash !== expectedSavedStateHash
                        ) {
                            loadExact = false;
                        }
                    }

                    // Measure live rAF frame-delta while triggering Quick Save mid-play
                    p.play();
                    const rafDeltasDuringSave = [];
                    const liveSaveMs = [];
                    await new Promise((resolve) => {
                        let last = performance.now();
                        let count = 0;
                        let savesTriggered = 0;
                        const onRaf = (now) => {
                            const dt = now - last;
                            last = now;
                            if (count > 5) rafDeltasDuringSave.push(dt);
                            count++;
                            if (
                                (count === 18 || count === 32) &&
                                savesTriggered < 2
                            ) {
                                savesTriggered++;
                                const ts = performance.now();
                                p.saveStateDelta({
                                    compression: "none",
                                    skipGc: true,
                                    preserveLiveState: true,
                                }).then(() => {
                                    liveSaveMs.push(performance.now() - ts);
                                });
                            }
                            if (count >= 50) {
                                resolve();
                                return;
                            }
                            requestAnimationFrame(onRaf);
                        };
                        requestAnimationFrame(onRaf);
                    });
                    p.pause();
                    await p.loadStateDelta(quickBlob);

                    // Measure Replay Load (T0 reuse), Checkpoint Seek, Forward Scrub, Backward Seek
                    const tLoadRep = performance.now();
                    await p.loadReplay(fastReplay);
                    const loadReplayMs = performance.now() - tLoadRep;

                    const tSeekCp = performance.now();
                    await p.seekReplay(135);
                    const seekCpMs = performance.now() - tSeekCp;
                    const seekCpUsed =
                        p.getReplayState().lastSeekUsedCheckpoint;
                    const seekCpExact =
                        p.getLogicalStateHash() === logHashes[135];

                    const tSeekFwd = performance.now();
                    await p.seekReplay(175);
                    const seekFwdMs = performance.now() - tSeekFwd;
                    const seekFwdExact =
                        p.getLogicalStateHash() === logHashes[175];

                    const tSeekBack = performance.now();
                    await p.seekReplay(45);
                    const seekBackMs = performance.now() - tSeekBack;
                    const seekBackExact =
                        p.getLogicalStateHash() === logHashes[45];

                    // Rewind & Rollback+Resimulate
                    p.takeOverReplay();
                    for (let f = 45; f < 95; f++) {
                        p.stepFrame([], { render: false, playAudio: false });
                    }
                    const tRew = performance.now();
                    await p.rewindFrames(15);
                    const rewindMs = performance.now() - tRew;
                    for (let f = 80; f < 95; f++) {
                        p.stepFrame([], { render: false, playAudio: false });
                    }
                    const tRb = performance.now();
                    await p.rollbackAndResimulate(80, {
                        80: [{ kind: "mouse_move", x: 120, y: 90 }],
                    });
                    const rollbackMs = performance.now() - tRb;
                    const tRewWarm = performance.now();
                    await p.rewindFrames(15);
                    const rewindWarmMs = performance.now() - tRewWarm;
                    p.remove();

                    // Headless 240-frame batch stepping & hashing on fresh player
                    const pHeadless = ruffle.createPlayer();
                    pHeadless.style.width = "550px";
                    pHeadless.style.height = "400px";
                    mount.innerHTML = "";
                    mount.appendChild(pHeadless);
                    pHeadless.configureDeterminism({
                        seed: 0x1122334455667788n,
                        startEpochMs: 1_715_000_000_000,
                        fixedFps: 60,
                    });
                    await pHeadless.load({
                        url: swfUrl,
                        autoplay: "on",
                        unmuteOverlay: "hidden",
                        splashScreen: false,
                    });
                    const tHeadless = performance.now();
                    pHeadless.stepFrames(240, { renderLastOnly: true });
                    const headless240Ms = performance.now() - tHeadless;

                    const hashTimes = [];
                    for (let i = 0; i < 5; i++) {
                        const th = performance.now();
                        pHeadless.getStateHash();
                        hashTimes.push(performance.now() - th);
                    }
                    const tLogH = performance.now();
                    for (let i = 0; i < 20; i++) {
                        pHeadless.getLogicalStateHash();
                    }
                    const logicalHashAvgMs = (performance.now() - tLogH) / 20;
                    pHeadless.remove();

                    return {
                        quickSaveMedMs: median(quickSaveTimes),
                        savePure,
                        fastLoadMedMs: median(fastLoadTimes),
                        loadFastDelta,
                        loadExact,
                        maxRafDuringLiveSaveMs: Math.max(
                            0,
                            ...rafDeltasDuringSave,
                        ),
                        liveSaveMs,
                        exportReplayMs,
                        loadReplayMs,
                        seekCpMs,
                        seekCpUsed,
                        seekCpExact,
                        seekFwdMs,
                        seekFwdExact,
                        seekBackMs,
                        seekBackExact,
                        rewindMs,
                        rewindWarmMs,
                        rollbackMs,
                        headless240Ms,
                        stateHashMedMs: median(hashTimes),
                        logicalHashAvgMs,
                    };
                },
                { swfUrl: swf.url },
            );
        });

        console.log(
            `  [${swf.name}] quickSave=${res.quickSaveMedMs.toFixed(1)}ms (liveMaxRaf=${res.maxRafDuringLiveSaveMs.toFixed(1)}ms), fastLoad=${res.fastLoadMedMs.toFixed(1)}ms, headless240f=${res.headless240Ms.toFixed(1)}ms, exportRep=${res.exportReplayMs.toFixed(1)}ms, loadRep=${res.loadReplayMs.toFixed(1)}ms, seekCp=${res.seekCpMs.toFixed(1)}ms, seekFwd=${res.seekFwdMs.toFixed(1)}ms, seekBack=${res.seekBackMs.toFixed(1)}ms, rewind=${res.rewindMs.toFixed(1)}ms (warm=${res.rewindWarmMs.toFixed(1)}ms), rollback15f=${res.rollbackMs.toFixed(1)}ms, hash=${res.stateHashMedMs.toFixed(1)}ms`,
        );

        assert.strictEqual(res.savePure, true, `${swf.name}: Quick save perturbed getStateHash()`);
        assert.strictEqual(res.loadFastDelta, true, `${swf.name}: Fast load fell back from fast-delta`);
        assert.strictEqual(res.loadExact, true, `${swf.name}: Fast load diverged from saved state`);
        assert.strictEqual(res.seekCpUsed, true, `${swf.name}: seekReplay(135) did not use checkpoint`);
        assert.strictEqual(res.seekCpExact, true, `${swf.name}: seekReplay(135) hash mismatch`);
        assert.strictEqual(res.seekFwdExact, true, `${swf.name}: forward seekReplay(175) hash mismatch`);
        assert.strictEqual(res.seekBackExact, true, `${swf.name}: backward seekReplay(45) hash mismatch`);

        // Strict real-browser all-feature latency budgets (fail CI immediately on regression!)
        const b = swf.budgets;
        assert.ok(
            res.quickSaveMedMs < b.quickSaveMedMs,
            `${swf.name}: Quick save took ${res.quickSaveMedMs.toFixed(1)}ms (budget < ${b.quickSaveMedMs}ms)`,
        );
        assert.ok(
            res.fastLoadMedMs < b.fastLoadMedMs,
            `${swf.name}: Fast load took ${res.fastLoadMedMs.toFixed(1)}ms (budget < ${b.fastLoadMedMs}ms)`,
        );
        assert.ok(
            res.maxRafDuringLiveSaveMs < b.maxRafDuringLiveSaveMs,
            `${swf.name}: Live Quick Save caused rAF hitch of ${res.maxRafDuringLiveSaveMs.toFixed(1)}ms (budget < ${b.maxRafDuringLiveSaveMs}ms)`,
        );
        assert.ok(
            res.headless240Ms < b.headless240Ms,
            `${swf.name}: 240-frame headless replay took ${res.headless240Ms.toFixed(1)}ms (budget < ${b.headless240Ms}ms)`,
        );
        assert.ok(
            res.exportReplayMs < b.exportReplayMs,
            `${swf.name}: exportReplay({ compression: "none" }) took ${res.exportReplayMs.toFixed(1)}ms (budget < ${b.exportReplayMs}ms)`,
        );
        assert.ok(
            res.loadReplayMs < b.loadReplayMs,
            `${swf.name}: loadReplay (T0 reuse) took ${res.loadReplayMs.toFixed(1)}ms (budget < ${b.loadReplayMs}ms)`,
        );
        assert.ok(
            res.seekCpMs < b.seekCpMs,
            `${swf.name}: checkpoint seekReplay took ${res.seekCpMs.toFixed(1)}ms (budget < ${b.seekCpMs}ms)`,
        );
        assert.ok(
            res.seekFwdMs < b.seekFwdMs,
            `${swf.name}: forward seekReplay took ${res.seekFwdMs.toFixed(1)}ms (budget < ${b.seekFwdMs}ms)`,
        );
        assert.ok(
            res.seekBackMs < b.seekBackMs,
            `${swf.name}: backward seekReplay took ${res.seekBackMs.toFixed(1)}ms (budget < ${b.seekBackMs}ms)`,
        );
        assert.ok(
            res.rewindMs < b.rewindMs,
            `${swf.name}: rewindFrames(15) took ${res.rewindMs.toFixed(1)}ms (budget < ${b.rewindMs}ms)`,
        );
        assert.ok(
            res.rewindWarmMs < b.rewindWarmMs,
            `${swf.name}: warm rewindFrames(15) took ${res.rewindWarmMs.toFixed(1)}ms (budget < ${b.rewindWarmMs}ms)`,
        );
        assert.ok(
            res.rollbackMs < b.rollbackMs,
            `${swf.name}: rollbackAndResimulate(15f) took ${res.rollbackMs.toFixed(1)}ms (budget < ${b.rollbackMs}ms)`,
        );
        assert.ok(
            res.stateHashMedMs < b.stateHashMedMs,
            `${swf.name}: getStateHash() median took ${res.stateHashMedMs.toFixed(1)}ms (budget < ${b.stateHashMedMs}ms)`,
        );
        assert.ok(
            res.logicalHashAvgMs < b.logicalHashAvgMs,
            `${swf.name}: getLogicalStateHash() avg took ${res.logicalHashAvgMs.toFixed(3)}ms (budget < ${b.logicalHashAvgMs}ms)`,
        );
    }

    // 10. Real multi-browser verification of load({ data, url, base }), live play() rAF pause,
    //     load() option variants, and cross-browser save/replay transfer for lazy assetResolver
    console.log(
        "\n=== Multi-browser load({ data, url, base }) + live play() + lazy async assetResolver E2E ===",
    );
    {
        const parentSwfB64 = fs
            .readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/test.swf"))
            .toString("base64");
        const childSwfB64 = fs
            .readFileSync(path.join(repoRoot, "tests/tests/swfs/avm1/loadmovie/target.swf"))
            .toString("base64");

        const lazyByBrowser = {};
        for (const engine of BROWSERS) {
            const lazyRes = await runInBrowser(engine, "/", async (page) => {
                return page.evaluate(
                    async ({ parentB64, childB64 }) => {
                        const parentBytes = window.__fromB64(parentB64);
                        const childBytes = window.__fromB64(childB64);
                        const swfUrl = "https://sitelock.example.test/games/hw/preloader.swf";
                        const baseUrl = "https://cdn.example.test/hw/v1_87?v=1";
                        const expectedTarget = "https://cdn.example.test/hw/v1_87/target.swf";
                        const redirectUrl = "https://mirror.example.test/redir/target_v2.swf";
                        const mount = document.getElementById("mount");
                        mount.innerHTML = "";

                        // 10a. stepFrameAsync staggered latencies + redirect + save/replay export
                        const runStepPeer = async (delayMs, useAlias, exportBlobs) => {
                            const p = window.RufflePlayer.newest().createPlayer();
                            mount.appendChild(p);
                            const seenUrls = [];
                            const traces = [];
                            p.traceObserver = (m) => traces.push(m);
                            const resolver = async (url, req) => {
                                seenUrls.push({
                                    url,
                                    rawUrl: req.rawUrl,
                                    swfUrl: req.swfUrl,
                                    baseUrl: req.baseUrl,
                                });
                                await new Promise((r) => setTimeout(r, delayMs));
                                return url === expectedTarget
                                    ? { data: childBytes, url: redirectUrl }
                                    : null;
                            };
                            p.configureDeterminism({
                                seed: 0x4C415A59n,
                                startEpochMs: 1710000000000,
                                fixedFps: 30,
                                ...(useAlias
                                    ? { assetFetcher: resolver }
                                    : { assetResolver: resolver }),
                            });
                            await p.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                            for (let f = 0; f < 8; f++) {
                                await p.stepFrameAsync([], { render: true, playAudio: false });
                            }
                            const hash = p.getStateHash();
                            let saveB64 = null;
                            let saveHash = null;
                            let replayB64 = null;
                            if (exportBlobs) {
                                saveB64 = window.__toB64(await p.saveStateDelta());
                                saveHash = p.getStateHash();
                                replayB64 = window.__toB64(await p.exportReplay());
                            }
                            const logicalHash = p.getLogicalStateHash();
                            p.remove();
                            return { seenUrls, traces, hash, saveHash, logicalHash, saveB64, replayB64 };
                        };

                        // 10b. Live play() real-browser rAF pause/resume parity across staggered latencies
                        const runLivePeer = async (delayMs, useAlias) => {
                            const p = window.RufflePlayer.newest().createPlayer();
                            mount.appendChild(p);
                            const traces = [];
                            p.traceObserver = (m) => traces.push(m);
                            let frameAtFetchStart = -1;
                            let frameAtFetchEnd = -1;
                            const resolver = async (url) => {
                                frameAtFetchStart = p.getFrameIndex();
                                await new Promise((r) => setTimeout(r, delayMs));
                                frameAtFetchEnd = p.getFrameIndex();
                                return url === expectedTarget
                                    ? { data: childBytes, url: redirectUrl }
                                    : null;
                            };
                            p.configureDeterminism({
                                seed: 0x4C415A59n,
                                startEpochMs: 1710000000000,
                                fixedFps: 30,
                                ...(useAlias
                                    ? { assetFetcher: resolver }
                                    : { assetResolver: resolver }),
                            });
                            await p.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                            const liveResult = await new Promise((resolve, reject) => {
                                const timer = setTimeout(() => {
                                    p.pause();
                                    reject(
                                        new Error(
                                            `Live play() timed out at frame=${p.getFrameIndex()}`,
                                        ),
                                    );
                                }, 15000);
                                p.on("frame", ({ frameIndex }) => {
                                    if (frameIndex === 8) {
                                        const snap = {
                                            frameIndex,
                                            hash: p.getStateHash(),
                                            logicalHash: p.getLogicalStateHash(),
                                        };
                                        p.pause();
                                        clearTimeout(timer);
                                        resolve(snap);
                                    }
                                });
                                p.play();
                            });
                            p.remove();
                            return {
                                ...liveResult,
                                traces,
                                frameAtFetchStart,
                                frameAtFetchEnd,
                            };
                        };

                        // 10c. DeterministicPlayerHost.load() option variants
                        const runVariant = async (setupFn) => {
                            const p = window.RufflePlayer.newest().createPlayer();
                            mount.appendChild(p);
                            const seen = [];
                            const traces = [];
                            p.traceObserver = (m) => traces.push(m);
                            p.configureDeterminism({
                                seed: 0x10ADn,
                                startEpochMs: 1710000000000,
                                fixedFps: 30,
                                assetResolver: async (url) => {
                                    seen.push(url);
                                    return url.endsWith("/target.swf") ? childBytes : null;
                                },
                            });
                            await setupFn(p);
                            for (let f = 0; f < 6; f++) {
                                await p.stepFrameAsync([], { render: false, playAudio: false });
                            }
                            p.remove();
                            return { seen, traces };
                        };

                        const a = await runStepPeer(5, false, true);
                        const b = await runStepPeer(35, true, false);
                        const liveA = await runLivePeer(15, false);
                        const liveB = await runLivePeer(65, true);

                        const vUrlAutoBase = await runVariant((p) =>
                            p.load({ url: "/swfs/avm1/loadmovie/test.swf" }),
                        );
                        const vDataUrlNoBase = await runVariant((p) =>
                            p.load({
                                data: parentBytes,
                                url: "https://sitelock.example.test/dir/preloader.swf",
                            }),
                        );
                        const vDotBase = await runVariant((p) =>
                            p.load({
                                data: parentBytes,
                                url: "https://sitelock.example.test/dir/preloader.swf",
                                base: ".",
                            }),
                        );
                        const vConfigBase = await runVariant((p) => {
                            p.config = { base: "https://cfg-base.example.test/sub" };
                            return p.load({
                                data: parentBytes,
                                url: "https://sitelock.example.test/dir/preloader.swf",
                            });
                        });
                        const vSwfFileName = await runVariant((p) =>
                            p.load({
                                data: parentBytes,
                                swfFileName: "https://legacy.example.test/game/test.swf",
                            }),
                        );

                        return {
                            origin: window.location.origin,
                            a,
                            b,
                            liveA,
                            liveB,
                            variants: {
                                vUrlAutoBase,
                                vDataUrlNoBase,
                                vDotBase,
                                vConfigBase,
                                vSwfFileName,
                            },
                        };
                    },
                    { parentB64: parentSwfB64, childB64: childSwfB64 },
                );
            });

            // Assert 10a
            assert.strictEqual(lazyRes.a.seenUrls.length, 1);
            assert.strictEqual(
                lazyRes.a.seenUrls[0].url,
                "https://cdn.example.test/hw/v1_87/target.swf",
            );
            assert.strictEqual(
                lazyRes.a.seenUrls[0].swfUrl,
                "https://sitelock.example.test/games/hw/preloader.swf",
            );
            assert.strictEqual(
                lazyRes.a.seenUrls[0].baseUrl,
                "https://cdn.example.test/hw/v1_87/?v=1",
            );
            assert.ok(
                lazyRes.a.traces.some((t) => t.includes("Child movie loaded!")),
                `[${engine}] Browser lazy assetResolver missing child trace: ${JSON.stringify(lazyRes.a.traces)}`,
            );
            assert.strictEqual(
                lazyRes.a.logicalHash,
                lazyRes.b.logicalHash,
                `[${engine}] stepFrameAsync logical hash diverged across latencies`,
            );
            assert.strictEqual(
                lazyRes.a.hash,
                lazyRes.b.hash,
                `[${engine}] stepFrameAsync RAM hash diverged across latencies`,
            );

            // Assert 10b (live play() real browser rAF pause/resume parity)
            assert.ok(
                lazyRes.liveA.frameAtFetchStart >= 1 &&
                    lazyRes.liveA.frameAtFetchEnd === lazyRes.liveA.frameAtFetchStart,
                `[${engine}] liveA rAF did not pause during fetch: start=${lazyRes.liveA.frameAtFetchStart} end=${lazyRes.liveA.frameAtFetchEnd}`,
            );
            assert.ok(
                lazyRes.liveB.frameAtFetchStart >= 1 &&
                    lazyRes.liveB.frameAtFetchEnd === lazyRes.liveB.frameAtFetchStart,
                `[${engine}] liveB rAF did not pause during fetch: start=${lazyRes.liveB.frameAtFetchStart} end=${lazyRes.liveB.frameAtFetchEnd}`,
            );
            assert.ok(
                lazyRes.liveA.traces.some((t) => t.includes("Child movie loaded!")),
                `[${engine}] liveA missing child trace`,
            );
            assert.strictEqual(
                lazyRes.liveA.logicalHash,
                lazyRes.liveB.logicalHash,
                `[${engine}] live play() logical hash diverged across 15ms vs 65ms latencies`,
            );
            assert.strictEqual(
                lazyRes.liveA.hash,
                lazyRes.liveB.hash,
                `[${engine}] live play() RAM hash diverged across 15ms vs 65ms latencies`,
            );
            assert.strictEqual(
                lazyRes.liveA.logicalHash,
                lazyRes.a.logicalHash,
                `[${engine}] live play() logical hash diverged from stepFrameAsync`,
            );

            // Assert 10c (load() option variants)
            const v = lazyRes.variants;
            assert.strictEqual(
                v.vUrlAutoBase.seen[0],
                `${lazyRes.origin}/swfs/avm1/loadmovie/target.swf`,
            );
            assert.strictEqual(
                v.vDataUrlNoBase.seen[0],
                "https://sitelock.example.test/dir/target.swf",
            );
            assert.strictEqual(
                v.vDotBase.seen[0],
                "https://sitelock.example.test/dir/target.swf",
            );
            assert.strictEqual(
                v.vConfigBase.seen[0],
                "https://cfg-base.example.test/sub/target.swf",
            );
            assert.strictEqual(
                v.vSwfFileName.seen[0],
                "https://legacy.example.test/game/target.swf",
            );
            for (const [k, vr] of Object.entries(v)) {
                assert.ok(
                    vr.traces.some((t) => t.includes("Child movie loaded!")),
                    `[${engine}] load variant ${k} failed to load child SWF`,
                );
            }

            lazyByBrowser[engine] = lazyRes.a;
            console.log(
                `  [${engine}] load({ data, url, base }) + live play() + 5 load() variants PASS (hash=${lazyRes.a.hash})`,
            );
        }

        // Cross-browser parity & save-state / replay transfer for lazy assets + custom base
        const refEngine = BROWSERS[0];
        const refData = lazyByBrowser[refEngine];
        for (const engine of BROWSERS.slice(1)) {
            assert.strictEqual(
                lazyByBrowser[engine].logicalHash,
                refData.logicalHash,
                `Cross-browser lazy logicalHash mismatch: ${refEngine} vs ${engine}`,
            );
            assert.strictEqual(
                lazyByBrowser[engine].hash,
                refData.hash,
                `Cross-browser lazy RAM hash mismatch: ${refEngine} vs ${engine}`,
            );
        }
        if (BROWSERS.length >= 2) {
            const targetEngine = BROWSERS[1];
            const xferRes = await runInBrowser(targetEngine, "/", async (page) => {
                return page.evaluate(
                    async ({ parentB64, childB64, saveB64, replayB64 }) => {
                        const parentBytes = window.__fromB64(parentB64);
                        const childBytes = window.__fromB64(childB64);
                        const saveBlob = window.__fromB64(saveB64);
                        const replayBlob = window.__fromB64(replayB64);
                        const expectedTarget = "https://cdn.example.test/hw/v1_87/target.swf";
                        const redirectUrl = "https://mirror.example.test/redir/target_v2.swf";
                        const mount = document.getElementById("mount");
                        mount.innerHTML = "";

                        const p = window.RufflePlayer.newest().createPlayer();
                        mount.appendChild(p);
                        p.configureDeterminism({
                            seed: 0x4C415A59n,
                            startEpochMs: 1710000000000,
                            fixedFps: 30,
                            assetResolver: async (url) =>
                                url === expectedTarget
                                    ? { data: childBytes, url: redirectUrl }
                                    : null,
                        });
                        // Boot with a DIFFERENT base to force TLV_BASE_URL restoration
                        await p.load({
                            data: parentBytes,
                            url: "https://sitelock.example.test/games/hw/preloader.swf",
                            base: "https://wrong-base.example.test/stale",
                        });
                        const loadRes = await p.loadStateDelta(saveBlob);
                        const saveHash = p.getStateHash();
                        const saveLogical = p.getLogicalStateHash();

                        await p.loadReplay(replayBlob);
                        await p.seekReplay(8);
                        const replayLogical = p.getLogicalStateHash();
                        p.remove();
                        return {
                            mode: loadRes.mode,
                            saveHash,
                            saveLogical,
                            replayLogical,
                        };
                    },
                    {
                        parentB64: parentSwfB64,
                        childB64: childSwfB64,
                        saveB64: refData.saveB64,
                        replayB64: refData.replayB64,
                    },
                );
            });
            assert.strictEqual(xferRes.mode, "fast-delta");
            assert.strictEqual(xferRes.saveLogical, refData.logicalHash);
            assert.strictEqual(xferRes.saveHash, refData.saveHash);
            assert.strictEqual(xferRes.replayLogical, refData.logicalHash);
            console.log(
                `  [${refEngine} -> ${targetEngine}] Cross-browser lazy saveStateDelta + loadReplay transfer PASS (hash=${xferRes.saveHash})`,
            );
        }
    }

    // =========================================================================
    // 11. Off-Main-Thread Worker VM Execution Mode Across All Browsers:
    //     - Verifies `configureDeterminism({ worker: true })` boots `det-vm-worker.js`
    //       in a real Dedicated Web Worker in Chromium, Firefox, and WebKit
    //     - Verifies 100% bit-identical `getStateHash()` & `getLogicalStateHash()` vs
    //       main-thread `worker: false` peer (including async `assetResolver`, `base`,
    //       `saveStateDelta`/`loadStateDelta`, and `exportReplay`/`seekReplay`)
    //     - Verifies main-thread rAF responsiveness while Worker steps frames
    // =========================================================================
    {
        console.log(
            "\n[11/12] Off-main-thread Worker VM execution mode across Chromium/Firefox/WebKit...",
        );
        const parentSwfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/loadmovie/test.swf",
        );
        const childSwfPath = path.join(
            repoRoot,
            "tests/tests/swfs/avm1/loadmovie/target.swf",
        );
        const parentSwfB64 = fs.readFileSync(parentSwfPath).toString("base64");
        const childSwfB64 = fs.readFileSync(childSwfPath).toString("base64");
        const workerByBrowser = {};

        for (const engine of BROWSERS) {
            const res = await runInBrowser(engine, "/", async (page) => {
                return page.evaluate(
                    async ({ parentB64, childB64 }) => {
                        const parentBytes = window.__fromB64(parentB64);
                        const childBytes = window.__fromB64(childB64);
                        const swfUrl = "https://sitelock.example.test/games/worker/preloader.swf";
                        const baseUrl = "https://cdn.example.test/worker/v1";
                        const expectedTarget = "https://cdn.example.test/worker/v1/target.swf";
                        const mount = document.getElementById("mount");
                        mount.innerHTML = "";

                        // Peer A: main-thread worker: false
                        const pMain = window.RufflePlayer.newest().createPlayer();
                        mount.appendChild(pMain);
                        pMain.configureDeterminism({
                            seed: 0x574F524Bn,
                            startEpochMs: 1710000000000,
                            fixedFps: 30,
                            worker: false,
                            assetResolver: async (url) => {
                                await new Promise((r) => setTimeout(r, 5));
                                return url === expectedTarget ? childBytes : null;
                            },
                        });
                        await pMain.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                        for (let i = 0; i < 8; i++) {
                            await pMain.stepFrameAsync([], { render: true, playAudio: false });
                        }
                        const mainHash = pMain.getStateHash();
                        const mainLogical = pMain.getLogicalStateHash();
                        const mainRgba = await pMain.renderFrameRgba();
                        let mainRgbaHash = 0x811c9dc5;
                        for (let i = 0; i < mainRgba.rgba.length; i++) {
                            mainRgbaHash ^= mainRgba.rgba[i];
                            mainRgbaHash = Math.imul(mainRgbaHash, 0x01000193) >>> 0;
                        }

                        // Peer B: off-main-thread Dedicated Web Worker (worker: true)
                        const pWorker = window.RufflePlayer.newest().createPlayer();
                        mount.appendChild(pWorker);
                        const workerResolvedUrls = [];
                        pWorker.configureDeterminism({
                            seed: 0x574F524Bn,
                            startEpochMs: 1710000000000,
                            fixedFps: 30,
                            worker: true,
                            assetResolver: async (url) => {
                                workerResolvedUrls.push(url);
                                await new Promise((r) => setTimeout(r, 15));
                                return url === expectedTarget ? childBytes : null;
                            },
                        });

                        // Count main-thread rAF ticks while Worker loads & steps frames
                        let rafTicks = 0;
                        let counting = true;
                        const countRaf = () => {
                            if (!counting) return;
                            rafTicks++;
                            requestAnimationFrame(countRaf);
                        };
                        requestAnimationFrame(countRaf);

                        await pWorker.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                        pWorker.enableRollbackBuffer(20, 1);
                        for (let i = 0; i < 8; i++) {
                            await pWorker.stepFrameAsync([], { render: true, playAudio: false });
                        }
                        counting = false;

                        const workerHash = pWorker.getStateHash();
                        const workerLogical = pWorker.getLogicalStateHash();
                        const workerRgba = await pWorker.renderFrameRgba();
                        let workerRgbaHash = 0x811c9dc5;
                        for (let i = 0; i < workerRgba.rgba.length; i++) {
                            workerRgbaHash ^= workerRgba.rgba[i];
                            workerRgbaHash = Math.imul(workerRgbaHash, 0x01000193) >>> 0;
                        }

                        await pMain.saveStateDelta();
                        const mainPostSaveHash = pMain.getStateHash();
                        const saveBlob = await pWorker.saveStateDelta();
                        const workerPostSaveHash = pWorker.getStateHash();
                        const replayBlob = await pWorker.exportReplay();

                        await pWorker.stepFrameAsync([], { render: true, playAudio: false });
                        const loadRes = await pWorker.loadStateDelta(saveBlob);
                        const restoredHash = pWorker.getStateHash();
                        const restoredLogical = pWorker.getLogicalStateHash();

                        // Verify rollbackAndResimulate + rewindFrames + seekLiveFrame + exportSols/importSols in Worker mode
                        await pWorker.rollbackAndResimulate(4, new Map());
                        const postRollbackLogical = pWorker.getLogicalStateHash();
                        const rewoundFrame = await pWorker.rewindFrames(3);
                        const soughtFrame = await pWorker.seekLiveFrame(3);
                        for (let i = 0; i < 5; i++) {
                            await pWorker.stepFrameAsync([], { render: true, playAudio: false });
                        }
                        const postSeekLogical = pWorker.getLogicalStateHash();
                        await pWorker.importSols([["worker_test_sol", new Uint8Array([1, 2, 3, 4])]]);
                        const exportedSols = await pWorker.exportSols();
                        const solRoundTripOk = exportedSols.some(
                            ([k, v]) => k === "worker_test_sol" && v.length === 4 && v[0] === 1 && v[3] === 4,
                        );
                        await pWorker.importSols([]);

                        await pWorker.loadReplay(replayBlob);
                        await pWorker.seekReplay(8);
                        const replayLogical = pWorker.getLogicalStateHash();

                        // Live play() rAF loop + staggered async assetResolver parity between TWO Worker peers
                        const pLiveA = window.RufflePlayer.newest().createPlayer();
                        const pLiveB = window.RufflePlayer.newest().createPlayer();
                        mount.appendChild(pLiveA);
                        mount.appendChild(pLiveB);
                        pLiveA.configureDeterminism({
                            seed: 0x574F524Bn,
                            startEpochMs: 1710000000000,
                            fixedFps: 30,
                            worker: true,
                            assetResolver: async (url) => {
                                await new Promise((r) => setTimeout(r, 5));
                                return url === expectedTarget ? childBytes : null;
                            },
                        });
                        pLiveB.configureDeterminism({
                            seed: 0x574F524Bn,
                            startEpochMs: 1710000000000,
                            fixedFps: 30,
                            worker: true,
                            assetResolver: async (url) => {
                                await new Promise((r) => setTimeout(r, 35));
                                return url === expectedTarget ? childBytes : null;
                            },
                        });
                        await pLiveA.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                        await pLiveB.load({ data: parentBytes, url: swfUrl, base: baseUrl });
                        const waitFrame = (player, target) =>
                            new Promise((resolve, reject) => {
                                const deadline = Date.now() + 8000;
                                const poll = () => {
                                    if (player.getFrameIndex() >= target) {
                                        player.pause();
                                        resolve();
                                    } else if (Date.now() > deadline) {
                                        player.pause();
                                        reject(new Error(`Timed out waiting for worker play() frame ${target}, at ${player.getFrameIndex()}`));
                                    } else {
                                        setTimeout(poll, 16);
                                    }
                                };
                                player.play();
                                poll();
                            });
                        await Promise.all([waitFrame(pLiveA, 6), waitFrame(pLiveB, 6)]);
                        const targetCommon = Math.max(pLiveA.getFrameIndex(), pLiveB.getFrameIndex()) + 1;
                        while (pLiveA.getFrameIndex() < targetCommon) {
                            await pLiveA.stepFrameAsync([], { render: false, playAudio: false });
                        }
                        while (pLiveB.getFrameIndex() < targetCommon) {
                            await pLiveB.stepFrameAsync([], { render: false, playAudio: false });
                        }
                        const liveWorkerLogicalA = pLiveA.getLogicalStateHash();
                        const liveWorkerLogicalB = pLiveB.getLogicalStateHash();

                        pLiveA.remove();
                        pLiveB.remove();
                        pMain.remove();
                        pWorker.remove();
                        return {
                            mainHash,
                            mainLogical,
                            mainRgbaHash,
                            mainRgbaDims: [mainRgba.width, mainRgba.height],
                            workerRgbaHash,
                            workerRgbaDims: [workerRgba.width, workerRgba.height],
                            postRollbackLogical,
                            rewoundFrame,
                            soughtFrame,
                            postSeekLogical,
                            solRoundTripOk,
                            liveWorkerLogicalA,
                            liveWorkerLogicalB,
                            mainPostSaveHash,
                            workerPostSaveHash,
                            workerHash,
                            workerLogical,
                            restoredHash,
                            restoredLogical,
                            replayLogical,
                            loadMode: loadRes.mode,
                            workerResolvedUrls,
                            rafTicks,
                        };
                    },
                    { parentB64: parentSwfB64, childB64: childSwfB64 },
                );
            });

            assert.strictEqual(
                res.workerHash,
                res.mainHash,
                `[${engine}] Worker RAM stateHash must match main-thread peer`,
            );
            assert.strictEqual(
                res.workerLogical,
                res.mainLogical,
                `[${engine}] Worker logicalStateHash must match main-thread peer`,
            );
            assert.strictEqual(res.loadMode, "fast-delta");
            assert.strictEqual(res.workerPostSaveHash, res.mainPostSaveHash);
            assert.strictEqual(res.restoredHash, res.mainPostSaveHash);
            assert.strictEqual(res.restoredLogical, res.mainLogical);
            assert.strictEqual(res.replayLogical, res.mainLogical);
            assert.strictEqual(
                res.workerRgbaHash,
                res.mainRgbaHash,
                `[${engine}] Worker renderFrameRgba() pixel hash must match main-thread peer`,
            );
            assert.deepStrictEqual(res.workerRgbaDims, res.mainRgbaDims);
            assert.strictEqual(
                res.postRollbackLogical,
                res.mainLogical,
                `[${engine}] Worker rollbackAndResimulate must preserve exact logical hash`,
            );
            assert.strictEqual(res.rewoundFrame, 5);
            assert.strictEqual(res.soughtFrame, 3);
            assert.strictEqual(res.postSeekLogical, res.mainLogical);
            assert.strictEqual(res.solRoundTripOk, true, `[${engine}] Worker exportSols/importSols failed`);
            assert.strictEqual(
                res.liveWorkerLogicalA,
                res.liveWorkerLogicalB,
                `[${engine}] Live play() rAF loop with staggered async assetResolver must stay bit-identical in Worker mode`,
            );
            assert.deepStrictEqual(res.workerResolvedUrls, [
                "https://cdn.example.test/worker/v1/target.swf",
            ]);
            assert.ok(
                res.rafTicks >= 1,
                `[${engine}] Expected main-thread rAF ticks during Worker load/step (got ${res.rafTicks})`,
            );
            workerByBrowser[engine] = res;
            console.log(
                `  [${engine}] Worker VM parity PASS (hash=${res.workerHash}, logical=${res.workerLogical}, rafTicks=${res.rafTicks})`,
            );
        }

        const refEngine = BROWSERS[0];
        for (const engine of BROWSERS.slice(1)) {
            assert.strictEqual(
                workerByBrowser[engine].workerLogical,
                workerByBrowser[refEngine].workerLogical,
                `Cross-browser Worker logical hash mismatch: ${refEngine} vs ${engine}`,
            );
            assert.strictEqual(
                workerByBrowser[engine].workerHash,
                workerByBrowser[refEngine].workerHash,
                `Cross-browser Worker RAM hash mismatch: ${refEngine} vs ${engine}`,
            );
        }
    }

    // =========================================================================
    // 12. Real GPU Canvas Pixel Regression Guard (`Rfd2WgpuPresenter` WebGL2):
    //     - Verifies `CCH1`-only deferred filter caches (`visual/filters/glow/test.swf`)
    //       actually paint multi-color filtered pixels on the composited `<canvas>`
    //       (even though `dirtyBitmaps` carries 0 RGBA bytes) AND retain them across
    //       unchanged frames and `saveStateDelta` -> `loadStateDelta`
    //     - Verifies `DRT1` / `BitmapData` (`avm2/bitmapdata_sync/test.swf`)
    //       renders non-blank pixels and preserves clean pixels across rollback COW
    //       (`rollbackAndResimulate`)
    // =========================================================================
    {
        console.log(
            "\n[12/12] Real GPU Rfd2WgpuPresenter canvas pixel verification (CCH1 filters + DRT1 rollback COW)...",
        );
        const glowSwfB64 = fs
            .readFileSync(path.join(repoRoot, "tests/tests/swfs/visual/filters/glow/test.swf"))
            .toString("base64");
        const fillRectSwfB64 = fs
            .readFileSync(path.join(repoRoot, "tests/tests/swfs/avm2/bitmapdata_sync/test.swf"))
            .toString("base64");

        const { inflateSync } = await import("node:zlib");
        const analyzePng = (buf) => {
            assert.strictEqual(buf.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
            let pos = 8;
            let width = 0;
            let height = 0;
            let colorType = 0;
            const idats = [];
            while (pos < buf.length) {
                const len = buf.readUInt32BE(pos);
                const type = buf.subarray(pos + 4, pos + 8).toString("ascii");
                const data = buf.subarray(pos + 8, pos + 8 + len);
                pos += 12 + len;
                if (type === "IHDR") {
                    width = data.readUInt32BE(0);
                    height = data.readUInt32BE(4);
                    colorType = data[9];
                } else if (type === "IDAT") {
                    idats.push(data);
                } else if (type === "IEND") {
                    break;
                }
            }
            const bpp = colorType === 6 ? 4 : 3;
            const stride = width * bpp;
            const raw = inflateSync(Buffer.concat(idats));
            const prev = new Uint8Array(stride);
            const row = new Uint8Array(stride);
            const colors = new Set();
            let cornerRgb = [0, 0, 0];
            let nonBlackPixels = 0;
            let idx = 0;
            for (let y = 0; y < height; y++) {
                const ftype = raw[idx++];
                for (let i = 0; i < stride; i++) {
                    const x = raw[idx++];
                    const a = i >= bpp ? row[i - bpp] : 0;
                    const b = prev[i];
                    const c = i >= bpp ? prev[i - bpp] : 0;
                    if (ftype === 0) row[i] = x;
                    else if (ftype === 1) row[i] = (x + a) & 0xff;
                    else if (ftype === 2) row[i] = (x + b) & 0xff;
                    else if (ftype === 3) row[i] = (x + ((a + b) >> 1)) & 0xff;
                    else {
                        const p = a + b - c;
                        const pa = Math.abs(p - a);
                        const pb = Math.abs(p - b);
                        const pc = Math.abs(p - c);
                        row[i] = (x + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 0xff;
                    }
                }
                prev.set(row);
                if (y === Math.min(2, height - 1)) {
                    const o = Math.min(2, width - 1) * bpp;
                    cornerRgb = [row[o], row[o + 1], row[o + 2]];
                }
                for (let x = 0; x < width; x += 1) {
                    const o = x * bpp;
                    const r = row[o];
                    const g = row[o + 1];
                    const b = row[o + 2];
                    if (r > 12 || g > 12 || b > 12) {
                        nonBlackPixels++;
                    }
                    colors.add((r << 16) | (g << 8) | b);
                }
            }
            const totalPixels = Math.max(1, width * height);
            return {
                width,
                height,
                uniqueColors: colors.size,
                cornerRgb,
                nonBlackRatio: nonBlackPixels / totalPixels,
            };
        };

        await runInBrowser(BROWSERS[0], "/", async (page) => {
            await page.evaluate(async (b64) => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "gpu-cch1-player";
                p.style.width = "320px";
                p.style.height = "240px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({ seed: 0xCC11n, startEpochMs: 1710000000000, fixedFps: 30 });
                await p.load({ data: window.__fromB64(b64) });
                await p.stepFrameAsync([], { render: true, playAudio: false });
                await p.stepFrameAsync([], { render: true, playAudio: false });
                window.__gpuPlayer = p;
            }, glowSwfB64);

            const shot1 = await page.locator("#gpu-cch1-player").screenshot();
            const stats1 = analyzePng(shot1);
            assert.ok(
                stats1.uniqueColors >= 6,
                `GPU CCH1 Glow filter canvas must show multi-color glow, got ${JSON.stringify(stats1)}`,
            );

            await page.evaluate(async () => {
                const p = window.__gpuPlayer;
                const snap = await p.saveStateDelta();
                await p.stepFrameAsync([], { render: true, playAudio: false });
                await p.loadStateDelta(snap);
            });
            const shot2 = await page.locator("#gpu-cch1-player").screenshot();
            const stats2 = analyzePng(shot2);
            assert.ok(
                stats2.uniqueColors >= 6,
                `GPU CCH1 canvas after loadStateDelta lost filtered visuals: ${JSON.stringify(stats2)}`,
            );

            await page.evaluate(async (b64) => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "gpu-drt1-player";
                p.style.width = "320px";
                p.style.height = "240px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({ seed: 0xD871n, startEpochMs: 1710000000000, fixedFps: 30 });
                await p.load({ data: window.__fromB64(b64) });
                p.enableRollbackBuffer(12, 1);
                for (let i = 0; i < 5; i++) {
                    await p.stepFrameAsync([], { render: true, playAudio: false });
                }
                window.__drtPlayer = p;
            }, fillRectSwfB64);

            const drtShotBefore = await page.locator("#gpu-drt1-player").screenshot();
            const drtStatsBefore = analyzePng(drtShotBefore);
            assert.ok(
                drtStatsBefore.uniqueColors >= 3,
                `GPU DRT1 BitmapData canvas must render non-blank patches, got ${JSON.stringify(drtStatsBefore)}`,
            );

            await page.evaluate(async () => {
                await window.__drtPlayer.rollbackAndResimulate(1, new Map());
                await window.__drtPlayer.stepFrameAsync([], { render: true, playAudio: false });
            });
            const drtShotAfter = await page.locator("#gpu-drt1-player").screenshot();
            const drtStatsAfter = analyzePng(drtShotAfter);
            assert.ok(
                drtStatsAfter.uniqueColors >= 3,
                `GPU DRT1 BitmapData canvas after rollback COW must stay intact, got ${JSON.stringify(drtStatsAfter)}`,
            );
            // Verify canvas downscaling + re_present_last_frame on resize keeps GPU visuals intact
            const resizedBacking = await page.evaluate(async () => {
                const p = window.__drtPlayer;
                p.style.width = "160px";
                p.style.height = "120px";
                await new Promise((r) => setTimeout(r, 80));
                const canvas = p.shadowRoot?.querySelector("canvas") ?? p.querySelector("canvas");
                return canvas ? { w: canvas.width, h: canvas.height } : null;
            });
            assert.ok(
                resizedBacking && resizedBacking.w > 0 && resizedBacking.h > 0,
                `Resized GPU canvas must have valid backing dimensions, got ${JSON.stringify(resizedBacking)}`,
            );
            const drtShotResized = await page.locator("#gpu-drt1-player").screenshot();
            const drtStatsResized = analyzePng(drtShotResized);
            assert.ok(
                drtStatsResized.uniqueColors >= 3,
                `GPU DRT1 canvas after resize re_present_last_frame must stay intact, got ${JSON.stringify(drtStatsResized)}`,
            );

            // Verify WebGL2 mid-init failure swaps in a fresh <canvas> so Canvas2D fallback renders
            // (instead of black-screening on a WebGL2-locked canvas where getContext("2d") returns null).
            const fallbackResult = await page.evaluate(async (b64) => {
                const origGetContext = HTMLCanvasElement.prototype.getContext;
                let failedOnce = false;
                HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
                    if (type === "webgl2" || type === "webgl") {
                        failedOnce = true;
                        // Acquire real WebGL2 context first so the browser locks this <canvas>
                        // to WebGL2 (making subsequent getContext("2d") on the same element return null),
                        // then throw to simulate mid-init wgpu failure!
                        try {
                            origGetContext.call(this, type, ...rest);
                        } catch {
                            // Ignore if already locked
                        }
                        throw new Error("Simulated mid-init WebGL2 failure");
                    }
                    return origGetContext.call(this, type, ...rest);
                };
                try {
                    const mount = document.getElementById("mount");
                    mount.innerHTML = "";
                    const p = window.RufflePlayer.newest().createPlayer();
                    p.id = "canvas2d-fallback-player";
                    p.style.width = "320px";
                    p.style.height = "240px";
                    p.style.display = "block";
                    mount.appendChild(p);
                    p.configureDeterminism({
                        seed: 0xFA11n,
                        startEpochMs: 1710000000000,
                        fixedFps: 30,
                    });
                    await p.load({ data: window.__fromB64(b64) });
                    await p.stepFrameAsync([], { render: true, playAudio: false });
                    await p.stepFrameAsync([], { render: true, playAudio: false });
                    const canvas = p.shadowRoot?.querySelector("canvas") ?? p.querySelector("canvas");
                    const has2d = Boolean(canvas && origGetContext.call(canvas, "2d"));
                    return { failedOnce, has2d };
                } finally {
                    HTMLCanvasElement.prototype.getContext = origGetContext;
                }
            }, glowSwfB64);
            assert.strictEqual(fallbackResult.failedOnce, true);
            assert.strictEqual(
                fallbackResult.has2d,
                true,
                "Fresh fallback <canvas> must have a working 2D context after WebGL2 mid-init failure",
            );
            const fallbackShot = await page.locator("#canvas2d-fallback-player").screenshot();
            const fallbackStats = analyzePng(fallbackShot);
            assert.ok(
                fallbackStats.uniqueColors >= 6,
                `Canvas2D fallback after WebGL2 mid-init failure must render non-black pixels, got ${JSON.stringify(fallbackStats)}`,
            );

            // 5. wmode: "transparent" must preserve parent background color through the GPU canvas
            const transparentResult = await page.evaluate(async (b64) => {
                const mount = document.getElementById("mount");
                const wrapper = document.createElement("div");
                wrapper.id = "transparent-wmode-wrapper";
                wrapper.style.width = "160px";
                wrapper.style.height = "120px";
                wrapper.style.backgroundColor = "rgb(255, 0, 255)";
                mount.appendChild(wrapper);
                const ruffle = window.RufflePlayer.newest();
                const p = ruffle.createPlayer();
                p.style.width = "160px";
                p.style.height = "120px";
                p.style.display = "block";
                wrapper.appendChild(p);
                p.configureDeterminism({
                    seed: 0x7777n,
                    startEpochMs: 1710000000000,
                    fixedFps: 30,
                });
                await p.load({ data: window.__fromB64(b64), wmode: "transparent" });
                await p.stepFrameAsync([], { render: true, playAudio: false });
                const canvas = p.shadowRoot?.querySelector("canvas") ?? p.querySelector("canvas");
                return {
                    canvasBg: canvas?.style.backgroundColor ?? "",
                };
            }, glowSwfB64);
            assert.strictEqual(transparentResult.canvasBg, "transparent");
            const transparentShot = await page.locator("#transparent-wmode-wrapper").screenshot();
            const transparentStats = analyzePng(transparentShot);
            // Corner pixel (2, 2) outside centered shapes must show magenta parent background (R>200, G<50, B>200)
            const [cr, cg, cb] = transparentStats.cornerRgb;
            assert.ok(
                cr > 200 && cg < 50 && cb > 200,
                `wmode="transparent" must expose magenta parent background at corner (2,2), got rgb(${cr},${cg},${cb})`,
            );

            // 6. Live worker: true play() visual regression guard (CCH1 glow, DRT1 dynamic BitmapData,
            //    and real Shumway acid-blend SWF): screenshot MUST be captured WHILE play() is actively
            //    running (before pause()) so rAF-deferred presentation is verified end-to-end on WebGL!
            const waitForWorkerFrames = async (playerId, targetFrames) => {
                return await page.evaluate(
                    async ({ id, target }) => {
                        const p = document.getElementById(id);
                        const start = performance.now();
                        while (p.getFrameIndex() < target && performance.now() - start < 5000) {
                            await new Promise((r) => setTimeout(r, 25));
                        }
                        // Wait two extra rAF ticks so the latest deferred worker frame is flushed to WebGL
                        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
                        return p.getFrameIndex();
                    },
                    { id: playerId, target: targetFrames },
                );
            };

            // 6a. worker: true + rollback buffer + live play() on CCH1 Glow SWF
            await page.evaluate(async (b64) => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "worker-live-glow";
                p.style.width = "320px";
                p.style.height = "240px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 0xAA11n,
                    startEpochMs: 1710000000000,
                    fixedFps: 30,
                    worker: true,
                });
                await p.load({ data: window.__fromB64(b64) });
                p.enableRollbackBuffer(180, 2);
                p.play();
            }, glowSwfB64);
            const workerGlowFrames = await waitForWorkerFrames("worker-live-glow", 6);
            assert.ok(
                workerGlowFrames >= 6,
                `worker:true live play() on glow SWF did not advance frames (got ${workerGlowFrames})`,
            );
            const workerLiveGlowShot = await page.locator("#worker-live-glow").screenshot();
            const workerLiveGlowStats = analyzePng(workerLiveGlowShot);
            assert.ok(
                workerLiveGlowStats.uniqueColors >= 6 && workerLiveGlowStats.nonBlackRatio >= 0.05,
                `worker:true live play() rendered a black/blank canvas on glow SWF: ${JSON.stringify(workerLiveGlowStats)}`,
            );
            await page.evaluate(() => {
                document.getElementById("worker-live-glow")?.pause();
            });
            const workerPausedGlowShot = await page.locator("#worker-live-glow").screenshot();
            const workerPausedGlowStats = analyzePng(workerPausedGlowShot);
            assert.ok(
                workerPausedGlowStats.uniqueColors >= 6 && workerPausedGlowStats.nonBlackRatio >= 0.05,
                `worker:true paused canvas after live play() lost visuals: ${JSON.stringify(workerPausedGlowStats)}`,
            );

            // 6b. worker: true + rollback buffer + live play() on DRT1 dynamic BitmapData SWF
            await page.evaluate(async (b64) => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "worker-live-drt1";
                p.style.width = "320px";
                p.style.height = "240px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 0xAA22n,
                    startEpochMs: 1710000000000,
                    fixedFps: 30,
                    worker: true,
                });
                await p.load({ data: window.__fromB64(b64) });
                p.enableRollbackBuffer(180, 2);
                p.play();
            }, fillRectSwfB64);
            const workerDrtFrames = await waitForWorkerFrames("worker-live-drt1", 6);
            assert.ok(
                workerDrtFrames >= 6,
                `worker:true live play() on DRT1 SWF did not advance frames (got ${workerDrtFrames})`,
            );
            const workerLiveDrtShot = await page.locator("#worker-live-drt1").screenshot();
            const workerLiveDrtStats = analyzePng(workerLiveDrtShot);
            assert.ok(
                workerLiveDrtStats.uniqueColors >= 3 && workerLiveDrtStats.nonBlackRatio >= 0.05,
                `worker:true live play() rendered a black/blank canvas on DRT1 SWF: ${JSON.stringify(workerLiveDrtStats)}`,
            );
            await page.evaluate(() => {
                document.getElementById("worker-live-drt1")?.pause();
            });

            // 6c. worker: true + rollback buffer + live play() on real Shumway acid-blend SWF
            await page.evaluate(async () => {
                const mount = document.getElementById("mount");
                mount.innerHTML = "";
                const p = window.RufflePlayer.newest().createPlayer();
                p.id = "worker-live-acid";
                p.style.width = "320px";
                p.style.height = "240px";
                p.style.display = "block";
                mount.appendChild(p);
                p.configureDeterminism({
                    seed: 0xAA33n,
                    startEpochMs: 1710000000000,
                    fixedFps: 60,
                    worker: true,
                });
                await p.load({
                    url: "/swfs/from_shumway/acid/acid-blend/test.swf",
                    autoplay: "on",
                    unmuteOverlay: "hidden",
                    splashScreen: false,
                });
                p.enableRollbackBuffer(180, 15);
                p.play();
            });
            const workerAcidFrames = await waitForWorkerFrames("worker-live-acid", 8);
            assert.ok(
                workerAcidFrames >= 8,
                `worker:true live play() on acid-blend SWF did not advance frames (got ${workerAcidFrames})`,
            );
            const workerLiveAcidShot = await page.locator("#worker-live-acid").screenshot();
            const workerLiveAcidStats = analyzePng(workerLiveAcidShot);
            assert.ok(
                workerLiveAcidStats.uniqueColors >= 12 && workerLiveAcidStats.nonBlackRatio >= 0.15,
                `worker:true live play() rendered a black/blank canvas on acid-blend SWF: ${JSON.stringify(workerLiveAcidStats)}`,
            );
            await page.evaluate(() => {
                document.getElementById("worker-live-acid")?.pause();
            });

            console.log(
                `  [${BROWSERS[0]}] GPU CCH1 Glow + DRT1 rollback COW + resize + WebGL2->Canvas2D fallback + wmode=transparent + worker:true live play() PASS (glow=${stats1.uniqueColors}->${stats2.uniqueColors}, drt1=${drtStatsBefore.uniqueColors}->${drtStatsAfter.uniqueColors}->${drtStatsResized.uniqueColors}, fallback=${fallbackStats.uniqueColors}, wmodeCorner=rgb(${cr},${cg},${cb}), workerLiveGlow=${workerLiveGlowStats.uniqueColors}/${(workerLiveGlowStats.nonBlackRatio * 100).toFixed(0)}%, workerLiveDrt=${workerLiveDrtStats.uniqueColors}/${(workerLiveDrtStats.nonBlackRatio * 100).toFixed(0)}%, workerLiveAcid=${workerLiveAcidStats.uniqueColors}/${(workerLiveAcidStats.nonBlackRatio * 100).toFixed(0)}%)`,
            );
        });
    }

    console.log(
        `\nALL MULTI-BROWSER & CROSS-SESSION PLAYWRIGHT E2E TESTS PASSED (${BROWSERS.join(", ")})!`,
    );
} finally {
    server.close();
}
