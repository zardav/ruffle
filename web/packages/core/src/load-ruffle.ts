/**
 * Conditional ruffle loader
 */

import {
    bulkMemory,
    simd,
    saturatedFloatToInt,
    signExtensions,
    referenceTypes,
} from "wasm-feature-detect";
import type {
    Rfd2WgpuPresenter,
    RuffleInstanceBuilder,
    ZipWriter,
} from "../dist/ruffle_web.js";
import { setPolyfillsOnLoad } from "./js-polyfills.js";
import { publicPath } from "./public-path.js";
import type { BaseLoadOptions } from "./public/config/load-options.js";

import { internalSourceApi } from "./internal/internal-source-api.js";

type ProgressCallback = (bytesLoaded: number, bytesTotal: number) => void;

/**
 * Load ruffle from an automatically-detected location.
 *
 * This function returns a new instance of Ruffle and downloads it every time.
 * You should not use it directly; this module will memoize the resource
 * download.
 *
 * @param progressCallback The callback that will be run with Ruffle's download progress.
 * @returns A ruffle-builder constructor that may be used to create new RuffleInstanceBuilder
 * instances.
 */
async function fetchRuffle(
    progressCallback?: ProgressCallback,
): Promise<[typeof RuffleInstanceBuilder, typeof ZipWriter, typeof Rfd2WgpuPresenter | undefined]> {
    // Apply some pure JavaScript polyfills to prevent conflicts with external
    // libraries, if needed.
    setPolyfillsOnLoad();

    // NOTE: Keep this list in sync with $RUSTFLAGS in the CI build config!
    const extensionsSupported: boolean = (
        await Promise.all([
            bulkMemory(),
            simd(),
            saturatedFloatToInt(),
            signExtensions(),
            referenceTypes(),
        ])
    ).every(Boolean);

    // @ts-expect-error TS2367 %FALLBACK_WASM% gets replaced in set_version.ts.
    // %FALLBACK_WASM% is "ruffle_web-wasm_mvp" if this is a dual-wasm build.
    // We don't say we're falling back if we have only an extension build.
    if (!extensionsSupported && "%FALLBACK_WASM%" === "ruffle_web-wasm_mvp") {
        console.log(
            "Some WebAssembly extensions are NOT available, falling back to the vanilla WebAssembly module",
        );
    }

    // Easy "on first load": just set it to something else after the call.
    internalSourceApi.options.onFirstLoad?.();
    internalSourceApi.options.onFirstLoad = () => {};

    // Note: The argument passed to import() has to be a simple string literal,
    // otherwise some bundler will get confused and won't include the module?
    const {
        default: init,
        RuffleInstanceBuilder,
        ZipWriter,
        Rfd2WgpuPresenter,
    } = await (extensionsSupported
        ? // @ts-expect-error TS2307 TypeScript compiler is trying to do the import.
          import("./ruffle_web.js")
        : // @ts-expect-error TS2307 TypeScript compiler is trying to do the import.
          import("./%FALLBACK_WASM%.js"));
    let response;

    let wasmUrl: URL;

    if (typeof import.meta.url === "string") {
        // ES module consumers (e.g. the Vite-built demo): bundlers recognise
        // this pattern and emit the .wasm as an asset. The path must stay a
        // string literal for them to do so.
        wasmUrl = extensionsSupported
            ? new URL("./ruffle_web_bg.wasm", import.meta.url)
            : new URL("./%FALLBACK_WASM%_bg.wasm", import.meta.url);
    } else {
        // IIFE builds (extension, selfhosted): import.meta.url is defined away
        // by esbuild, and the .wasm sits next to the script.
        const baseUrl = new URL(
            publicPath((window.RufflePlayer?.config ?? {}) as BaseLoadOptions),
            document.baseURI,
        );

        wasmUrl = extensionsSupported
            ? new URL("./ruffle_web_bg.wasm", baseUrl)
            : new URL("./%FALLBACK_WASM%_bg.wasm", baseUrl);
    }
    const wasmResponse = await fetch(wasmUrl);
    // The Pale Moon browser lacks full support for ReadableStream.
    // However, ReadableStream itself is defined.
    const readableStreamProperlyDefined =
        typeof ReadableStreamDefaultController === "function";
    if (progressCallback && readableStreamProperlyDefined) {
        const contentLength =
            wasmResponse?.headers?.get("content-length") || "";
        let bytesLoaded = 0;
        // Use parseInt rather than Number so the empty string is coerced to NaN instead of 0
        const bytesTotal = parseInt(contentLength);
        response = new Response(
            new ReadableStream({
                async start(controller) {
                    const reader = wasmResponse.body?.getReader();
                    if (!reader) {
                        throw "Response had no body";
                    }
                    progressCallback(bytesLoaded, bytesTotal);
                    for (;;) {
                        const { done, value } = await reader.read();
                        if (done) {
                            break;
                        }
                        if (value?.byteLength) {
                            bytesLoaded += value?.byteLength;
                        }
                        controller.enqueue(value);
                        progressCallback(bytesLoaded, bytesTotal);
                    }
                    controller.close();
                },
            }),
            wasmResponse,
        );
    } else {
        response = wasmResponse;
    }

    await init({ module_or_path: response });

    return [RuffleInstanceBuilder, ZipWriter, Rfd2WgpuPresenter];
}

let nativeConstructors: Promise<
    [typeof RuffleInstanceBuilder, typeof ZipWriter, typeof Rfd2WgpuPresenter | undefined]
> | null = null;

/**
 * Obtain an instance of `Ruffle`.
 *
 * This function returns a promise which yields a new `RuffleInstanceBuilder` asynchronously.
 *
 * @param progressCallback The callback that will be run with Ruffle's download progress.
 * @returns A ruffle instance builder.
 */
export async function createRuffleBuilder(
    progressCallback?: ProgressCallback,
): Promise<[RuffleInstanceBuilder, () => ZipWriter]> {
    if (nativeConstructors === null) {
        nativeConstructors = fetchRuffle(progressCallback);
    }

    const constructors = await nativeConstructors;
    return [new constructors[0](), () => new constructors[1]()];
}

/**
 * Lazily initializes a GPU-accelerated `Rfd2WgpuPresenter` (`wgpu-webgl`) for
 * deterministic frame packet rendering using the shared `ruffle_web` WASM module.
 * Returns `null` if WebGL2 / wgpu is unavailable so callers can fall back cleanly to Canvas2D.
 */
export async function createRfd2WgpuPresenter(
    canvas: HTMLCanvasElement,
    isTransparent: boolean = false,
): Promise<Rfd2WgpuPresenter | null> {
    try {
        if (typeof document === "undefined") {
            return null;
        }
        // Probe WebGL2 support on a throwaway 1x1 canvas so the caller's canvas
        // stays untouched for a clean Canvas2D fallback if WebGL2 is unavailable.
        const probe = document.createElement("canvas");
        probe.width = 1;
        probe.height = 1;
        const gl = probe.getContext("webgl2");
        if (!gl) {
            return null;
        }
        gl.getExtension("WEBGL_lose_context")?.loseContext();
        if (nativeConstructors === null) {
            nativeConstructors = fetchRuffle();
        }
        const constructors = await nativeConstructors;
        const PresenterCtor = constructors[2] as
            | (typeof Rfd2WgpuPresenter & {
                  create_with_options?: (
                      canvas: HTMLCanvasElement,
                      isTransparent: boolean,
                  ) => Promise<Rfd2WgpuPresenter>;
              })
            | undefined;
        if (!PresenterCtor || typeof PresenterCtor.create !== "function") {
            return null;
        }
        if (
            isTransparent &&
            typeof PresenterCtor.create_with_options === "function"
        ) {
            return await PresenterCtor.create_with_options(canvas, true);
        }
        const presenter = await PresenterCtor.create(canvas);
        if (isTransparent) {
            (
                presenter as unknown as {
                    set_transparent?: (transparent: boolean) => void;
                }
            ).set_transparent?.(true);
        }
        return presenter;
    } catch {
        return null;
    }
}
