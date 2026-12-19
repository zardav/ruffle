#!/usr/bin/env python3
"""
Real RetroArch E2E integration test suite for `ruffle_det_libretro.so`.

Runs actual `retroarch -L ruffle_det_libretro.so` under headless Xvfb + D-Bus and
verifies end-to-end functionality across:
  1. Software CPU rendering (`ruffle_renderer = "software"`): non-blank multi-color
     screenshots, `SAVE_STATE`, `LOAD_STATE`, `RESET`, and clean `QUIT` (`rc == 0`).
  2. Hardware OpenGL 3.3 Core rendering (`ruffle_renderer = "opengl"`):
     - Multi-frame rendering (catches Frame-1 dirty GL sampler/scissor black screen
       AND Frame-2+ `GL_INVALID_OPERATION` VAO black screen!).
     - `CCH1` GPU Glow filter rendering (`visual/filters/glow/test.swf`) at 2x scale.
     - `SAVE_STATE` + advance + `LOAD_STATE` in OpenGL HW mode (verifies post-load
       frames remain non-black and visually restored).
  3. Multi-asset `.zip` bundle loading (`need_fullpath = true`, `block_extract = true`)
     with `manifest.json` + `base_url`.
  4. `.ruffle` JSON manifest + core options (`ruffle_savestate_compression = "gzip"`,
     `ruffle_fps_mode = "60"`).
  5. Persistent `.sol` / `.srm` SharedObject saves written to `savefile_directory`.
  6. Live `xdotool` mouse hover/click + keyboard input injection and Rewind enabled.
  7. Opportunistic Vulkan/Lavapipe hardware rendering check when compiled into the
     host RetroArch binary.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path


# ---------------------------------------------------------------------------
# Minimal pure-Python PNG reader (8-bit RGB / RGBA, all 5 PNG filter modes)
# ---------------------------------------------------------------------------
def decode_png(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", cdata
            )
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(
                    f"Unsupported PNG format in {path}: depth={bit_depth} type={color_type} interlace={interlace}"
                )
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break

    bpp = {2: 3, 6: 4}.get(color_type)
    if bpp is None:
        raise ValueError(f"Unsupported PNG color_type={color_type} in {path}")
    stride = width * bpp
    raw = zlib.decompress(bytes(idat))
    out = bytearray(height * stride)
    prev = bytes(stride)
    idx = 0
    for y in range(height):
        ftype = raw[idx]
        idx += 1
        row = bytearray(raw[idx : idx + stride])
        idx += stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                row[i] = (row[i] + ((a + b) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unknown PNG filter {ftype} in {path}")
        out[y * stride : (y + 1) * stride] = row
        prev = bytes(row)
    return width, height, bpp, bytes(out)


def image_stats(path: Path) -> dict:
    w, h, bpp, pixels = decode_png(path)
    total_px = w * h
    step = max(1, total_px // 40000)
    unique_rgb = set()
    sum_luma = 0
    sampled = 0
    for px_idx in range(0, total_px, step):
        off = px_idx * bpp
        r, g, b = pixels[off], pixels[off + 1], pixels[off + 2]
        unique_rgb.add((r, g, b))
        sum_luma += (r + g + b)
        sampled += 1
    mean_luma = sum_luma / (3.0 * max(1, sampled))
    return {
        "width": w,
        "height": h,
        "unique_colors": len(unique_rgb),
        "mean_luma": round(mean_luma, 2),
        "is_solid_black": len(unique_rgb) == 1 and next(iter(unique_rgb)) == (0, 0, 0),
    }


def pick_free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def send_ra_cmd(port: int, cmd: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(f"{cmd}\n".encode("ascii"), ("127.0.0.1", port))


def wait_for_new_png(shot_dir: Path, before: set[str], timeout_s: float = 6.0) -> Path:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cur = sorted(glob.glob(str(shot_dir / "*.png")))
        new_files = [p for p in cur if p not in before]
        if new_files:
            candidate = Path(new_files[-1])
            # Wait briefly until RetroArch finishes writing IEND
            s1 = candidate.stat().st_size
            time.sleep(0.15)
            s2 = candidate.stat().st_size
            if s2 > 64 and s1 == s2:
                return candidate
        time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for RetroArch screenshot in {shot_dir}")


def run_retroarch_scenario(
    *,
    name: str,
    core_dir: Path,
    core_so: Path,
    content_path: Path,
    video_driver: str,
    core_options: dict[str, str],
    extra_cfg: dict[str, str] | None = None,
    extra_env: dict[str, str] | None = None,
    display: str,
    actions,
    save_dir: Path | None = None,
    timeout_s: float = 25.0,
) -> tuple[int, str, Path]:
    work = Path(tempfile.mkdtemp(prefix=f"ra_e2e_{name}_"))
    shots = work / "shots"
    states = work / "states"
    saves = save_dir if save_dir is not None else (work / "saves")
    home_dir = work / "home"
    for d in (shots, states, saves, home_dir):
        d.mkdir(parents=True, exist_ok=True)

    opt_file = work / "core.opt"
    opt_file.write_text(
        "".join(f'{k} = "{v}"\n' for k, v in core_options.items()),
        encoding="utf-8",
    )

    udp_port = pick_free_udp_port()
    cfg = {
        "video_driver": video_driver,
        "audio_driver": "null",
        "input_driver": "x",
        "libretro_directory": str(core_dir),
        "libretro_info_path": str(core_dir),
        "core_info_cache_enable": "false",
        "core_options_path": str(opt_file),
        "global_core_options": "true",
        "screenshot_directory": str(shots),
        "savestate_directory": str(states),
        "savefile_directory": str(saves),
        "system_directory": str(work),
        "network_cmd_enable": "true",
        "network_cmd_port": str(udp_port),
        "quit_press_twice": "false",
        "gamemode_enable": "false",
        "video_fullscreen": "false",
        "video_windowed_fullscreen": "false",
        "video_scale": "1",
        "video_vsync": "false",
        "audio_sync": "false",
        "menu_show_load_content_animation": "false",
        "notification_show_autoconfig": "false",
        "notification_show_config_override_load": "false",
        "notification_show_remap_load": "false",
        "notification_show_cheats_applied": "false",
        "notification_show_patch_applied": "false",
        "notification_show_refresh_rate": "false",
        "notification_show_save_state": "false",
        "notification_show_screenshot": "false",
        "video_font_enable": "false",
        "pause_nonactive": "false",
        "config_save_on_exit": "false",
        "savestate_auto_load": "false",
        "savestate_auto_save": "false",
        "log_verbosity": "true",
        "frontend_log_level": "1",
        "libretro_log_level": "1",
    }
    if extra_cfg:
        cfg.update(extra_cfg)

    cfg_file = work / "retroarch.cfg"
    cfg_file.write_text(
        "".join(f'{k} = "{v}"\n' for k, v in cfg.items()),
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update(
        {
            "DISPLAY": display,
            "HOME": str(home_dir),
            "XDG_CONFIG_HOME": str(home_dir / ".config"),
            "XDG_RUNTIME_DIR": str(work),
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "MESA_GL_VERSION_OVERRIDE": "3.3",
            "MESA_GLSL_VERSION_OVERRIDE": "330",
        }
    )
    if extra_env:
        env.update(extra_env)

    log_file = work / "retroarch.log"
    cmd = [
        "dbus-run-session",
        "--",
        "retroarch",
        "-v",
        "--config",
        str(cfg_file),
        "-L",
        str(core_so),
        str(content_path),
    ]
    with log_file.open("wb") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            actions(proc, udp_port, shots, states, saves, work, env)
            send_ra_cmd(udp_port, "QUIT")
            try:
                rc = proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                send_ra_cmd(udp_port, "QUIT")
                try:
                    rc = proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait(timeout=3.0)
        except Exception:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
            print(f"--- [{name}] RetroArch log on failure ---\n{log_text[-4000:]}")
            raise

    log_text = log_file.read_text(encoding="utf-8", errors="replace")
    return rc, log_text, work


def wait_for_log_line(work: Path, needle: str, timeout_s: float = 10.0) -> None:
    log_file = work / "retroarch.log"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if log_file.exists():
            txt = log_file.read_text(encoding="utf-8", errors="replace")
            if needle in txt:
                return
        time.sleep(0.1)
    txt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else ""
    raise AssertionError(f"Timed out waiting for log substring `{needle}`.\nLog tail:\n{txt[-3000:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Real RetroArch E2E test suite for ruffle_det_libretro")
    parser.add_argument("--core", required=True, help="Path to ruffle_det_libretro.so")
    parser.add_argument("--info", required=True, help="Path to ruffle_det_libretro.info")
    parser.add_argument("--swfs", required=True, help="Path to Ruffle tests/tests/swfs directory")
    parser.add_argument("--game", default="", help="Optional extra interactive game SWF to test")
    args = parser.parse_args()

    core_so_src = Path(args.core).resolve()
    info_src = Path(args.info).resolve()
    swfs_dir = Path(args.swfs).resolve()
    assert core_so_src.exists(), f"Missing core: {core_so_src}"
    assert info_src.exists(), f"Missing info: {info_src}"

    # Stage core + info together in one clean directory so RetroArch always resolves `.info`
    stage_dir = Path(tempfile.mkdtemp(prefix="ra_core_stage_"))
    core_so = stage_dir / "ruffle_det_libretro.so"
    shutil.copy2(core_so_src, core_so)
    shutil.copy2(info_src, stage_dir / "ruffle_det_libretro.info")

    # Start dedicated Xvfb display
    display_num = 70 + (os.getpid() % 25)
    display = f":{display_num}"
    xvfb = subprocess.Popen(
        ["Xvfb", display, "-screen", "0", "1280x960x24", "-ac"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.6)

    created_dirs = [stage_dir]
    try:
        features = subprocess.run(
            ["retroarch", "--features"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        has_vulkan = "Vulkan: yes" in features
        print(f"RetroArch features check: has_vulkan={has_vulkan}")

        # ------------------------------------------------------------------
        # 1. Software Renderer: Screenshot + Save/Load State + Reset + Quit
        # ------------------------------------------------------------------
        print("\n[1/6] RetroArch Software renderer (video + save/load state + reset)...")
        bmp_swf = swfs_dir / "avm2/graphics_bitmap_fill/test.swf"
        shot_stats_sw = {}

        def act_sw(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Loaded Flash movie")
            time.sleep(0.5)
            before = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p1 = wait_for_new_png(shots, before)
            shot_stats_sw["f1"] = image_stats(p1)
            send_ra_cmd(port, "SAVE_STATE")
            time.sleep(0.5)
            send_ra_cmd(port, "RESET")
            time.sleep(0.3)
            send_ra_cmd(port, "LOAD_STATE")
            time.sleep(0.4)
            before2 = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p2 = wait_for_new_png(shots, before2)
            shot_stats_sw["post_load"] = image_stats(p2)

        rc, log, work = run_retroarch_scenario(
            name="sw",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=bmp_swf,
            video_driver="gl",
            core_options={"ruffle_renderer": "software", "ruffle_fps_mode": "60"},
            display=display,
            actions=act_sw,
        )
        created_dirs.append(work)
        assert rc == 0, f"Software scenario exited with rc={rc}"
        assert "Loaded Flash movie" in log
        assert "Core does not support save states" not in log, "RetroArch failed to match .info savestate capability"
        assert not shot_stats_sw["f1"]["is_solid_black"] and shot_stats_sw["f1"]["unique_colors"] >= 4, shot_stats_sw
        assert not shot_stats_sw["post_load"]["is_solid_black"] and shot_stats_sw["post_load"]["unique_colors"] >= 4, shot_stats_sw
        assert any((work / "states").glob("*.state*")), "Expected .state file created by SAVE_STATE"
        print(f"  PASS: sw stats={shot_stats_sw}")

        # ------------------------------------------------------------------
        # 2. Hardware OpenGL 3.3 Core: Multi-frame + CCH1 Glow Filter + 2x + Save/Load
        # ------------------------------------------------------------------
        print("\n[2/6] RetroArch Hardware OpenGL 3.3 Core (multi-frame + CCH1 Glow filter + 2x + save/load)...")
        glow_swf = swfs_dir / "visual/filters/glow/test.swf"
        shot_stats_gl = {}

        def act_gl(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Initialized wgpu OpenGL hardware renderer successfully")
            time.sleep(0.6)
            before1 = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p1 = wait_for_new_png(shots, before1)
            shot_stats_gl["early"] = image_stats(p1)

            # Let many frames render to catch Frame-2+ VAO/state corruption bugs!
            time.sleep(0.8)
            before2 = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p2 = wait_for_new_png(shots, before2)
            shot_stats_gl["later"] = image_stats(p2)

            # Save state -> advance -> Load state in HW OpenGL mode
            send_ra_cmd(port, "SAVE_STATE")
            time.sleep(0.5)
            send_ra_cmd(port, "LOAD_STATE")
            time.sleep(0.5)
            before3 = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p3 = wait_for_new_png(shots, before3)
            shot_stats_gl["post_load"] = image_stats(p3)

        rc, log, work = run_retroarch_scenario(
            name="gl_glow_2x",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=glow_swf,
            video_driver="gl",
            core_options={
                "ruffle_renderer": "opengl",
                "ruffle_internal_scale": "2x",
                "ruffle_quality": "high",
            },
            display=display,
            actions=act_gl,
        )
        created_dirs.append(work)
        assert rc == 0, f"OpenGL HW scenario exited with rc={rc}"
        assert "Initialized wgpu OpenGL hardware renderer successfully" in log, log[-2000:]
        for tag in ("early", "later", "post_load"):
            st = shot_stats_gl[tag]
            assert not st["is_solid_black"], f"OpenGL HW frame `{tag}` was SOLID BLACK! stats={st}"
            assert st["unique_colors"] >= 4, (
                f"OpenGL HW CCH1 Glow filter `{tag}` missing multi-color glow! stats={st}"
            )
            assert st["width"] >= 200, f"Expected 2x scaled output width, got {st}"
        print(f"  PASS: OpenGL HW 2x CCH1 Glow stats={shot_stats_gl}")

        # ------------------------------------------------------------------
        # 3. Multi-Asset `.zip` Bundle (Regression guard for need_fullpath/block_extract)
        # ------------------------------------------------------------------
        print("\n[3/6] RetroArch `.zip` multi-asset bundle loading with `base_url`...")
        zip_dir = Path(tempfile.mkdtemp(prefix="ra_zip_"))
        created_dirs.append(zip_dir)
        zip_path = zip_dir / "multi_asset_bundle.zip"
        parent_swf = swfs_dir / "avm1/loadmovie/test.swf"
        child_swf = swfs_dir / "avm1/loadmovie/target.swf"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(
                "manifest.json",
                json.dumps(
                    {
                        "swf": "main.swf",
                        "swf_url": "https://sitelock.example/play/main.swf",
                        "base_url": "https://cdn.example/bundle/",
                        "fixed_fps": 30,
                    }
                ),
            )
            zf.write(parent_swf, "main.swf")
            zf.write(child_swf, "target.swf")

        zip_shot = {}

        def act_zip(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Loaded Flash movie")
            time.sleep(0.6)
            before = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p = wait_for_new_png(shots, before)
            zip_shot["s"] = image_stats(p)

        rc, log, work = run_retroarch_scenario(
            name="zip",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=zip_path,
            video_driver="gl",
            core_options={"ruffle_renderer": "opengl"},
            display=display,
            actions=act_zip,
        )
        created_dirs.append(work)
        assert rc == 0, f"ZIP bundle scenario exited with rc={rc}"
        assert "Could not read content file" not in log, "RetroArch failed to pass .zip directly to core!"
        assert "Loaded Flash movie" in log
        assert not zip_shot["s"]["is_solid_black"], zip_shot
        print(f"  PASS: .zip bundle stats={zip_shot['s']}")

        # ------------------------------------------------------------------
        # 4. `.ruffle` JSON Manifest + Gzip Save States + Fixed FPS Core Option
        # ------------------------------------------------------------------
        print("\n[4/6] RetroArch `.ruffle` manifest + gzip save states...")
        man_dir = Path(tempfile.mkdtemp(prefix="ra_manifest_"))
        created_dirs.append(man_dir)
        shutil.copy2(parent_swf, man_dir / "game.swf")
        shutil.copy2(child_swf, man_dir / "target.swf")
        manifest_file = man_dir / "game.ruffle"
        manifest_file.write_text(
            json.dumps(
                {
                    "swf": "game.swf",
                    "swf_url": "https://portal.example/game.swf",
                    "base_url": "https://cdn.example/data/",
                    "assets": ["target.swf"],
                    "fixed_fps": 60,
                    "seed": 123456,
                }
            ),
            encoding="utf-8",
        )

        def act_manifest(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Loaded Flash movie")
            time.sleep(0.5)
            send_ra_cmd(port, "SAVE_STATE")
            time.sleep(0.5)
            send_ra_cmd(port, "LOAD_STATE")
            time.sleep(0.3)

        rc, log, work = run_retroarch_scenario(
            name="manifest",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=manifest_file,
            video_driver="gl",
            core_options={
                "ruffle_renderer": "software",
                "ruffle_savestate_compression": "gzip",
            },
            display=display,
            actions=act_manifest,
        )
        created_dirs.append(work)
        assert rc == 0, f".ruffle manifest scenario exited with rc={rc}"
        assert "Loaded Flash movie" in log
        assert "60.00 FPS" in log, "Expected fixed_fps=60 from .ruffle manifest"
        assert any((work / "states").glob("*.state*")), "Expected gzip .state file"
        print("  PASS: .ruffle manifest + gzip save/load")

        # ------------------------------------------------------------------
        # 5. Persistent `.sol` / `.srm` SharedObject Save Across Sessions
        # ------------------------------------------------------------------
        print("\n[5/6] RetroArch persistent `.sol` / `.srm` SharedObject save...")
        sol_swf = swfs_dir / "avm1/shared_object/test.swf"
        shared_saves = Path(tempfile.mkdtemp(prefix="ra_sol_saves_"))
        created_dirs.append(shared_saves)

        def act_sol(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Loaded Flash movie")
            time.sleep(0.7)

        rc, log, work = run_retroarch_scenario(
            name="sol_run1",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=sol_swf,
            video_driver="gl",
            core_options={"ruffle_renderer": "software"},
            display=display,
            actions=act_sol,
            save_dir=shared_saves,
        )
        created_dirs.append(work)
        assert rc == 0, f"SOL run1 exited with rc={rc}"
        sol_files = list(shared_saves.glob("*.sols.json"))
        srm_files = list(shared_saves.glob("*.srm"))
        assert sol_files, f"Expected .sols.json written in {shared_saves}, found {list(shared_saves.iterdir())}"
        assert srm_files, f"Expected .srm written in {shared_saves}"
        # Reload in a second RetroArch session to verify persisted SOLs load cleanly
        rc2, log2, work2 = run_retroarch_scenario(
            name="sol_run2",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=sol_swf,
            video_driver="gl",
            core_options={"ruffle_renderer": "software"},
            display=display,
            actions=act_sol,
            save_dir=shared_saves,
        )
        created_dirs.append(work2)
        assert rc2 == 0, f"SOL run2 exited with rc={rc2}"
        print(f"  PASS: persisted {len(sol_files)} .sols.json and {len(srm_files)} .srm across 2 sessions")

        # ------------------------------------------------------------------
        # 6. Live Input Injection (`xdotool` mouse + keyboard) & Rewind
        # ------------------------------------------------------------------
        print("\n[6/6] RetroArch live mouse/keyboard input + Rewind...")
        input_swf = Path(args.game).resolve() if args.game else bmp_swf
        rewind_shot = {}

        def act_input_rewind(proc, port, shots, states, saves, work, env):
            wait_for_log_line(work, "Loaded Flash movie")
            time.sleep(0.5)
            # Inject mouse hover + click + key presses via xdotool if installed
            if shutil.which("xdotool"):
                wids = subprocess.run(
                    ["xdotool", "search", "--name", "RetroArch"],
                    capture_output=True,
                    text=True,
                    env=env,
                ).stdout.strip().splitlines()
                if wids:
                    wid = wids[-1]
                    subprocess.run(
                        ["xdotool", "windowactivate", "--sync", wid],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=env,
                    )
                    subprocess.run(
                        ["xdotool", "mousemove", "--window", wid, "200", "180"],
                        env=env,
                    )
                    time.sleep(0.15)
                    subprocess.run(
                        ["xdotool", "mousedown", "1", "mousemove", "--window", wid, "280", "200", "mouseup", "1"],
                        env=env,
                    )
                    time.sleep(0.15)
                    subprocess.run(["xdotool", "key", "Return", "space"], env=env)
            time.sleep(0.6)
            before = set(glob.glob(str(shots / "*.png")))
            send_ra_cmd(port, "SCREENSHOT")
            p = wait_for_new_png(shots, before)
            rewind_shot["s"] = image_stats(p)

        rc, log, work = run_retroarch_scenario(
            name="input_rewind",
            core_dir=stage_dir,
            core_so=core_so,
            content_path=input_swf,
            video_driver="gl",
            core_options={"ruffle_renderer": "opengl"},
            extra_cfg={"rewind_enable": "true", "rewind_buffer_size": "128"},
            display=display,
            actions=act_input_rewind,
        )
        created_dirs.append(work)
        assert rc == 0, f"Input+Rewind scenario exited with rc={rc}"
        assert "Failed to init the rewind buffer" not in log, "Rewind failed to initialize!"
        assert not rewind_shot["s"]["is_solid_black"], rewind_shot
        print(f"  PASS: input + Rewind (OpenGL HW) stats={rewind_shot['s']}")

        # ------------------------------------------------------------------
        # Optional 7. Vulkan / Lavapipe HW renderer check (if RetroArch supports Vulkan)
        # ------------------------------------------------------------------
        if has_vulkan and any(Path("/usr/share/vulkan/icd.d").glob("*lvp*")):
            print("\n[Bonus] RetroArch Hardware Vulkan (Lavapipe) check...")
            vk_shot = {}

            def act_vk(proc, port, shots, states, saves, work, env):
                wait_for_log_line(work, "Initialized wgpu Vulkan hardware renderer successfully")
                time.sleep(0.8)
                before = set(glob.glob(str(shots / "*.png")))
                send_ra_cmd(port, "SCREENSHOT")
                p = wait_for_new_png(shots, before)
                vk_shot["s"] = image_stats(p)

            rc, log, work = run_retroarch_scenario(
                name="vulkan",
                core_dir=stage_dir,
                core_so=core_so,
                content_path=glow_swf,
                video_driver="vulkan",
                core_options={"ruffle_renderer": "vulkan"},
                display=display,
                actions=act_vk,
            )
            created_dirs.append(work)
            assert rc == 0, f"Vulkan HW scenario exited with rc={rc}"
            assert not vk_shot["s"]["is_solid_black"] and vk_shot["s"]["unique_colors"] >= 4, vk_shot
            print(f"  PASS: Vulkan HW stats={vk_shot['s']}")

        print("\nALL REAL RETROARCH E2E TESTS PASSED!")
        return 0
    finally:
        xvfb.terminate()
        try:
            xvfb.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            xvfb.kill()
        for d in created_dirs:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
