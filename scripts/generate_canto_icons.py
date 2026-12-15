"""Rasterize canonical Canto Icon 1C SVG into extension PNG assets.

Renderer fallback order (never draws curves with Pillow):
1. Playwright headless Chromium (``playwright.sync_api``)
2. Local headless Chromium / Microsoft Edge via CDP (reusing ``agent.html_render``)
3. ``cairosvg.svg2png``

With ``--verify``, inspects the generated PNGs using Pillow strictly read-only.
"""
from __future__ import annotations

import argparse
import base64
import inspect
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.html_render import _find_browser, _kill_process_tree  # noqa: E402

ICON_SIZES: tuple[int, ...] = (16, 48, 128)
OUTPUT_DIR = REPO_ROOT / "extension" / "icons"
_CDP_PORT_RE = re.compile(r"DevTools listening on ws://[^:\s]+:(\d+)/")


def build_icon_svg(size: int) -> str:
    """Return canonical Canto Icon 1C SVG using optical stroke/dot at <=18px."""
    stroke_width = "5.0" if size <= 18 else "3.8"
    dot_radius = "4.5" if size <= 18 else "3.8"
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 64 64" '
        'fill="none" xmlns="http://www.w3.org/2000/svg">\n'
        '  <path d="M16 25C16 13.5 24.5 6 38.5 6C44.5 6 48 8.8 48 13.5V56.8'
        'C48 58.25 46.32 59.05 45.2 58.13L32 47.4L18.8 58.13'
        'C17.68 59.05 16 58.25 16 56.8V25Z" fill="#1B6B50"/>\n'
        '  <path d="M39.5 14.5C29.5 16.5 24 23.2 24 32.2C24 36.8 26.8 39.8 '
        f'31.5 39.8C35.2 39.8 38.2 37.7 39.5 34.8" stroke="#FFFFFF" '
        f'stroke-width="{stroke_width}" stroke-linecap="round"/>\n'
        f'  <circle cx="38.5" cy="25.5" r="{dot_radius}" fill="#B4691E"/>\n'
        "</svg>"
    )


def _wrap_html(svg: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "html, body { margin: 0; padding: 0; width: 100%; height: 100%; "
        "background: transparent; overflow: hidden; } "
        "svg { display: block; }"
        f"</style></head><body>{svg}</body></html>"
    )


def _render_via_playwright(sizes: tuple[int, ...]) -> tuple[Optional[dict[int, bytes]], str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        return None, f"not installed ({exc})"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(device_scale_factor=1)
                rendered: dict[int, bytes] = {}
                for size in sizes:
                    page.set_viewport_size({"width": size, "height": size})
                    page.set_content(_wrap_html(build_icon_svg(size)))
                    rendered[size] = page.screenshot(
                        omit_background=True,
                        clip={"x": 0, "y": 0, "width": size, "height": size},
                    )
                return rendered, ""
            finally:
                browser.close()
    except Exception as exc:
        return None, f"launch/render failed ({exc})"


def _discover_cdp_port(proc: subprocess.Popen, user_data_dir: Path, err_path: Path, timeout: float = 15.0) -> int:
    deadline = time.monotonic() + timeout
    active_port_file = user_data_dir / "DevToolsActivePort"
    while time.monotonic() < deadline:
        if active_port_file.is_file():
            try:
                lines = active_port_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines and lines[0].strip().isdigit() and int(lines[0].strip()) > 0:
                    return int(lines[0].strip())
            except OSError:
                pass
        if err_path.is_file():
            try:
                match = _CDP_PORT_RE.search(err_path.read_text(encoding="utf-8", errors="replace"))
                if match:
                    return int(match.group(1))
            except OSError:
                pass
        if proc.poll() is not None:
            raise RuntimeError(f"browser exited prematurely (exit code {proc.returncode})")
        time.sleep(0.05)
    raise TimeoutError(f"timed out after {timeout:.1f}s waiting for CDP DevTools port")


def _http_json(opener: urllib.request.OpenerDirector, url: str, method: str = "GET"):
    req = urllib.request.Request(url, method=method)
    with opener.open(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_page_ws_url(port: int) -> str:
    # Bypass system HTTP proxies for localhost CDP discovery.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    targets = _http_json(opener, f"http://127.0.0.1:{port}/json/list")
    if isinstance(targets, list):
        for target in targets:
            if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                return target["webSocketDebuggerUrl"]
    new_url = f"http://127.0.0.1:{port}/json/new?about:blank"
    try:
        created = _http_json(opener, new_url, method="PUT")
    except urllib.error.HTTPError:
        created = _http_json(opener, new_url, method="GET")
    ws_url = created.get("webSocketDebuggerUrl") if isinstance(created, dict) else None
    if not ws_url:
        raise RuntimeError(f"no page webSocketDebuggerUrl available on CDP port {port}")
    return ws_url


def _cdp_call(
    ws,
    seq: itertools.count,
    method: str,
    params: Optional[dict] = None,
    timeout: float = 10.0,
) -> dict:
    msg_id = next(seq)
    ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for CDP response to {method}")
        try:
            raw = ws.recv(timeout=remaining)
        except TimeoutError as exc:
            raise TimeoutError(f"Timed out waiting for CDP response to {method}") from exc
        if not raw:
            continue
        payload = json.loads(raw)
        if payload.get("id") != msg_id:
            continue
        if "error" in payload:
            raise RuntimeError(f"CDP {method} failed: {payload['error']}")
        return payload.get("result", {})


def _render_via_cdp(sizes: tuple[int, ...]) -> tuple[Optional[dict[int, bytes]], str]:
    try:
        from websockets.sync.client import connect as ws_connect
    except ImportError as exc:
        return None, f"websockets unavailable ({exc})"
    browser_path = _find_browser()
    if not browser_path:
        return None, "no Chromium/Edge binary found via _find_browser()"

    temp_dir = Path(tempfile.mkdtemp(prefix="canto_icon_cdp_"))
    err_path = temp_dir / "browser_stderr.log"
    proc: Optional[subprocess.Popen] = None
    try:
        # Redirect stderr to a file so Windows pipe buffers never deadlock.
        with err_path.open("wb") as err_file:
            proc = subprocess.Popen(
                [
                    browser_path,
                    "--headless=new",
                    "--remote-debugging-port=0",
                    f"--user-data-dir={temp_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-gpu",
                    "--disable-extensions",
                    "--hide-scrollbars",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=err_file,
                start_new_session=(os.name != "nt"),
            )
        port = _discover_cdp_port(proc, temp_dir, err_path)
        ws_url = _get_page_ws_url(port)
        connect_kwargs: dict = {"open_timeout": 10, "close_timeout": 5}
        if "proxy" in inspect.signature(ws_connect).parameters:
            connect_kwargs["proxy"] = None

        rendered: dict[int, bytes] = {}
        seq = itertools.count(1)
        with ws_connect(ws_url, **connect_kwargs) as ws:
            _cdp_call(ws, seq, "Page.enable")
            frame_tree = _cdp_call(ws, seq, "Page.getFrameTree")
            frame_id = frame_tree["frameTree"]["frame"]["id"]
            _cdp_call(
                ws,
                seq,
                "Emulation.setDefaultBackgroundColorOverride",
                {"color": {"r": 0, "g": 0, "b": 0, "a": 0}},
            )
            for size in sizes:
                _cdp_call(
                    ws,
                    seq,
                    "Emulation.setDeviceMetricsOverride",
                    {"width": size, "height": size, "deviceScaleFactor": 1, "mobile": False},
                )
                _cdp_call(
                    ws,
                    seq,
                    "Page.setDocumentContent",
                    {"frameId": frame_id, "html": _wrap_html(build_icon_svg(size))},
                )
                shot = _cdp_call(
                    ws,
                    seq,
                    "Page.captureScreenshot",
                    {
                        "format": "png",
                        "clip": {"x": 0, "y": 0, "width": size, "height": size, "scale": 1},
                        "omitBackground": True,
                    },
                )
                rendered[size] = base64.b64decode(shot["data"])
        return rendered, ""
    except Exception as exc:
        return None, f"CDP render failed ({exc})"
    finally:
        if proc is not None:
            _kill_process_tree(proc)
        shutil.rmtree(temp_dir, ignore_errors=True)


def _render_via_cairosvg(sizes: tuple[int, ...]) -> tuple[Optional[dict[int, bytes]], str]:
    try:
        import cairosvg
    except ImportError as exc:
        return None, f"not installed ({exc})"
    try:
        rendered = {
            size: cairosvg.svg2png(
                bytestring=build_icon_svg(size).encode("utf-8"),
                output_width=size,
                output_height=size,
            )
            for size in sizes
        }
        return rendered, ""
    except Exception as exc:
        return None, f"cairosvg failed ({exc})"


def render_icons(sizes: tuple[int, ...] = ICON_SIZES) -> tuple[str, dict[int, bytes]]:
    """Render all requested icon sizes using the first available SVG engine."""
    renderers = (
        ("Playwright headless Chromium", _render_via_playwright),
        ("Local Chromium/Edge CDP", _render_via_cdp),
        ("cairosvg", _render_via_cairosvg),
    )
    failures: list[str] = []
    for name, fn in renderers:
        pngs, reason = fn(sizes)
        if pngs is not None:
            return name, pngs
        failures.append(f"- {name}: {reason}")
    raise RuntimeError("All 3 SVG renderers failed:\n" + "\n".join(failures))


def _write_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _find_pixel(
    rgba,
    size: int,
    center: tuple[float, float],
    radius: int,
    predicate: Callable[[int, int, int, int], bool],
) -> Optional[tuple[int, int, tuple[int, int, int, int]]]:
    cx, cy = center
    best: Optional[tuple[float, int, int, tuple[int, int, int, int]]] = None
    for y in range(max(0, round(cy) - radius), min(size, round(cy) + radius + 1)):
        for x in range(max(0, round(cx) - radius), min(size, round(cx) + radius + 1)):
            r, g, b, a = rgba[x, y]
            if predicate(r, g, b, a):
                dist = (x - cx) ** 2 + (y - cy) ** 2
                if best is None or dist < best[0]:
                    best = (dist, x, y, (r, g, b, a))
    return None if best is None else (best[1], best[2], best[3])


def verify_icon_png(path: Path, size: int) -> str:
    """Inspect a generated icon PNG strictly read-only with Pillow."""
    from PIL import Image

    with Image.open(path) as img:
        if img.size != (size, size):
            raise AssertionError(f"{path.name}: expected size {(size, size)}, got {img.size}")
        if img.mode != "RGBA":
            raise AssertionError(f"{path.name}: expected mode 'RGBA', got {img.mode!r}")
        rgba = img.load()

        for corner in ((0, 0), (size - 1, 0), (0, size - 1), (size - 1, size - 1)):
            alpha = rgba[corner[0], corner[1]][3]
            if alpha != 0:
                raise AssertionError(
                    f"{path.name}: corner {corner} is not transparent (alpha={alpha})"
                )

        emerald_center = (32.0 / 64.0 * size, 11.0 / 64.0 * size)
        emerald = _find_pixel(
            rgba,
            size,
            emerald_center,
            radius=max(1, round(size * 0.06)),
            predicate=lambda r, g, b, a: g > r + 40 and g > b + 15 and a > 200,
        )
        if emerald is None:
            raise AssertionError(
                f"{path.name}: missing emerald bookmark pixel near {emerald_center}"
            )

        dot_center = (38.5 / 64.0 * size, 25.5 / 64.0 * size)
        dot_radius = max(2, round(size * 0.08))
        golden = _find_pixel(
            rgba,
            size,
            dot_center,
            radius=dot_radius,
            predicate=lambda r, g, b, a: r > 140 and g > 80 and b < 90 and a > 200,
        )
        if golden is None:
            raise AssertionError(
                f"{path.name}: missing golden dot pixel within radius {dot_radius} of {dot_center}"
            )

    return (
        f"PASS {path.name}: size={size}x{size} RGBA, {path.stat().st_size}B, "
        f"corners_alpha=0, emerald@({emerald[0]},{emerald[1]})={emerald[2]}, "
        f"golden@({golden[0]},{golden[1]})={golden[2]}"
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Canto Icon 1C extension PNGs.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify generated PNG dimensions, transparency, emerald fill, and golden dot.",
    )
    args = parser.parse_args(argv)

    try:
        renderer_name, pngs = render_icons(ICON_SIZES)
        print(f"Renderer: {renderer_name}")
        for size in ICON_SIZES:
            target = OUTPUT_DIR / f"icon{size}.png"
            _write_atomic(target, pngs[size])
            print(f"Wrote {target.relative_to(REPO_ROOT)} ({len(pngs[size])} bytes)")
        if args.verify:
            for size in ICON_SIZES:
                print(verify_icon_png(OUTPUT_DIR / f"icon{size}.png", size))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
