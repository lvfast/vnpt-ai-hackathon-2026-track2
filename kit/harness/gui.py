"""Unified GUI controller for both Track 2 GUI architectures:
1) `desktop` HTTP mode (`http://gui.local:8000`, token at `/app/.gui_token`, 1280x720 Chromium desktop)
2) `x11` mode (`DISPLAY=:99`, 1280x800 Xvfb desktop app via `import` + `xdotool` + `xclip` UTF-8 paste)

Includes automatic 100px pixel-coordinate grid overlay for accurate clicking and full-res crop zoom
for inspecting stamps, signatures, and small text on screen.
"""
from __future__ import annotations

import json
import shlex
from typing import Any

from harbor.environments.base import BaseEnvironment

GUI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "gui_screenshot",
            "description": (
                "Capture the current GUI desktop screen. By default draws a 100px pixel-coordinate grid "
                "(x horizontal, y vertical) so you can click accurately. Pass `crop_pixels` [x1, y1, x2, y2] "
                "in screen pixel coordinates (with grid disabled automatically) to zoom in at crisp full resolution "
                "on dense tables, vouchers, red stamps, or signatures."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "draw_grid": {
                        "type": "boolean",
                        "description": "Overlay pixel coordinate grid every 100px (default true when not cropping).",
                    },
                    "crop_pixels": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] in exact screen pixel coordinates to zoom into a region.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "gui_action",
            "description": (
                "Execute one GUI action (or a short sequence of `actions`) on the virtual screen, "
                "then automatically capture and return the updated gridded screenshot. "
                "Supported action types: "
                "`click` (x, y, optional button='left'|'right'), "
                "`double_click` (x, y), "
                "`triple_click` (x, y — select a whole line/field), "
                "`drag` (x, y, to_x, to_y), "
                "`type` (text — full UTF-8 Vietnamese accents supported; optional clear_first=true to Ctrl+A & BackSpace first), "
                "`key` (keys — e.g. ['Return'], ['Tab'], ['ctrl', 'a'], ['Page_Down']), "
                "`scroll` (x, y, dy — negative dy scrolls down, positive dy scrolls up), "
                "`wait` (seconds)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["click", "double_click", "triple_click", "drag", "type", "key", "scroll", "wait"],
                        "description": "Single action type (omit if passing `actions` list).",
                    },
                    "x": {"type": "integer", "description": "Screen pixel X coordinate."},
                    "y": {"type": "integer", "description": "Screen pixel Y coordinate."},
                    "to_x": {"type": "integer", "description": "Drag destination pixel X."},
                    "to_y": {"type": "integer", "description": "Drag destination pixel Y."},
                    "button": {"type": "string", "description": "Mouse button ('left' default, 'right', 'middle')."},
                    "text": {"type": "string", "description": "UTF-8 text to type (preserve full Vietnamese accents!)."},
                    "clear_first": {
                        "type": "boolean",
                        "description": "If true on `type`, selects all (Ctrl+A) and clears before typing.",
                    },
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Key or key chord as list of strings, e.g. ['Return'], ['Tab'], ['ctrl', 'a'].",
                    },
                    "dy": {
                        "type": "integer",
                        "description": "Scroll wheel ticks (negative = scroll down, positive = scroll up, e.g. -5 or 5).",
                    },
                    "seconds": {"type": "number", "description": "Seconds to wait (0.2 to 10)."},
                    "actions": {
                        "type": "array",
                        "description": "Optional short batch of action objects (max 6) executed sequentially before screenshot.",
                        "items": {"type": "object"},
                    },
                    "capture_after": {
                        "type": "boolean",
                        "description": "Capture fresh gridded screenshot after executing action(s) (default true).",
                    },
                },
            },
        },
    },
]


_GUI_RUNNER_SCRIPT = r"""
import base64, hashlib, json, os, pathlib, subprocess, sys, tempfile, time, urllib.error, urllib.request

req_data = json.loads(sys.argv[1])
op = req_data["op"]          # "screenshot" or "action"
mode = req_data["mode"]      # "desktop" (gui.local:8000) or "x11" (DISPLAY=:99)

def get_token() -> str:
    p = pathlib.Path("/app/.gui_token")
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""

def desktop_request(method: str, path: str, payload=None, timeout: float = 15.0) -> bytes:
    tok = get_token()
    headers = {"Authorization": f"Bearer {tok}"} if tok else {}
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(f"http://gui.local:8000{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()

def ensure_x11():
    if not pathlib.Path("/tmp/.X11-unix/X99").exists():
        subprocess.Popen(
            ["Xvfb", ":99", "-screen", "0", "1280x800x24", "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        time.sleep(1.2)

def capture_raw_png(dst_path: str):
    if mode == "desktop":
        raw = desktop_request("GET", "/v1/screenshot", timeout=15.0)
        pathlib.Path(dst_path).write_bytes(raw)
    else:
        ensure_x11()
        env = {**os.environ, "DISPLAY": ":99"}
        r = subprocess.run(["import", "-window", "root", dst_path], env=env, capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            raise RuntimeError(f"import screenshot failed: {r.stderr.strip()}")

def capture_raw_hash():
    try:
        with tempfile.TemporaryDirectory(prefix="hguih_") as td:
            raw_png = os.path.join(td, "raw.png")
            capture_raw_png(raw_png)
            return hashlib.sha256(pathlib.Path(raw_png).read_bytes()).hexdigest()
    except Exception:
        return None

def render_screenshot(draw_grid: bool, crop_pixels):
    with tempfile.TemporaryDirectory(prefix="hgui_") as td:
        raw_png = os.path.join(td, "raw.png")
        capture_raw_png(raw_png)
        raw_sha256 = hashlib.sha256(pathlib.Path(raw_png).read_bytes()).hexdigest()

        ident = subprocess.run(["identify", "-format", "%w %h", raw_png], capture_output=True, text=True, timeout=10)
        if ident.returncode != 0:
            raise RuntimeError(f"identify failed: {ident.stderr.strip()}")
        w, h = map(int, ident.stdout.strip().split()[:2])

        out_png = os.path.join(td, "out.png")
        cmd = ["convert", raw_png]

        if crop_pixels and len(crop_pixels) == 4:
            x1, y1, x2, y2 = [int(v) for v in crop_pixels]
            x1 = max(0, min(w - 2, x1))
            y1 = max(0, min(h - 2, y1))
            x2 = max(x1 + 2, min(w, x2))
            y2 = max(y1 + 2, min(h, y2))
            cw, ch = x2 - x1, y2 - y1
            cmd += ["-crop", f"{cw}x{ch}+{x1}+{y1}", "+repage", "-resize", "1400x1400>", "-strip", out_png]
            out_meta = {"screen_w": w, "screen_h": h, "crop": [x1, y1, x2, y2], "raw_sha256": raw_sha256}
        else:
            if draw_grid:
                # Subtle 50px dashed/light lines + clear 100px grid lines with coordinate badges
                draw_ops = []
                cmd += ["-strokewidth", "1"]
                # Minor 50px lines
                minor = []
                for x in range(50, w, 100):
                    minor.append(f"line {x},0 {x},{h}")
                for y in range(50, h, 100):
                    minor.append(f"line 0,{y} {w},{y}")
                if minor:
                    cmd += ["-stroke", "rgba(0,140,255,0.20)", "-draw", " ".join(minor)]

                # Major 100px lines
                major = []
                for x in range(100, w, 100):
                    major.append(f"line {x},0 {x},{h}")
                for y in range(100, h, 100):
                    major.append(f"line 0,{y} {w},{y}")
                if major:
                    cmd += ["-stroke", "rgba(220,30,30,0.45)", "-draw", " ".join(major)]

                # Coordinate labels along top and left edges
                labels = []
                for x in range(100, w, 100):
                    labels.append(f"fill rgba(0,0,0,0.72) rectangle {x-18},0 {x+18},15 fill yellow text {x-15},12 '{x}'")
                for y in range(100, h, 100):
                    labels.append(f"fill rgba(0,0,0,0.72) rectangle 0,{y-9} 30,{y+7} fill yellow text 2,{y+4} '{y}'")
                if labels:
                    cmd += ["-stroke", "none", "-pointsize", "11", "-draw", " ".join(labels)]

            cmd += ["-strip", out_png]
            out_meta = {"screen_w": w, "screen_h": h, "crop": None, "raw_sha256": raw_sha256}

        conv = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if conv.returncode != 0:
            raise RuntimeError(f"convert failed: {conv.stderr.strip()}")

        raw_out = pathlib.Path(out_png).read_bytes()
        out_meta["bytes"] = len(raw_out)
        out_meta["b64"] = base64.b64encode(raw_out).decode("ascii")
        return out_meta

def normalize_keys(k_val) -> list[str]:
    if isinstance(k_val, list):
        out = []
        for item in k_val:
            s = str(item).strip()
            if "+" in s and len(s) > 1:
                out.extend(p.strip() for p in s.split("+") if p.strip())
            elif s:
                out.append(s)
        return out or ["Return"]
    if isinstance(k_val, str):
        s = k_val.strip()
        if "+" in s and len(s) > 1:
            return [p.strip() for p in s.split("+") if p.strip()]
        return [s] if s else ["Return"]
    return ["Return"]

XDO_KEY_MAP = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "shift": "shift",
    "super": "super",
    "meta": "super",
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "BackSpace",
    "delete": "Delete",
    "space": "space",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "pageup": "Page_Up",
    "page_up": "Page_Up",
    "pgup": "Page_Up",
    "pagedown": "Page_Down",
    "page_down": "Page_Down",
    "pgdn": "Page_Down",
    "home": "Home",
    "end": "End",
}

def exec_one_action(act: dict) -> str:
    atype = str(act.get("type") or act.get("action") or "").strip().lower()
    if not atype:
        raise ValueError("Missing action `type`")

    if mode == "desktop":
        if atype == "click":
            payload = {"type": "click", "x": int(act["x"]), "y": int(act["y"])}
            if act.get("button"):
                payload["button"] = str(act["button"])
            desktop_request("POST", "/v1/action", payload)
            return f"click({payload['x']}, {payload['y']})"
        elif atype == "double_click":
            payload = {"type": "double_click", "x": int(act["x"]), "y": int(act["y"])}
            desktop_request("POST", "/v1/action", payload)
            return f"double_click({payload['x']}, {payload['y']})"
        elif atype == "triple_click":
            # The desktop API has no native triple click: a double click followed immediately by a
            # click at the same point is interpreted by the browser as a triple click.
            x, y = int(act["x"]), int(act["y"])
            desktop_request("POST", "/v1/action", {"type": "double_click", "x": x, "y": y})
            desktop_request("POST", "/v1/action", {"type": "click", "x": x, "y": y})
            return f"triple_click({x}, {y})"
        elif atype == "drag":
            payload = {
                "type": "drag",
                "x": int(act["x"]),
                "y": int(act["y"]),
                "to_x": int(act["to_x"]),
                "to_y": int(act["to_y"]),
            }
            if act.get("button"):
                payload["button"] = str(act["button"])
            desktop_request("POST", "/v1/action", payload)
            return f"drag({payload['x']},{payload['y']} -> {payload['to_x']},{payload['to_y']})"
        elif atype == "type":
            if act.get("clear_first"):
                desktop_request("POST", "/v1/action", {"type": "key", "keys": ["ctrl", "a"]})
                time.sleep(0.1)
                desktop_request("POST", "/v1/action", {"type": "key", "keys": ["BackSpace"]})
                time.sleep(0.1)
            txt = str(act.get("text", ""))
            desktop_request("POST", "/v1/action", {"type": "type", "text": txt})
            return f"type({txt[:40]!r})"
        elif atype == "key":
            keys = normalize_keys(act.get("keys") or act.get("key"))
            desktop_request("POST", "/v1/action", {"type": "key", "keys": keys})
            return f"key({keys})"
        elif atype == "scroll":
            payload = {
                "type": "scroll",
                "x": int(act.get("x", 640)),
                "y": int(act.get("y", 360)),
                "dy": int(act.get("dy", -4)),
            }
            desktop_request("POST", "/v1/action", payload)
            return f"scroll(x={payload['x']}, y={payload['y']}, dy={payload['dy']})"
        elif atype == "wait":
            secs = max(0.1, min(float(act.get("seconds", 1.0)), 10.0))
            desktop_request("POST", "/v1/action", {"type": "wait", "seconds": secs})
            return f"wait({secs}s)"
        else:
            raise ValueError(f"Unsupported action type: {atype}")

    else:
        # X11 mode (DISPLAY=:99)
        ensure_x11()
        env = {**os.environ, "DISPLAY": ":99"}
        btn_map = {"left": "1", "middle": "2", "right": "3"}
        if atype == "click":
            x, y = int(act["x"]), int(act["y"])
            b = btn_map.get(str(act.get("button", "left")).lower(), "1")
            subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", b], env=env, check=True, timeout=6)
            return f"x11_click({x}, {y}, btn={b})"
        elif atype == "double_click":
            x, y = int(act["x"]), int(act["y"])
            subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", "--repeat", "2", "--delay", "80", "1"], env=env, check=True, timeout=6)
            return f"x11_double_click({x}, {y})"
        elif atype == "triple_click":
            x, y = int(act["x"]), int(act["y"])
            subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", "--repeat", "3", "--delay", "60", "1"], env=env, check=True, timeout=6)
            return f"x11_triple_click({x}, {y})"
        elif atype == "drag":
            x, y, tx, ty = int(act["x"]), int(act["y"]), int(act["to_x"]), int(act["to_y"])
            subprocess.run(["xdotool", "mousemove", str(x), str(y), "mousedown", "1", "mousemove", str(tx), str(ty), "mouseup", "1"], env=env, check=True, timeout=8)
            return f"x11_drag({x},{y}->{tx},{ty})"
        elif atype == "type":
            if act.get("clear_first"):
                subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+a", "BackSpace"], env=env, check=True, timeout=10)
                time.sleep(0.1)
            txt = str(act.get("text", ""))
            if all(ord(c) < 128 and c not in "\r\n\t" for c in txt):
                subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "18", "--", txt], env=env, check=True, timeout=20)
            else:
                # Full UTF-8 Vietnamese accents via xclip clipboard + Ctrl+V
                data_bytes = txt.encode("utf-8")
                for sel in ("clipboard", "primary"):
                    p = subprocess.Popen(["xclip", "-display", ":99", "-selection", sel, "-i"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
                    p.stdin.write(data_bytes)
                    p.stdin.close()
                time.sleep(0.12)
                subprocess.run(["xdotool", "key", "--clearmodifiers", "ctrl+v"], env=env, check=True, timeout=10)
            return f"x11_type({txt[:40]!r})"
        elif atype == "key":
            keys = normalize_keys(act.get("keys") or act.get("key"))
            mapped = [XDO_KEY_MAP.get(k.lower(), k) for k in keys]
            combo = "+".join(mapped)
            subprocess.run(["xdotool", "key", "--clearmodifiers", combo], env=env, check=True, timeout=10)
            return f"x11_key({combo})"
        elif atype == "scroll":
            x, y = int(act.get("x", 640)), int(act.get("y", 400))
            dy = int(act.get("dy", -4))
            btn = "5" if dy < 0 else "4"
            clicks = max(1, min(abs(dy), 20))
            subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", "--repeat", str(clicks), "--delay", "30", btn], env=env, check=True, timeout=6)
            return f"x11_scroll(x={x}, y={y}, dy={dy})"
        elif atype == "wait":
            secs = max(0.1, min(float(act.get("seconds", 1.0)), 10.0))
            time.sleep(secs)
            return f"x11_wait({secs}s)"
        else:
            raise ValueError(f"Unsupported action type: {atype}")

try:
    if op == "screenshot":
        crop = req_data.get("crop_pixels")
        draw_grid = bool(req_data.get("draw_grid", True)) and not bool(crop)
        meta = render_screenshot(draw_grid=draw_grid, crop_pixels=crop)
        print(json.dumps({"ok": True, "shot": meta}))
    elif op == "action":
        actions = req_data.get("actions") or [req_data.get("single") or {}]
        before_hash = capture_raw_hash()
        logs = []
        for idx, act in enumerate(actions[:6]):
            logs.append(exec_one_action(act))
            if idx + 1 < len(actions[:6]):
                time.sleep(0.18)
        shot = None
        if req_data.get("capture_after", True):
            time.sleep(0.45)
            shot = render_screenshot(draw_grid=True, crop_pixels=None)
            after_hash = shot.get("raw_sha256")
        else:
            time.sleep(0.3)
            after_hash = capture_raw_hash()
        screen_changed = (before_hash != after_hash) if (before_hash and after_hash) else None
        print(json.dumps({
            "ok": True,
            "executed": logs,
            "shot": shot,
            "before_hash": before_hash,
            "after_hash": after_hash,
            "screen_changed": screen_changed,
        }))
    else:
        print(json.dumps({"ok": False, "error": f"Unknown op {op}"}))
except urllib.error.HTTPError as e:
    body = e.read().decode("utf-8", errors="replace")[:400]
    print(json.dumps({"ok": False, "error": f"HTTP {e.code}: {body}"}))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
"""


async def execute_gui_screenshot(
    environment: BaseEnvironment,
    *,
    mode: str,
    draw_grid: bool = True,
    crop_pixels: list[int] | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    payload = {
        "op": "screenshot",
        "mode": mode,
        "draw_grid": draw_grid,
        "crop_pixels": crop_pixels,
    }
    cmd = f"python3 -c {shlex.quote(_GUI_RUNNER_SCRIPT.strip())} {shlex.quote(json.dumps(payload))}"
    try:
        res = await environment.exec(command=cmd, cwd="/app", timeout_sec=35)
    except Exception as exc:
        return f"ERROR gui_screenshot exec failed: {type(exc).__name__}: {exc}", None, {}

    if res.return_code != 0 or not res.stdout:
        return f"ERROR gui_screenshot failed: {(res.stderr or res.stdout or '')[:500]}", None, {}

    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return f"ERROR parsing gui_screenshot output: {exc}", None, {}

    if not data.get("ok"):
        return f"ERROR gui_screenshot: {data.get('error')}", None, {}

    shot = data["shot"]
    data_url = f"data:image/png;base64,{shot['b64']}"
    meta = {"raw_sha256": shot.get("raw_sha256")}
    if shot.get("crop"):
        desc = (
            f"Captured GUI zoom crop {shot['crop']} from {shot['screen_w']}x{shot['screen_h']} screen "
            f"({shot['bytes'] // 1024} KB). Image attached in next user message."
        )
    else:
        grid_tag = "with 100px coordinate grid" if draw_grid else "without grid"
        desc = (
            f"Captured GUI screen {shot['screen_w']}x{shot['screen_h']} {grid_tag} "
            f"({shot['bytes'] // 1024} KB). Image attached in next user message."
        )
    return desc, data_url, meta


async def execute_gui_action(
    environment: BaseEnvironment,
    *,
    mode: str,
    args: dict[str, Any],
) -> tuple[str, str | None, dict[str, Any]]:
    actions = args.get("actions")
    single = None if actions else args
    capture_after = bool(args.get("capture_after", True))
    payload = {
        "op": "action",
        "mode": mode,
        "actions": actions,
        "single": single,
        "capture_after": capture_after,
    }
    cmd = f"python3 -c {shlex.quote(_GUI_RUNNER_SCRIPT.strip())} {shlex.quote(json.dumps(payload, ensure_ascii=False))}"
    try:
        res = await environment.exec(command=cmd, cwd="/app", timeout_sec=45)
    except Exception as exc:
        return f"ERROR gui_action exec failed: {type(exc).__name__}: {exc}", None, {}

    if res.return_code != 0 or not res.stdout:
        return f"ERROR gui_action failed: {(res.stderr or res.stdout or '')[:500]}", None, {}

    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return f"ERROR parsing gui_action output: {exc}", None, {}

    if not data.get("ok"):
        return f"ERROR gui_action: {data.get('error')}", None, {}

    executed_str = " -> ".join(data.get("executed", []))
    meta = {
        "before_hash": data.get("before_hash"),
        "after_hash": data.get("after_hash"),
        "screen_changed": data.get("screen_changed"),
    }
    shot = data.get("shot")
    if shot:
        data_url = f"data:image/png;base64,{shot['b64']}"
        desc = (
            f"Executed GUI actions: {executed_str}. "
            f"Updated {shot['screen_w']}x{shot['screen_h']} gridded screenshot ({shot['bytes'] // 1024} KB) attached."
        )
        return desc, data_url, meta
    return f"Executed GUI actions: {executed_str}.", None, meta
