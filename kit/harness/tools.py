"""Tool definitions, Vision image/PDF reader, integrity gate, and container helpers."""
from __future__ import annotations

import json
import shlex
from typing import Any

from harbor.environments.base import BaseEnvironment

MAX_OUTPUT_CHARS = 6_000


def truncate_text(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.65)
    tail = limit - head - 80
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n... [truncated {omitted} chars] ...\n\n{text[-tail:]}"


CORE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Execute a bash command inside the task container (cwd=/app). "
                "Preinstalled tools: python3, curl, pdftotext, pdftoppm, pdfinfo, convert, identify, libreoffice, jq. "
                "Do NOT dump large raw HTML pages to stdout; parse HTML/data cleanly with a Python script saved in /tmp/."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Bash command to execute via `bash -lc`.",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "Command timeout in seconds (default 60, max 180).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_image",
            "description": (
                "Inspect an image file (.png, .jpg, .jpeg, .webp, .bmp) OR render a page of a PDF file (.pdf) "
                "inside the container so you can visually read text, tables, invoices, stamps, and signatures. "
                "Supports optional `crop` [x1, y1, x2, y2] in normalized 0..1000 coordinates to zoom into dense areas."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Absolute path to an image or PDF file inside the container (e.g. /app/files/hoa_don/HD_01.png).",
                    },
                    "page": {
                        "type": "integer",
                        "description": "1-indexed page number if `path` is a PDF (default 1).",
                    },
                    "crop": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional [x1, y1, x2, y2] in 0..1000 normalized coordinates to zoom into a region.",
                    },
                    "max_dim": {
                        "type": "integer",
                        "description": "Max width/height in pixels after resizing (default 1400, max 2048).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consult_pro",
            "description": (
                "Consult the stronger reasoning model (V Pro) for complex policy interpretation, "
                "edge-case verification, scheduling/optimization logic, or debugging a tricky discrepancy."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Specific question or logic to analyze/verify.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Relevant policy excerpts, data samples, or code snippet (keep concise).",
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Call ONLY when all required outputs in /app/output/ and any required web/mail/GUI "
                "actions are completed and verified."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of outputs created, scripts used, and verification checks.",
                    }
                },
                "required": ["summary"],
            },
        },
    },
]


async def exec_shell(
    environment: BaseEnvironment,
    command: str,
    timeout_sec: int = 60,
) -> str:
    timeout = max(5, min(int(timeout_sec or 60), 180))
    wrapped = f"bash -lc {shlex.quote(command)}"
    try:
        res = await environment.exec(command=wrapped, cwd="/app", timeout_sec=timeout)
    except Exception as exc:
        return f"[exec error: {type(exc).__name__}: {exc}]"

    parts = [f"exit_code: {res.return_code}"]
    if res.stdout:
        parts.append(f"stdout:\n{res.stdout}")
    if res.stderr:
        parts.append(f"stderr:\n{res.stderr}")
    return truncate_text("\n".join(parts))


_IMAGE_PREP_SCRIPT = r"""
import base64, json, os, pathlib, subprocess, sys, tempfile

path = pathlib.Path(sys.argv[1])
page = int(sys.argv[2])
crop_raw = sys.argv[3]
max_dim = max(320, min(int(sys.argv[4]), 2048))

if not path.is_file():
    print(json.dumps({"error": f"File not found: {path}"}))
    sys.exit(0)

with tempfile.TemporaryDirectory(prefix="himg_") as td:
    src = path
    if path.suffix.lower() == ".pdf":
        prefix = os.path.join(td, "page")
        r = subprocess.run(
            ["pdftoppm", "-png", "-r", "180", "-f", str(page), "-l", str(page), str(path), prefix],
            capture_output=True, text=True, timeout=30
        )
        pngs = sorted(pathlib.Path(td).glob("page*.png"))
        if r.returncode != 0 or not pngs:
            print(json.dumps({"error": f"pdftoppm failed on page {page}: {r.stderr.strip()}"}))
            sys.exit(0)
        src = pngs[0]

    ident = subprocess.run(["identify", "-format", "%w %h", str(src)], capture_output=True, text=True, timeout=15)
    if ident.returncode != 0:
        print(json.dumps({"error": f"identify failed: {ident.stderr.strip()}"}))
        sys.exit(0)
    orig_w, orig_h = map(int, ident.stdout.strip().split()[:2])

    out_png = os.path.join(td, "out.png")
    cmd = ["convert", str(src)]
    if crop_raw and crop_raw != "null":
        x1, y1, x2, y2 = json.loads(crop_raw)
        x1 = max(0, min(1000, int(x1)))
        y1 = max(0, min(1000, int(y1)))
        x2 = max(x1 + 1, min(1000, int(x2)))
        y2 = max(y1 + 1, min(1000, int(y2)))
        px = int(orig_w * x1 / 1000)
        py = int(orig_h * y1 / 1000)
        pw = max(1, int(orig_w * (x2 - x1) / 1000))
        ph = max(1, int(orig_h * (y2 - y1) / 1000))
        cmd += ["-crop", f"{pw}x{ph}+{px}+{py}", "+repage"]

    cmd += ["-resize", f"{max_dim}x{max_dim}>", "-strip", out_png]
    conv = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if conv.returncode != 0:
        print(json.dumps({"error": f"convert failed: {conv.stderr.strip()}"}))
        sys.exit(0)

    ident2 = subprocess.run(["identify", "-format", "%w %h", out_png], capture_output=True, text=True, timeout=15)
    out_w, out_h = map(int, ident2.stdout.strip().split()[:2]) if ident2.returncode == 0 else (orig_w, orig_h)
    raw = pathlib.Path(out_png).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    print(json.dumps({
        "orig_w": orig_w,
        "orig_h": orig_h,
        "out_w": out_w,
        "out_h": out_h,
        "bytes": len(raw),
        "mime": "image/png",
        "b64": b64,
    }))
"""


async def read_container_image(
    environment: BaseEnvironment,
    path: str,
    *,
    page: int = 1,
    crop: list[int] | None = None,
    max_dim: int = 1400,
) -> tuple[str, str | None]:
    """Return (text_description, data_url_or_None)."""
    crop_arg = json.dumps(crop) if crop else "null"
    cmd = (
        f"python3 -c {shlex.quote(_IMAGE_PREP_SCRIPT.strip())} "
        f"{shlex.quote(path)} {int(page or 1)} {shlex.quote(crop_arg)} {int(max_dim or 1400)}"
    )
    try:
        res = await environment.exec(command=cmd, cwd="/app", timeout_sec=45)
    except Exception as exc:
        return f"ERROR running read_image: {type(exc).__name__}: {exc}", None

    if res.return_code != 0 or not res.stdout:
        return f"ERROR read_image failed: {(res.stderr or res.stdout or '')[:500]}", None

    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return f"ERROR parsing read_image output: {exc}", None

    if "error" in data:
        return f"ERROR: {data['error']}", None

    data_url = f"data:{data['mime']};base64,{data['b64']}"
    crop_note = f", crop={crop}" if crop else ""
    page_note = f" (page {page})" if path.lower().endswith(".pdf") else ""
    desc = (
        f"Loaded `{path}`{page_note}{crop_note}: original {data['orig_w']}x{data['orig_h']}, "
        f"rendered {data['out_w']}x{data['out_h']} ({data['bytes'] // 1024} KB). "
        "Image is attached in the next user message for visual inspection."
    )
    return desc, data_url


async def run_prefinish_check(
    environment: BaseEnvironment,
    baseline_hashes: dict[str, str] | None = None,
    instruction: str = "",
) -> tuple[bool, str]:
    """Deterministic gate before stopping:
    1) Verify every `/app/output/<filename>` explicitly mentioned in `instruction` exists
       (if `instruction` explicitly says no `/app/output/<filename>` is needed, allow empty `/app/output`).
    2) Every .json and .csv in /app/output parses cleanly.
    3) Every original input file in baseline_hashes is untouched (exact SHA-256).
    """
    import re

    expected_files = sorted(
        {
            m.rstrip(".")
            for m in re.findall(r"/app/output/([A-Za-z0-9_.-]+)", instruction or "")
            if m.rstrip(".")
        }
    )
    no_output_phrase = bool(
        re.search(r"không\s+cần\s+ghi[^\n]{0,60}/app/output", instruction or "", re.I)
    )
    require_any_output = bool(expected_files) or ("/app/output" in (instruction or "") and not no_output_phrase)

    spec_json = json.dumps(
        {
            "baseline": baseline_hashes or {},
            "expected_files": expected_files,
            "require_any_output": require_any_output,
        }
    )
    py_code = r"""
import csv, hashlib, json, pathlib, sys

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

spec = json.loads(sys.argv[1])
baseline = spec['baseline']
expected_files = spec['expected_files']
require_any_output = spec['require_any_output']

out = pathlib.Path('/app/output')
files = sorted(p for p in out.rglob('*') if p.is_file()) if out.is_dir() else []
rel_names = [str(p.relative_to(out)) for p in files]
errs = []
print('OUTPUT_FILES:', rel_names)

if expected_files:
    missing_exp = [fn for fn in expected_files if fn not in rel_names]
    if missing_exp:
        errs.append('Missing required output file(s) in /app/output: ' + ', '.join(missing_exp))
elif require_any_output and not files:
    errs.append('/app/output is empty')

for p in files:
    suf = p.suffix.lower()
    if suf == '.json':
        try:
            json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:
            errs.append(f'{p.name}: invalid JSON ({e})')
    elif suf == '.csv':
        try:
            with p.open('r', encoding='utf-8-sig', newline='') as f:
                rows = list(csv.reader(f))
            if not rows:
                errs.append(f'{p.name}: empty CSV')
        except Exception as e:
            errs.append(f'{p.name}: invalid CSV ({e})')

modified = []
for fpath, want_hash in baseline.items():
    p = pathlib.Path(fpath)
    if not p.is_file():
        modified.append(f'MISSING: {fpath}')
    elif sha256_file(p) != want_hash:
        modified.append(f'MODIFIED: {fpath}')
if modified:
    errs.append('Original input files altered: ' + ', '.join(modified[:5]))

print('ERRORS:', json.dumps(errs, ensure_ascii=False))
sys.exit(1 if errs else 0)
""".strip()
    cmd = f"python3 -c {shlex.quote(py_code)} {shlex.quote(spec_json)}"
    res = await environment.exec(command=cmd, cwd="/app", timeout_sec=20)
    output = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
    return res.return_code == 0, truncate_text(output.strip(), 2500)


async def collect_audit_snapshot(environment: BaseEnvironment) -> str:
    """Gather current /app/output contents + recent /tmp/**/*.py scripts for V Pro audit."""
    py_code = r"""
import pathlib

sections = []
out = pathlib.Path('/app/output')
if out.is_dir():
    for p in sorted(out.rglob('*')):
        if not p.is_file():
            continue
        rel = str(p)
        if p.suffix.lower() in ('.json', '.csv', '.txt', '.md', '.yaml', '.yml', '.xml', '.html'):
            txt = p.read_text(encoding='utf-8', errors='replace')
            if len(txt) > 3500:
                txt = txt[:3500] + f"\n...[truncated {len(txt)-3500} chars]..."
            sections.append(f"=== OUTPUT {rel} ===\n{txt}")
        else:
            sections.append(f"=== OUTPUT {rel} (binary, {p.stat().st_size} bytes) ===")

tmp = pathlib.Path('/tmp')
candidates = []
if tmp.is_dir():
    for p in tmp.rglob('*.py'):
        try:
            rel_parts = p.relative_to(tmp).parts
            if len(rel_parts) <= 3 and not any(part.startswith('.') for part in rel_parts) and p.is_file():
                candidates.append(p)
        except Exception:
            pass

py_files = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)[:4]
for p in py_files:
    txt = p.read_text(encoding='utf-8', errors='replace')
    if len(txt) > 5500:
        txt = txt[:5500] + f"\n...[truncated {len(txt)-5500} chars]..."
    sections.append(f"=== SCRIPT {p} ===\n{txt}")

print("\n\n".join(sections))
""".strip()
    cmd = f"python3 -c {shlex.quote(py_code)}"
    res = await environment.exec(command=cmd, cwd="/app", timeout_sec=15)
    return truncate_text((res.stdout or "").strip(), 14_000)


def parse_tool_args(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(raw) if raw else {}
        if not isinstance(data, dict):
            return None, "Tool arguments must be a JSON object."
        return data, None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON in tool arguments: {exc}"
