"""Fast read-only environment reconnaissance and baseline file-integrity snapshots."""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any

from harbor.environments.base import BaseEnvironment

RECON_SCRIPT = r"""
import hashlib, html.parser, json, os, pathlib, re, socket, subprocess, sys, urllib.parse, urllib.request

hint_urls = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

app = pathlib.Path("/app")
top_entries = sorted(p.name for p in app.iterdir()) if app.is_dir() else []

# Snapshot all input files (excluding /app/output and dotfiles like .session)
input_hashes = {}
input_files = []
skip_dirs = {"output"}
if app.is_dir():
    for entry in sorted(app.iterdir()):
        if entry.name.startswith(".") or entry.name in skip_dirs:
            continue
        if entry.is_dir():
            for f in sorted(entry.rglob("*")):
                if f.is_file():
                    rel = str(f)
                    sz = f.stat().st_size
                    input_hashes[rel] = sha256_file(f)
                    input_files.append({"path": rel, "size": sz, "ext": f.suffix.lower()})
        elif entry.is_file():
            rel = str(entry)
            sz = entry.stat().st_size
            input_hashes[rel] = sha256_file(entry)
            input_files.append({"path": rel, "size": sz, "ext": entry.suffix.lower()})

# Auto-extract text from .txt and .pdf files in /app/files (read-only, capped)
doc_texts = {}
pdf_meta = {}
total_doc_chars = 0
MAX_TOTAL_DOC_CHARS = 16000
MAX_PER_DOC_CHARS = 8500

for item in input_files:
    p = pathlib.Path(item["path"])
    ext = item["ext"]
    if ext == ".txt" and item["size"] <= 200_000 and total_doc_chars < MAX_TOTAL_DOC_CHARS:
        try:
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if len(txt) > MAX_PER_DOC_CHARS:
                txt = txt[:MAX_PER_DOC_CHARS] + "\n...[truncated]..."
            doc_texts[item["path"]] = txt
            total_doc_chars += len(txt)
        except Exception:
            pass
    elif ext == ".pdf":
        pages = None
        try:
            info = subprocess.run(["pdfinfo", str(p)], capture_output=True, text=True, timeout=10)
            for line in info.stdout.splitlines():
                if line.startswith("Pages:"):
                    pages = int(line.split(":", 1)[1].strip())
        except Exception:
            pass
        extracted = ""
        try:
            res = subprocess.run(["pdftotext", "-layout", str(p), "-"], capture_output=True, text=True, timeout=15)
            extracted = res.stdout.strip()
        except Exception:
            pass
        is_scanned = len(extracted) < 80
        pdf_meta[item["path"]] = {"pages": pages, "text_chars": len(extracted), "likely_scanned": is_scanned}
        if extracted and total_doc_chars < MAX_TOTAL_DOC_CHARS:
            snippet = extracted[:MAX_PER_DOC_CHARS]
            if len(extracted) > MAX_PER_DOC_CHARS:
                snippet += f"\n...[truncated, total {len(extracted)} chars; read full via pdftotext]..."
            doc_texts[item["path"]] = snippet
            total_doc_chars += len(snippet)

# Probe local services & GUI indicators
services = {}
for host, port in [("shop.local", 8080), ("mail.local", 8080), ("erp.local", 8080), ("gui.local", 8000)]:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            services[f"{host}:{port}"] = True
    except OSError:
        services[f"{host}:{port}"] = False

has_session = (app / ".session").is_file()
has_gui_token = (app / ".gui_token").is_file()
has_x11 = pathlib.Path("/tmp/.X11-unix/X99").exists()

# Read-only 1-request homepage GET for active web apps (never follows state-changing links)
UNSAFE_PATH_RE = re.compile(
    r"(logout|signout|delete|remove|destroy|reset|drop|cancel|huy|xoa|approve|duyet|reject|tu-choi|close|dong|send)",
    re.I,
)

class _NavParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_title = False
        self.title_parts = []
        self.current_href = None
        self.current_text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        ad = dict(attrs)
        if tag == "title":
            self.in_title = True
        elif tag == "a" and ad.get("href"):
            self.current_href = ad["href"].strip()
            self.current_text = []

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        elif tag == "a" and self.current_href is not None:
            txt = " ".join("".join(self.current_text).split())
            self.links.append((self.current_href, txt[:60]))
            self.current_href = None
            self.current_text = []

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if self.current_href is not None:
            self.current_text.append(data)

class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if UNSAFE_PATH_RE.search(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)

web_menus = {}
cookie = (app / ".session").read_text(encoding="utf-8", errors="replace").strip() if has_session else ""
opener = urllib.request.build_opener(_SafeRedirectHandler)

for host_port, alive in services.items():
    if not alive or host_port.startswith("gui.local"):
        continue
    host = host_port.split(":")[0]
    # Pick homepage URL hinted in instruction for this host (if safe), else root "/"
    target_url = f"http://{host_port}/"
    for u in hint_urls:
        if host in u and not UNSAFE_PATH_RE.search(u):
            target_url = u
            break
    try:
        headers = {"Cookie": cookie} if cookie else {}
        req = urllib.request.Request(target_url, headers=headers, method="GET")
        with opener.open(req, timeout=4) as resp:
            body = resp.read(200_000).decode("utf-8", errors="replace")
            final_url = resp.geturl()
        parser = _NavParser()
        parser.feed(body)
        title = " ".join("".join(parser.title_parts).split())[:120]
        seen = set()
        menu = []
        for href, label in parser.links:
            if href.startswith("#") or href.lower().startswith("javascript:"):
                continue
            if UNSAFE_PATH_RE.search(href):
                continue
            key = (href, label)
            if key in seen:
                continue
            seen.add(key)
            menu.append({"href": href, "text": label})
            if len(menu) >= 30:
                break
        web_menus[host_port] = {"url": final_url, "title": title, "links": menu}
    except Exception as exc:
        web_menus[host_port] = {"url": target_url, "error": str(exc)[:120]}

print(json.dumps({
    "top_entries": top_entries,
    "input_files": input_files,
    "input_hashes": input_hashes,
    "doc_texts": doc_texts,
    "pdf_meta": pdf_meta,
    "services": services,
    "has_session": has_session,
    "has_gui_token": has_gui_token,
    "has_x11": has_x11,
    "web_menus": web_menus,
}, ensure_ascii=False))
"""


@dataclass
class ReconReport:
    top_entries: list[str] = field(default_factory=list)
    input_files: list[dict[str, Any]] = field(default_factory=list)
    input_hashes: dict[str, str] = field(default_factory=dict)
    doc_texts: dict[str, str] = field(default_factory=dict)
    pdf_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    services: dict[str, bool] = field(default_factory=dict)
    has_session: bool = False
    has_gui_token: bool = False
    has_x11: bool = False
    web_menus: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_error: str | None = None

    def to_prompt_block(self) -> str:
        lines: list[str] = []
        if self.raw_error:
            lines.append(f"[Recon fallback note: {self.raw_error}]")
            return "\n".join(lines)

        active_services = [k for k, v in self.services.items() if v]
        lines.append(f"- Thư mục `/app`: {', '.join(self.top_entries)}")
        if active_services:
            lines.append(f"- Dịch vụ nội bộ đang chạy: {', '.join(active_services)}")
        flags = []
        if self.has_session:
            flags.append(
                "`/app/.session` (cookie phiên dạng chuỗi header thô `session=...` — dùng "
                "`curl -H \"Cookie: $(cat /app/.session)\"` hoặc header `Cookie` trong Python; "
                "**KHÔNG** dùng `curl -b /app/.session` vì file không phải cookie-jar)"
            )
        if self.has_gui_token:
            flags.append("`/app/.gui_token` (GUI HTTP API `gui.local:8000`)")
        if self.has_x11:
            flags.append("`DISPLAY=:99` (X11 GUI)")
        if flags:
            lines.append(f"- Phiên/GUI phát hiện: {', '.join(flags)}")

        if self.web_menus:
            lines.append("- Menu/Liên kết trang chủ Web App (1 GET read-only, tối đa 30 link):")
            for host_port, info in self.web_menus.items():
                if "error" in info:
                    lines.append(f"  - `{host_port}` ({info.get('url')}): lỗi thăm dò `{info['error']}`")
                else:
                    lines.append(f"  - `{info.get('url')}` — tiêu đề: **{info.get('title', '')}**")
                    link_strs = [
                        f"`{lk['href']}` ({lk['text']})" if lk["text"] else f"`{lk['href']}`"
                        for lk in info.get("links", [])
                    ]
                    if link_strs:
                        lines.append("    Links: " + ", ".join(link_strs))

        if self.input_files:
            lines.append("- Tệp đầu vào (KHÔNG được sửa/xóa):")
            for item in self.input_files[:40]:
                extra = ""
                pm = self.pdf_meta.get(item["path"])
                if pm:
                    scan_tag = " [SCAN/ẢNH - hãy dùng read_image]" if pm["likely_scanned"] else ""
                    extra = f" ({pm['pages']} trang, {pm['text_chars']} ký tự{scan_tag})"
                elif item["ext"] in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    extra = " [ẢNH - dùng read_image để xem]"
                lines.append(f"  - `{item['path']}` ({item['size']} B){extra}")
            if len(self.input_files) > 40:
                lines.append(f"  - ... và {len(self.input_files) - 40} tệp khác")

        if self.doc_texts:
            lines.append("\n### Nội dung trích sẵn từ tài liệu quy chế/hướng dẫn (.pdf/.txt)")
            for path, txt in self.doc_texts.items():
                lines.append(f"#### `{path}`\n```text\n{txt}\n```")

        return "\n".join(lines)

    def policy_summary_for_audit(self, max_chars: int = 12_000) -> str:
        if not self.doc_texts:
            return "(Không có file .txt/.pdf văn bản nào trong /app/files)"
        chunks = []
        used = 0
        for path, txt in self.doc_texts.items():
            block = f"=== {path} ===\n{txt}\n"
            if used + len(block) > max_chars:
                block = block[: max(0, max_chars - used)] + "\n...[truncated]..."
                chunks.append(block)
                break
            chunks.append(block)
            used += len(block)
        return "\n".join(chunks)


_URL_RE = re.compile(r"https?://(?:shop|mail|erp)\.local:\d+(?:/[^\s)\"'`<>.,;]*)?")


async def run_recon(environment: BaseEnvironment, instruction: str = "") -> ReconReport:
    hint_urls = _URL_RE.findall(instruction or "")
    cmd = f"python3 -c {shlex.quote(RECON_SCRIPT.strip())} {shlex.quote(json.dumps(hint_urls))}"
    try:
        res = await environment.exec(command=cmd, cwd="/app", timeout_sec=30)
    except Exception as exc:
        return ReconReport(raw_error=f"{type(exc).__name__}: {exc}")

    if res.return_code != 0 or not res.stdout:
        return ReconReport(raw_error=(res.stderr or res.stdout or f"exit {res.return_code}")[:500])

    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return ReconReport(raw_error=f"JSON parse failed: {exc}")

    return ReconReport(
        top_entries=data.get("top_entries", []),
        input_files=data.get("input_files", []),
        input_hashes=data.get("input_hashes", {}),
        doc_texts=data.get("doc_texts", {}),
        pdf_meta=data.get("pdf_meta", {}),
        services=data.get("services", {}),
        has_session=bool(data.get("has_session")),
        has_gui_token=bool(data.get("has_gui_token")),
        has_x11=bool(data.get("has_x11")),
        web_menus=data.get("web_menus", {}),
    )
