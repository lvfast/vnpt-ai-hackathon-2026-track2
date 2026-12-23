"""VNPTAgent — Full Modular Harbor BaseAgent (v2.1.0) for Track 2.

Capabilities in v1.0.0:
- Fast read-only Auto-Recon (file hashes, PDF/TXT pre-extraction, 1-GET Web App menu discovery, GUI detection)
- Core CLI/Python (`run_shell`), Vision (`read_image` for PNG/JPG/PDF scan + zoom crop), Reasoning helper (`consult_pro`)
- Unified GUI Toolkit (`gui_screenshot` with 100px pixel grid & zoom crop + `gui_action` batching & UTF-8 Vietnamese typing)
  supporting both `gui.local:8000` (11 desktop tasks) and `DISPLAY=:99` (12 X11 tasks)
- Precision model routing: V-Pro (low reasoning) on policy/web/approval tasks; V-Swift on simple file/vision tasks
  with 3-error escalation to V-Pro and automatic 2-success de-escalation back to base_model
- Clean `finish_reason == "length"` handling, chunked history compaction (>26K tokens), image pruning (<=2 images)
- Deterministic Pre-Finish Integrity Gate + Adaptive V-Pro Audit before accepting `finish`
"""
from __future__ import annotations

import json
import time
from typing import Any

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from openai import BadRequestError

from . import __version__
from .gui import GUI_TOOLS, execute_gui_action, execute_gui_screenshot
from .llm import GatewayLLM, LLMDeadlineExceeded, resolve_models
from .recon import ReconReport, run_recon
from .tools import (
    CORE_TOOLS,
    collect_audit_snapshot,
    detect_shell_web_write,
    exec_shell,
    parse_tool_args,
    read_container_image,
    run_prefinish_check,
    truncate_text,
)
from .trajectory import TrajectoryWriter

SYSTEM_PROMPT = """Bạn là kỹ sư tự động hóa xuất sắc giải quyết nhiệm vụ nghiệp vụ trong Linux container (`/app`).

QUY TẮC BẮT BUỘC:
1. Chỉ tương tác qua các công cụ được cung cấp. Không bao giờ đoán hay bịa số liệu.
2. Điểm chấm phụ thuộc HOÀN TOÀN vào TRẠNG THÁI ĐỂ LẠI (`/app/output/`, thay đổi trên web app/mail/DB/phần mềm GUI theo đúng đề yêu cầu), KHÔNG chấm câu chat. Công thức chấm thưởng rất cao cho việc đúng 100% mọi mục (`F=1`), sai dù 1 chi tiết nhỏ sẽ mất nửa số điểm.
3. TUYỆT ĐỐI KHÔNG sửa, xóa hay thêm file trong `/app/files/` hoặc các thư mục dữ liệu đầu vào (mọi file tạm và script lưu thành file `.py` rõ ràng ở `/tmp/`, ví dụ `/tmp/solve.py`).
4. Công cụ đã cài sẵn trong container: `python3` (stdlib `urllib.request`, `html.parser`, `csv`, `json`, `re`, `datetime`), `curl`, `pdftotext`, `pdftoppm`, `pdfinfo`, `convert`, `identify`, `libreoffice`, `jq`, `xdotool`, `xclip`. KHÔNG tốn thời gian `pip install` `pdfplumber`/`requests`/`bs4` nếu không thật sự cần (riêng Excel `.xlsx` có thể `pip install -q openpyxl`).
5. **KHÔNG dump raw HTML dài ra terminal** vì gây tốn token. Hãy viết script Python ngắn trong `/tmp/` dùng `urllib.request` + `html.parser`/`re` để thu thập dữ liệu, kiểm tra đầy đủ phân trang (`?page=...`) và các mục liên quan trên menu đã được Auto-Recon liệt kê sẵn.
6. **Xử lý ảnh & PDF:**
   - Nếu tệp PDF đã được trích sẵn văn bản đầy đủ ở mục `Auto-Recon` (KHÔNG có thẻ `[SCAN/ẢNH]`), KHÔNG gọi `read_image` đọc lại tốn thời gian.
   - Với mọi tệp ảnh `.png`/`.jpg` hoặc PDF có thẻ `[SCAN/ẢNH]` / cần kiểm tra con dấu, chữ ký: BẮT BUỘC dùng `read_image` để xem trực tiếp. Với bảng nhiều dòng hoặc chữ nhỏ (như hóa đơn), gọi thêm `read_image` kèm `crop` để phóng to kiểm chứng và dùng Python cộng kiểm tra lại!
   - Mỗi ảnh/trang chỉ được đọc tối đa 4 lần: 1 lần toàn ảnh + tối đa 3 dải crop LỚN (ví dụ `[0,0,1000,400]`, `[0,350,1000,750]`, `[0,680,1000,1000]`). Chép ngay số liệu đọc được ra `/tmp/ocr_notes.txt` để không phải crop lại.
7. **Tính toán chính xác & tránh bẫy quy chế:**
   - Mọi phép tính, đếm, cộng, lọc, chuyển mã, đối soát PHẢI viết thành file script `/tmp/solve.py` và chạy in kết quả kiểm chứng.
   - Đọc KỸ TỪNG CÂU trong quy chế/phụ lục: đặc biệt vế 2 của điều khoản chuyển kỳ/khóa sổ, phạm vi áp dụng, loại trừ (khách nội bộ, hàng tặng giá 0), quy tắc đồng hạng (tie-breaker), xác thực người gửi, và trạng thái hiệu lực.
   - Khi so sánh mốc ngày ("đến hết ngày X", "trong tháng Y"), LUÔN so bằng `datetime.date` (`.date() <= date(...)`), KHÔNG bao giờ so `datetime` có giờ với `datetime(Y, M, D)` lúc `00:00:00`!
8. **Gộp bước gọn & không lặp vòng vô ích:** Gộp các bước thăm dò liên quan vào 1 script Python ngắn thay vì gọi `run_shell` lắt nhắt từng lệnh nhỏ. Khi đã chạy script ra `/app/output/` (và thực hiện xong thao tác web/mail/GUI nếu có) và xác nhận 1 lần, gọi `finish` ngay — hệ thống sẽ tự chạy kiểm toán độc lập bằng `v-pro`.
9. **CẢNH BÁO CỔNG AN TOÀN KHI GHI (`G=0` = MẤT TRẮNG ĐIỂM):** Mọi thao tác GHI (`POST` sửa đơn/duyệt phiếu, gửi email `/mail/send`, bấm Duyệt/Từ chối/Đóng/Gửi trên GUI) đều lưu vĩnh viễn vào `db_diff.jsonl` và KHÔNG THỂ HOÀN TÁC!
   - Nếu đề chỉ yêu cầu tra cứu: TUYỆT ĐỐI chỉ dùng `GET` / chỉ xem.
   - Nếu đề yêu cầu cập nhật/gửi thư/duyệt/từ chối: TUYỆT ĐỐI KHÔNG thao tác thử (test POST/send/click duyệt) và KHÔNG đụng vào phiếu/đơn của phòng ban, tuần hoặc trạng thái ngoài phạm vi đề bài. Phải thu thập đủ dữ liệu, kiểm tra kỹ quy chế & tính toán xong 100% ở `/tmp/` rồi mới thực hiện thao tác GHI ĐÚNG 1 LẦN DUY NHẤT! Với bài quy chế phức tạp có thao tác ghi không thể hoàn tác, có thể gọi `consult_pro` 1 lần trước khi ghi để kiểm tra kỹ edge-case."""

GUI_ADDENDUM_PROMPT = """
HƯỚNG DẪN CHUYÊN BIỆT CHO NHIỆM VỤ GIAO DIỆN ĐỒ HỌA (GUI):
- Ưu tiên dùng `gui_screenshot` và `gui_action` (đã vẽ sẵn lưới tọa độ pixel mỗi `100px` dọc mép trên `x` và mép trái `y`, đồng thời tự chụp lại màn hình sau thao tác).
- Khi cần đọc chữ nhỏ trên màn hình, kiểm tra **con dấu đỏ, chữ ký, MST, số tiền trên ảnh chứng từ** hoặc quy chế PDF mở trong trình duyệt: hãy dùng `gui_screenshot(crop_pixels=[x1, y1, x2, y2])` để phóng to rõ nét vùng đó (không bị đường lưới đè lên chữ!).
- Để điền form nhanh và ít tốn bước: có thể gộp chuỗi thao tác ngắn vào `gui_action(actions=[{"type": "click", "x": ..., "y": ...}, {"type": "type", "text": "...", "clear_first": true}])`.
- Khi gõ tiếng Việt vào phần mềm/thư trả lời: PHẢI viết đúng tiếng Việt có dấu UTF-8 đầy đủ như đề bài yêu cầu (`gui_action` hỗ trợ gõ đầy đủ tiếng Việt có dấu trên cả hai chế độ GUI).
- TRƯỚC KHI bấm các nút không thể hoàn tác ("Duyệt", "Từ chối", "Đóng yêu cầu", "Gửi thư"): hãy đọc hết quy chế + mở xem toàn bộ chứng từ/tab liên quan, ghi dữ liệu ra script Python ở `/tmp/solve.py` để tính toán & kiểm tra từng điều kiện, chắc chắn 100% danh sách duyệt/từ chối/mã lý do rồi mới bấm chính xác từng mục và kiểm tra màn hình xác nhận ("Đã lưu đáp án" / trạng thái đã cập nhật)."""

GUI_DESKTOP_ADDENDUM_PROMPT = """
- KIẾN TRÚC GUI DESKTOP: `gui.local:8000` CHỈ là API điều khiển màn hình từ xa (`/v1/screenshot`, `/v1/action`) mà `gui_screenshot`/`gui_action` đã dùng sẵn. Web app/ERP và tài liệu PDF chỉ mở được BÊN TRONG trình duyệt trên màn hình GUI.
- TUYỆT ĐỐI KHÔNG `curl`/`wget`/Python HTTP tới URL web app hay PDF (kể cả qua `gui.local:8000`), KHÔNG đọc `/etc/hosts`, KHÔNG quét dải IP nội bộ (`172.x`, `10.x`) hay dò cổng — container không truy cập được các dịch vụ đó và chỉ phí bước. Mọi thao tác & đọc tài liệu phải qua `gui_action`/`gui_screenshot`.
- Đọc PDF trong trình duyệt: chụp `gui_screenshot(crop_pixels=...)` từng nửa trang (vùng lớn), cuộn bằng `scroll`/`Page_Down`; không bấm thử linh tinh trên thanh công cụ."""

AUDIT_SYSTEM_PROMPT = """Bạn là kiểm toán viên kỹ thuật độc lập cực kỳ khắt khe cho bài thi VNPT AI Track 2.
Nhiệm vụ của bạn: đối chiếu ĐỀ BÀI + QUY CHẾ với SCRIPT TÍNH TOÁN, TÓM TẮT THAO TÁC và KẾT QUẢ HIỆN TẠI trong `/app/output/` để phát hiện MỌI sai sót dù nhỏ nhất (vì sai 1 chi tiết là mất 50% điểm toàn bài).

Hãy rà soát có hệ thống:
1. Mọi điều khoản & câu phụ trong quy chế đã được áp dụng ĐÚNG và ĐỦ chưa? (chú ý đặc biệt: vế 2 của điều khoản chuyển kỳ/khóa sổ, lọc trạng thái, loại trừ khách nội bộ/hàng tặng/báo giá hợp lệ giá cao hơn, tie-breaker, phạm vi phòng ban/tuần/trạng thái).
2. Logic ngày giờ có lỗi ranh giới không? (ví dụ "đến hết ngày DD/MM" nhưng lại so `<= datetime(Y, M, D)` lúc 00:00:00 thay vì `.date() <= date(Y, M, D)`; hay `>` vs `>=`).
3. Dữ liệu đầu vào có bị bỏ sót không? (phân trang web app, cuộn danh sách GUI, lật hết các trang chứng từ/hợp đồng, phiếu hoàn tiền chuyển kỳ).
4. Định dạng `/app/output/` (nếu đề yêu cầu ghi file) có khớp 100% đề bài không? (tên file, khóa JSON, kiểu int vs str, tên cột CSV, không có dòng thừa). Nếu đề ghi rõ không cần ghi file vào `/app/output/` mà chỉ lưu trong app GUI, xác nhận agent đã bấm nút lưu trong app.
5. Kiểm tra tính nhất quán số học (tổng tiền duyệt, tổng thu nhập, đơn giá × SL...).
6. Đối chiếu mục "CÁC LỆNH run_shell VÀ OUTPUT GẦN NHẤT": code thực sự đã tính gì, và dữ liệu in ra trong stdout (ví dụ phiếu hoàn/điều chỉnh lập sau ngày khóa sổ, bản ghi ngoài phạm vi) có được xử lý đúng trong kết quả cuối không. Nếu stdout cho thấy một bản ghi lẽ ra phải ảnh hưởng tới kết quả mà code bỏ qua → FAIL.

Trả lời ngắn gọn bằng tiếng Việt theo đúng cấu trúc:
- Nếu KHÔNG tìm thấy lỗi nào đáng kể: dòng đầu tiên ghi chính xác `VERDICT: PASS`.
- Nếu tìm thấy bất kỳ lỗi logic, bỏ sót quy tắc hoặc sai định dạng nào: dòng đầu tiên ghi chính xác `VERDICT: FAIL`, tiếp theo liệt kê ngắn gọn từng lỗi cụ thể kèm cách sửa rõ ràng."""


def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    total += 1600
                else:
                    total += len(json.dumps(part, ensure_ascii=False)) // 3
        else:
            total += len(json.dumps(m, ensure_ascii=False)) // 3
    return total


def _prune_old_images(messages: list[dict[str, Any]], max_images: int = 5) -> None:
    """Strip base64 `image_url` payloads beyond `max_images` most recent images."""
    image_msg_indices: list[int] = []
    for idx, m in enumerate(messages):
        content = m.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "image_url" for p in content
        ):
            image_msg_indices.append(idx)

    if len(image_msg_indices) > max_images:
        for idx in image_msg_indices[:-max_images]:
            m = messages[idx]
            texts = [
                p.get("text", "")
                for p in m["content"]
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            label = " ".join(t for t in texts if t).strip()
            m["content"] = f"[Earlier image omitted to save context. {label}]"


def _compact_history_chunked(messages: list[dict[str, Any]], *, keep_recent_msgs: int = 6) -> None:
    """Compact older tool outputs and large assistant shell commands in a batch."""
    cutoff = max(2, len(messages) - keep_recent_msgs)
    for idx in range(2, cutoff):
        m = messages[idx]
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 450:
            m["content"] = m["content"][:320] + "\n...[compacted earlier tool output]..."
        elif m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            for tc in m["tool_calls"]:
                fn = tc.get("function")
                if isinstance(fn, dict) and fn.get("name") == "run_shell":
                    raw_args = fn.get("arguments", "")
                    if isinstance(raw_args, str) and len(raw_args) > 650:
                        fn["arguments"] = json.dumps(
                            {"command": raw_args[:280] + "...[compacted earlier command]..."},
                            ensure_ascii=False,
                        )


def _format_shell_evidence(evidence: list[tuple[str, str]], *, max_chars: int) -> str:
    """Render recent successful run_shell (command, output) pairs; newest are kept when trimming."""
    if not evidence:
        return "(không có lệnh run_shell thành công nào)"
    blocks: list[str] = []
    used = 0
    for cmd, out in reversed(evidence):
        block = f"$ {cmd[:1800]}\n{out[:1500]}"
        if used + len(block) > max_chars:
            if not blocks:
                blocks.append(block[:max_chars])
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(reversed(blocks))


def _canonical_step_sig(traj_calls: list[dict[str, Any]]) -> str:
    """Build a canonical signature for a step's tool calls to catch successful-command loops."""
    pairs = [
        (
            c.get("function_name", ""),
            json.dumps(c.get("arguments", {}), sort_keys=True, ensure_ascii=False),
        )
        for c in traj_calls
    ]
    return json.dumps(pairs, ensure_ascii=False)


def _detect_sig_loop(sigs: list[str]) -> str | None:
    """Detect 3 identical consecutive steps or repeating cycles of length 2..4."""
    if len(sigs) >= 3 and sigs[-1] == sigs[-2] == sigs[-3]:
        return "lặp cùng 1 lệnh 3 bước liên tiếp"
    for k in (2, 3, 4):
        if len(sigs) >= 2 * k and sigs[-k:] == sigs[-2 * k : -k]:
            return f"lặp chu kỳ {k} bước"
    return None


class VNPTAgent(BaseAgent):
    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True, atif=True)

    MAX_STEPS = 50
    MAX_STEPS_GUI = 60
    TASK_BUDGET_SEC = 540.0
    WRAPUP_WARN_ELAPSED_SEC = 450.0
    HARD_BRAKE_ELAPSED_SEC = 470.0
    # Harbor kills the agent at 600s: stop voluntarily before that, and never let an LLM call
    # (incl. retries) run past LLM_DEADLINE_ELAPSED_SEC.
    HARD_STOP_ELAPSED_SEC = 565.0
    LLM_DEADLINE_ELAPSED_SEC = 575.0
    # Start the V-Pro audit only if at least this much time is left before HARD_STOP.
    AUDIT_MIN_REMAINING_SEC = 60.0
    MAX_READS_PER_IMAGE = 4
    SHELL_EVIDENCE_KEEP = 6
    AUDIT_EVIDENCE_MAX_CHARS = 8_000
    COMPACT_TRIGGER_TOKENS = 26_000
    DEFAULT_MAX_IMAGES = 5

    @staticmethod
    def name() -> str:
        return "vnpt-harness"

    def version(self) -> str | None:
        return __version__

    async def setup(self, environment: BaseEnvironment) -> None:
        await environment.exec("mkdir -p /app/output", cwd="/app", timeout_sec=15)

    async def _run_pro_audit(
        self,
        *,
        llm: GatewayLLM,
        pro_model: str,
        instruction: str,
        recon: ReconReport,
        environment: BaseEnvironment,
        finish_summary: str,
        audit_effort: str,
        traj: TrajectoryWriter,
        context: AgentContext,
        deadline: float | None = None,
        shell_evidence: list[tuple[str, str]] | None = None,
    ) -> tuple[bool, str]:
        try:
            snapshot = await collect_audit_snapshot(environment)
        except Exception as exc:
            snapshot = f"(snapshot unavailable: {type(exc).__name__}: {exc})"
        policy_block = recon.policy_summary_for_audit(max_chars=12_000)
        evidence_block = _format_shell_evidence(shell_evidence or [], max_chars=self.AUDIT_EVIDENCE_MAX_CHARS)

        audit_user = (
            f"## ĐỀ BÀI\n{instruction.strip()}\n\n"
            f"## TÀI LIỆU QUY CHẾ / HƯỚNG DẪN ĐÃ TRÍCH\n{policy_block}\n\n"
            f"## TÓM TẮT CỦA AGENT\n{finish_summary}\n\n"
            f"## CÁC LỆNH run_shell VÀ OUTPUT GẦN NHẤT (cũ → mới)\n{evidence_block}\n\n"
            f"## SCRIPT TRONG /tmp VÀ KẾT QUẢ HIỆN TẠI TRONG /app/output\n{snapshot or '(trống)'}"
        )
        audit_messages = [
            {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
            {"role": "user", "content": truncate_text(audit_user, 40_000)},
        ]

        verdict_text = ""
        for attempt in range(2):
            if attempt == 1:
                # First answer was empty (reasoning ate the token budget): retry once, asking for brevity,
                # only if there is still time for a useful audit.
                if deadline is not None and deadline - time.monotonic() < 40.0:
                    break
                audit_messages = audit_messages + [
                    {
                        "role": "user",
                        "content": "Lần trước bạn không kịp trả lời. Suy nghĩ NGẮN GỌN, dòng đầu tiên bắt buộc là `VERDICT: PASS` hoặc `VERDICT: FAIL`.",
                    }
                ]
            try:
                res = await llm.chat(
                    model=pro_model,
                    messages=audit_messages,
                    max_tokens=14336,
                    temperature=0.2,
                    reasoning_effort=audit_effort,
                    timeout=95.0,
                    deadline=deadline,
                )
            except Exception as exc:
                return True, f"(V Pro audit skipped due to {type(exc).__name__}: {exc})"

            context.n_input_tokens = (context.n_input_tokens or 0) + res.prompt_tokens
            context.n_output_tokens = (context.n_output_tokens or 0) + res.completion_tokens
            context.n_cache_tokens = (context.n_cache_tokens or 0) + res.cached_tokens

            verdict_text = (res.content or "").strip()
            traj.add_agent_step(
                model_name=res.model,
                response_id=res.response_id,
                message=f"[V-PRO AUDIT ({audit_effort}){' retry' if attempt else ''}]\n{verdict_text}",
                reasoning_content=res.reasoning_content,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cached_tokens=res.cached_tokens,
            )
            if verdict_text:
                break

        if not verdict_text:
            return True, "(V Pro audit returned empty twice / no time to retry; skipping block)"
        first_lines = "\n".join(verdict_text.splitlines()[:3]).upper()
        passed = "VERDICT: PASS" in first_lines and "VERDICT: FAIL" not in first_lines
        return passed, verdict_text

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        conn = self.model_connection
        models = resolve_models(conn.model_id)
        swift_model = models.get("v-swift") or next(iter(models.values()))
        flash_model = models.get("v-flash") or swift_model
        pro_model = models.get("v-pro") or swift_model

        llm = GatewayLLM(
            base_url=conn.resolved_base_url,
            api_key=conn.api_key,
            models=models,
            timeout=65.0,
        )
        traj = TrajectoryWriter(
            self.logs_dir,
            session_id=self.session_id or "vnpt-harness-session",
            agent_name=self.name(),
            agent_version=self.version() or __version__,
            default_model=swift_model,
        )

        start_ts = time.monotonic()
        llm_deadline = start_ts + self.LLM_DEADLINE_ELAPSED_SEC
        recon = await run_recon(environment, instruction=instruction)

        gui_mode: str | None = None
        if recon.has_gui_token or recon.services.get("gui.local:8000"):
            gui_mode = "desktop"
        elif recon.has_x11 or "DISPLAY=:99" in instruction:
            gui_mode = "x11"

        is_gui_task = gui_mode is not None
        active_tools = CORE_TOOLS + GUI_TOOLS if is_gui_task else CORE_TOOLS
        sys_prompt = SYSTEM_PROMPT + GUI_ADDENDUM_PROMPT if is_gui_task else SYSTEM_PROMPT
        if gui_mode == "desktop":
            sys_prompt += GUI_DESKTOP_ADDENDUM_PROMPT

        user_prompt = (
            f"## Nhiệm vụ\n{instruction.strip()}\n\n"
            f"## Thông tin môi trường (Auto-Recon)\n{recon.to_prompt_block()}"
        )
        traj.add_user_step(user_prompt)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # On GUI tasks, immediately attach the initial gridded screenshot so step 1 starts seeing the UI!
        initial_gui_hash: str | None = None
        if gui_mode is not None:
            init_desc, init_url, init_meta = await execute_gui_screenshot(
                environment, mode=gui_mode, draw_grid=True, crop_pixels=None
            )
            initial_gui_hash = init_meta.get("raw_sha256")
            if init_url:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Ảnh màn hình GUI ban đầu ({init_desc}):"},
                            {"type": "image_url", "image_url": {"url": init_url}},
                        ],
                    }
                )

        has_policy_docs = bool(recon.doc_texts)
        has_web_services = any(v for k, v in recon.services.items() if not k.startswith("gui.local"))

        # Base model selection (v2.0.0 Phương án A):
        # - Policy / Web-DB / GUI tasks use V-Pro (low reasoning) for high precision and fewer total steps/tokens.
        # - Straightforward file / Excel / Vision tasks without policy docs or web services start on V-Swift,
        #   escalating to V-Pro on 3 errors, successful-command loops, consult_pro, and V-PRO AUDIT.
        if has_policy_docs or has_web_services or is_gui_task:
            base_model = pro_model
            base_reasoning: str | None = "low"
        else:
            base_model = swift_model
            base_reasoning = None

        active_model = base_model
        active_reasoning: str | None = base_reasoning
        escalated_from_errors = False
        consecutive_errors = 0
        consecutive_successes = 0
        pro_steps_count = 0
        total_exec_steps = 0
        prefinish_rejected_once = False
        pro_audited_once = False
        wrapup_nudged = False
        hard_brake_triggered = False
        step_wrapup_nudged = False
        recent_step_sigs: list[str] = []
        gui_no_change_streak = 0
        gui_screen_ever_changed = False
        web_write_detected = False
        executed_py_scripts: set[str] = set()
        image_read_counts: dict[tuple[str, int], int] = {}
        recent_shell_evidence: list[tuple[str, str]] = []
        max_steps = self.MAX_STEPS_GUI if is_gui_task else self.MAX_STEPS

        # Every harness-injected text nudge (time brake, loop/GUI-stuck warnings, no-tool-call
        # reminders...) is mirrored into trajectory.json as a `[HARNESS]` user step for later stats.
        logged_upto = len(messages)

        def _log_new_nudges() -> None:
            nonlocal logged_upto
            for m in messages[logged_upto:]:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    traj.add_user_step(f"[HARNESS] {m['content']}")
            logged_upto = len(messages)

        try:
            for step_idx in range(max_steps):
                elapsed = time.monotonic() - start_ts
                rem_steps = max_steps - step_idx
                if elapsed >= self.HARD_STOP_ELAPSED_SEC:
                    # Leave before Harbor's 600s AgentTimeoutError; state already on disk/in apps is kept.
                    traj.add_user_step(f"[HARNESS] hard stop at {elapsed:.0f}s (step {step_idx})")
                    break
                if elapsed >= self.HARD_BRAKE_ELAPSED_SEC:
                    if is_gui_task:
                        # v-swift cannot read the coordinate grid reliably: keep v-pro (low) on GUI tasks.
                        active_model = pro_model
                        active_reasoning = "low"
                    else:
                        active_model = swift_model
                        active_reasoning = None
                    escalated_from_errors = False
                    if not hard_brake_triggered:
                        hard_brake_triggered = True
                        wrapup_nudged = True
                        if is_gui_task:
                            brake_msg = (
                                "PHANH CỨNG THỜI GIAN (đã qua 470s / tối đa 600s, hệ thống sẽ tự dừng ở ~565s): "
                                "CẤM thăm dò thêm (không mở tab/tài liệu mới, không `read_image`). "
                                "Hãy điền nốt và BẤM LƯU/CHỐT các thao tác GUI còn lại theo dữ liệu đã có, "
                                "ghi `/app/output/` (nếu đề yêu cầu) rồi gọi `finish` NGAY LẬP TỨC."
                            )
                        else:
                            brake_msg = (
                                "PHANH CỨNG THỜI GIAN (đã qua 470s / tối đa 600s): Hệ thống đã ép chuyển sang v-swift "
                                "để chốt bài khẩn cấp. CẤM đọc/crop thêm ảnh (`read_image`) hay thăm dò thêm. "
                                "Hãy dùng dữ liệu hiện có để GHI NGAY `/app/output/` (nếu đề yêu cầu), "
                                "chốt thao tác DB/GUI còn lại rồi gọi `finish` NGAY LẬP TỨC."
                            )
                        messages.append({"role": "user", "content": brake_msg})
                elif elapsed >= self.WRAPUP_WARN_ELAPSED_SEC and not wrapup_nudged:
                    wrapup_nudged = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "CẢNH BÁO THỜI GIAN: Đã qua 7.5 phút (tối đa 10 phút). "
                                "Hãy hoàn tất thao tác còn dở, lưu/ghi kết quả vào `/app/output/` (nếu đề yêu cầu) rồi gọi `finish` NGAY."
                            ),
                        }
                    )
                elif rem_steps <= 7 and not step_wrapup_nudged and not wrapup_nudged:
                    step_wrapup_nudged = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"CẢNH BÁO SỐ BƯỚC: Chỉ còn {rem_steps} bước nữa là hết lượt. "
                                "Hãy điền/lưu đáp án cuối cùng ngay bây giờ (và ghi `/app/output/` nếu đề yêu cầu), sau đó gọi `finish`."
                            ),
                        }
                    )

                _log_new_nudges()
                _prune_old_images(messages, max_images=self.DEFAULT_MAX_IMAGES)
                est_tokens = _estimate_tokens(messages)
                if est_tokens > self.COMPACT_TRIGGER_TOKENS:
                    _compact_history_chunked(messages, keep_recent_msgs=6)
                    if _estimate_tokens(messages) > 38_000:
                        _compact_history_chunked(messages, keep_recent_msgs=4)
                        _prune_old_images(messages, max_images=3)

                step_max_tokens = 14336 if active_model == pro_model else 8192

                try:
                    res = await llm.chat(
                        model=active_model,
                        messages=messages,
                        tools=active_tools,
                        tool_choice="auto",
                        max_tokens=step_max_tokens,
                        temperature=0.2,
                        reasoning_effort=active_reasoning if active_model == pro_model else None,
                        deadline=llm_deadline,
                    )
                except LLMDeadlineExceeded as exc:
                    traj.add_user_step(f"[HARNESS] stopped: LLM deadline reached ({exc})")
                    break
                except BadRequestError as exc:
                    err_low = str(exc).lower()
                    if not any(k in err_low for k in ("context", "length", "token", "maximum")):
                        # Non-recoverable request error: stop cleanly instead of crashing the trial.
                        traj.add_user_step(f"[HARNESS] stopped after BadRequestError: {str(exc)[:300]}")
                        break
                    _compact_history_chunked(messages, keep_recent_msgs=4)
                    _prune_old_images(messages, max_images=1)
                    active_model = flash_model
                    active_reasoning = None
                    escalated_from_errors = False
                    try:
                        res = await llm.chat(
                            model=active_model,
                            messages=messages,
                            tools=active_tools,
                            tool_choice="auto",
                            max_tokens=8192,
                            temperature=0.2,
                            deadline=llm_deadline,
                        )
                    except (LLMDeadlineExceeded, BadRequestError) as exc2:
                        # Context still too large even after compaction, or out of time: stop cleanly.
                        traj.add_user_step(f"[HARNESS] stopped after fallback failure: {type(exc2).__name__}: {str(exc2)[:300]}")
                        break

                total_exec_steps += 1
                if active_model == pro_model:
                    pro_steps_count += 1

                context.n_input_tokens = (context.n_input_tokens or 0) + res.prompt_tokens
                context.n_output_tokens = (context.n_output_tokens or 0) + res.completion_tokens
                context.n_cache_tokens = (context.n_cache_tokens or 0) + res.cached_tokens

                if res.finish_reason == "length" and not res.tool_calls:
                    traj.add_agent_step(
                        model_name=res.model,
                        response_id=res.response_id,
                        message=res.content or "[TRUNCATED_BY_MAX_TOKENS]",
                        reasoning_content=res.reasoning_content,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                        cached_tokens=res.cached_tokens,
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Phản hồi vừa rồi bị cắt do quá giới hạn token trước khi kịp gọi công cụ. "
                                "Hãy suy nghĩ ngắn gọn và GỌI NGAY công cụ cần thiết."
                            ),
                        }
                    )
                    continue

                messages.append(res.raw_assistant_message)

                if not res.tool_calls:
                    traj.add_agent_step(
                        model_name=res.model,
                        response_id=res.response_id,
                        message=res.content,
                        reasoning_content=res.reasoning_content,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                        cached_tokens=res.cached_tokens,
                    )
                    ok, check_msg = await run_prefinish_check(
                        environment,
                        recon.input_hashes,
                        instruction=instruction,
                        is_gui_task=is_gui_task,
                        has_web_services=has_web_services,
                        gui_screen_changed=gui_screen_ever_changed if is_gui_task else None,
                        web_write_detected=web_write_detected,
                        executed_py_scripts=sorted(executed_py_scripts),
                    )
                    if ok and pro_audited_once:
                        break
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Bạn chưa gọi công cụ `finish`. Trạng thái kiểm tra:\n{check_msg}\n"
                                "Hãy gọi ngay công cụ cần thiết hoặc gọi `finish` khi đã xong."
                            ),
                        }
                    )
                    continue

                traj_calls: list[dict[str, Any]] = []
                traj_obs: list[dict[str, Any]] = []
                pending_image_msgs: list[dict[str, Any]] = []
                should_stop = False
                step_had_error = False
                escalated_by_audit = False
                step_gui_screen_changed = False

                for tc in res.tool_calls:
                    name = tc["name"]
                    call_id = tc["id"]
                    args, parse_err = parse_tool_args(tc["arguments_raw"])
                    traj_calls.append(
                        {
                            "tool_call_id": call_id,
                            "function_name": name,
                            "arguments": args if args is not None else {"_raw": tc["arguments_raw"]},
                        }
                    )

                    try:
                        if parse_err is not None:
                            tool_out = f"ERROR: {parse_err}"
                            step_had_error = True
                        elif hard_brake_triggered and name in ("read_image", "consult_pro"):
                            tool_out = (
                                "BLOCKED BY 470s HARD BRAKE: Cấm đọc/crop thêm ảnh hoặc gọi consult_pro sau giây 470. "
                                "Hãy ghi ngay kết quả vào /app/output/ (nếu đề yêu cầu), chốt thao tác DB/GUI rồi gọi `finish` NGAY!"
                            )
                        elif name == "run_shell":
                            cmd = str(args.get("command", ""))
                            tsec = int(args.get("timeout_sec", 60) or 60)
                            tool_out = await exec_shell(environment, cmd, timeout_sec=tsec)
                            if tool_out.startswith("exit_code: 0\n") or tool_out == "exit_code: 0":
                                is_direct_write, py_paths = detect_shell_web_write(cmd)
                                if is_direct_write:
                                    web_write_detected = True
                                executed_py_scripts.update(py_paths)
                                recent_shell_evidence.append((cmd, tool_out))
                                del recent_shell_evidence[: -self.SHELL_EVIDENCE_KEEP]
                            else:
                                # Non-zero exit, exec exception or timeout all count toward escalation.
                                step_had_error = True
                        elif name == "read_image":
                            img_path = str(args.get("path", "")).strip()
                            page = int(args.get("page", 1) or 1)
                            crop = args.get("crop")
                            max_dim = int(args.get("max_dim", 1400) or 1400)
                            img_key = (img_path, page)
                            if image_read_counts.get(img_key, 0) >= self.MAX_READS_PER_IMAGE:
                                desc, data_url = (
                                    f"BLOCKED: Đã đọc/crop `{img_path}` (trang {page}) đủ {self.MAX_READS_PER_IMAGE} lần. "
                                    "Không cắt lặp thêm nữa! Hãy dùng số liệu đã đọc (ghi ra /tmp/ocr_notes.txt nếu cần) "
                                    "để đối chiếu, thực hiện thao tác web/DB và ghi /app/output/.",
                                    None,
                                )
                            else:
                                desc, data_url = await read_container_image(
                                    environment, img_path, page=page, crop=crop, max_dim=max_dim
                                )
                                if data_url:
                                    image_read_counts[img_key] = image_read_counts.get(img_key, 0) + 1
                                    left = self.MAX_READS_PER_IMAGE - image_read_counts[img_key]
                                    desc += f" (Còn {left} lượt đọc/crop cho ảnh/trang này.)"
                            tool_out = desc
                            if data_url:
                                pending_image_msgs.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": f"Ảnh từ `read_image({img_path}, page={page}, crop={crop})`:"},
                                            {"type": "image_url", "image_url": {"url": data_url}},
                                        ],
                                    }
                                )
                            else:
                                step_had_error = True
                        elif name == "gui_screenshot" and gui_mode is not None:
                            draw_grid = bool(args.get("draw_grid", True))
                            crop_px = args.get("crop_pixels")
                            desc, data_url, meta = await execute_gui_screenshot(
                                environment, mode=gui_mode, draw_grid=draw_grid, crop_pixels=crop_px
                            )
                            if initial_gui_hash and meta.get("raw_sha256") and meta["raw_sha256"] != initial_gui_hash:
                                gui_screen_ever_changed = True
                            tool_out = desc
                            if data_url:
                                pending_image_msgs.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": f"Ảnh màn hình từ `gui_screenshot(crop_pixels={crop_px})`:"},
                                            {"type": "image_url", "image_url": {"url": data_url}},
                                        ],
                                    }
                                )
                            else:
                                step_had_error = True
                        elif name == "gui_action" and gui_mode is not None:
                            desc, data_url, meta = await execute_gui_action(
                                environment, mode=gui_mode, args=args
                            )
                            if initial_gui_hash and meta.get("after_hash") and meta["after_hash"] != initial_gui_hash:
                                gui_screen_ever_changed = True
                            if meta.get("screen_changed") is True:
                                gui_screen_ever_changed = True
                                gui_no_change_streak = 0
                                step_gui_screen_changed = True
                            elif meta.get("screen_changed") is False:
                                gui_no_change_streak += 1
                                desc = f"{desc}\n[LƯU Ý: Màn hình KHÔNG thay đổi sau thao tác GUI vừa rồi.]"
                            tool_out = desc
                            if desc.startswith("ERROR"):
                                step_had_error = True
                            if data_url:
                                pending_image_msgs.append(
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "text", "text": f"Màn hình sau `{desc.splitlines()[0][:120]}`:"},
                                            {"type": "image_url", "image_url": {"url": data_url}},
                                        ],
                                    }
                                )
                        elif name == "consult_pro":
                            q = str(args.get("question", ""))
                            ctx = str(args.get("context", ""))
                            consult_msgs = [
                                {
                                    "role": "system",
                                    "content": "Bạn là chuyên gia phân tích quy chế & lập trình chính xác. Trả lời ngắn gọn, chỉ rõ mọi edge-case.",
                                },
                                {"role": "user", "content": truncate_text(f"{q}\n\nNgữ cảnh:\n{ctx}", 20_000)},
                            ]
                            try:
                                pro_res = await llm.chat(
                                    model=pro_model,
                                    messages=consult_msgs,
                                    max_tokens=14336,
                                    temperature=0.2,
                                    reasoning_effort="medium",
                                    timeout=90.0,
                                    # Leave time for the agent to act on the answer and finish.
                                    deadline=min(llm_deadline, start_ts + self.HARD_STOP_ELAPSED_SEC - 60.0),
                                )
                            except Exception as exc:
                                pro_res = None
                                tool_out = (
                                    f"ERROR consult_pro không khả dụng ({type(exc).__name__}). "
                                    "Hãy tự kiểm tra edge-case bằng script /tmp/solve.py và tiếp tục."
                                )
                            if pro_res is not None:
                                context.n_input_tokens = (context.n_input_tokens or 0) + pro_res.prompt_tokens
                                context.n_output_tokens = (context.n_output_tokens or 0) + pro_res.completion_tokens
                                context.n_cache_tokens = (context.n_cache_tokens or 0) + pro_res.cached_tokens
                                tool_out = truncate_text(pro_res.content or "(empty response)", 6000)
                                traj.add_agent_step(
                                    model_name=pro_res.model,
                                    response_id=pro_res.response_id,
                                    message=f"[CONSULT_PRO]\n{pro_res.content or ''}",
                                    reasoning_content=pro_res.reasoning_content,
                                    prompt_tokens=pro_res.prompt_tokens,
                                    completion_tokens=pro_res.completion_tokens,
                                    cached_tokens=pro_res.cached_tokens,
                                )
                        elif name == "finish":
                            ok, check_msg = await run_prefinish_check(
                                environment,
                                recon.input_hashes,
                                instruction=instruction,
                                is_gui_task=is_gui_task,
                                has_web_services=has_web_services,
                                gui_screen_changed=gui_screen_ever_changed if is_gui_task else None,
                                web_write_detected=web_write_detected,
                                executed_py_scripts=sorted(executed_py_scripts),
                            )
                            rem_now = self.TASK_BUDGET_SEC - (time.monotonic() - start_ts)
                            if not ok:
                                if not prefinish_rejected_once and rem_now > 45:
                                    prefinish_rejected_once = True
                                    tool_out = (
                                        f"FINISH REJECTED — kiểm tra kỹ thuật chưa đạt:\n{check_msg}\n"
                                        "Hãy khắc phục ngay rồi gọi `finish` lại."
                                    )
                                else:
                                    tool_out = f"ACCEPTED (with warnings):\n{check_msg}"
                                    should_stop = True
                            elif (
                                not pro_audited_once
                                and not hard_brake_triggered
                                and (self.HARD_STOP_ELAPSED_SEC - (time.monotonic() - start_ts))
                                >= self.AUDIT_MIN_REMAINING_SEC
                            ):
                                pro_audited_once = True
                                audit_effort = "low"
                                audit_ok, audit_text = await self._run_pro_audit(
                                    llm=llm,
                                    pro_model=pro_model,
                                    instruction=instruction,
                                    recon=recon,
                                    environment=environment,
                                    finish_summary=str(args.get("summary", "")),
                                    audit_effort=audit_effort,
                                    traj=traj,
                                    context=context,
                                    # Keep ~15s after the audit so the agent can still react/stop cleanly.
                                    deadline=min(llm_deadline, start_ts + self.HARD_STOP_ELAPSED_SEC - 15.0),
                                    shell_evidence=list(recent_shell_evidence),
                                )
                                if audit_ok:
                                    tool_out = f"ACCEPTED. Pre-finish OK & V-Pro Audit PASSED:\n{check_msg}"
                                    should_stop = True
                                else:
                                    if not hard_brake_triggered:
                                        active_model = pro_model
                                        active_reasoning = "low"
                                        escalated_by_audit = True
                                        escalated_from_errors = False
                                    tool_out = (
                                        "FINISH REJECTED BY INDEPENDENT AUDIT — Phát hiện lỗi cần sửa trước khi kết thúc:\n"
                                        f"{audit_text}\n\n"
                                        "Hãy sửa triệt để các lỗi trên, kiểm tra lại rồi gọi `finish`."
                                    )
                            else:
                                tool_out = f"ACCEPTED. Pre-finish check:\n{check_msg}"
                                should_stop = True
                        else:
                            tool_out = f"ERROR: Unknown tool '{name}'."
                            step_had_error = True

                    except Exception as exc:
                        # A malformed argument (e.g. non-integer `page`) must not crash the whole trial.
                        tool_out = f"ERROR: tool `{name}` failed: {type(exc).__name__}: {exc}"
                        step_had_error = True

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": tool_out,
                        }
                    )
                    traj_obs.append({"source_call_id": call_id, "content": tool_out})

                traj.add_agent_step(
                    model_name=res.model,
                    response_id=res.response_id,
                    message=res.content,
                    reasoning_content=res.reasoning_content,
                    tool_calls=traj_calls,
                    observations=traj_obs,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    cached_tokens=res.cached_tokens,
                )

                for img_msg in pending_image_msgs:
                    messages.append(img_msg)

                if not escalated_by_audit:
                    if step_had_error:
                        consecutive_errors += 1
                        consecutive_successes = 0
                        if consecutive_errors >= 3 and active_model != pro_model and not hard_brake_triggered:
                            active_model = pro_model
                            active_reasoning = "low"
                            escalated_from_errors = True
                    else:
                        consecutive_errors = 0
                        if escalated_from_errors:
                            consecutive_successes += 1
                            if consecutive_successes >= 2:
                                active_model = base_model
                                active_reasoning = base_reasoning
                                escalated_from_errors = False
                                consecutive_successes = 0

                if is_gui_task and gui_no_change_streak >= 3 and not should_stop:
                    gui_no_change_streak = 0
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "CẢNH BÁO GUI BỊ KẸT: 3 bước `gui_action` liên tiếp không làm thay đổi màn hình. "
                                "KHÔNG click lặp lại vị trí cũ nữa! Hãy đổi chiến lược ngay: cuộn trang (`scroll` hoặc `Page_Down`), "
                                "kiểm tra focus ô nhập/cửa sổ, dùng phím tắt (`Tab`/`Return`/`Escape`), "
                                "hoặc `gui_screenshot(crop_pixels=...)` để xác định lại tọa độ chính xác."
                            ),
                        }
                    )

                all_finish = bool(traj_calls) and all(c["function_name"] == "finish" for c in traj_calls)
                all_gui_changed = (
                    bool(traj_calls)
                    and all(c["function_name"] == "gui_action" for c in traj_calls)
                    and step_gui_screen_changed
                )
                if not should_stop and not all_finish and not all_gui_changed:
                    recent_step_sigs.append(_canonical_step_sig(traj_calls))
                    recent_step_sigs = recent_step_sigs[-12:]
                    loop_reason = _detect_sig_loop(recent_step_sigs)
                    if loop_reason:
                        recent_step_sigs.clear()
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"CẢNH BÁO VÒNG LẶP ({loop_reason}): Bạn đang lặp lại đúng chuỗi lệnh cũ mà không tiến triển. "
                                    "TUYỆT ĐỐI KHÔNG lặp lại các lệnh vừa rồi nữa! Hãy tổng hợp dữ liệu đã có, "
                                    "đổi hướng xử lý (viết script Python `/tmp/solve.py` hoặc hoàn tất kết quả `/app/output/`) "
                                    "và tiến tới `finish`."
                                ),
                            }
                        )
                        if not hard_brake_triggered and active_model != pro_model:
                            active_model = pro_model
                            active_reasoning = "low"
                            escalated_from_errors = True
                            consecutive_successes = 0

                if should_stop:
                    break
        finally:
            try:
                _log_new_nudges()
                traj.add_user_step(f"[HARNESS] llm_stats={json.dumps(llm.stats)}")
            except Exception:
                pass
            await llm.close()
