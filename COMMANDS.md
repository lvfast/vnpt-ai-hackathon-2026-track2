# Sổ tay lệnh thường dùng — VNPT AI Hackathon 2026 (Track 2)

> **Lưu ý an toàn:** Không đưa `api-keys.json` hay `kit/.env.team` vào Git. Không chỉnh sửa thư mục `kit/tasks/` hoặc thư mục `kit/jobs/<batch_id>/` của batch chính thức.

---

## 1. Quản lý GCP VM (`vnpt-track2-runner`) — chạy trên PowerShell Windows

- **Project:** `vnpt-track2-2026-lvfast`
- **Zone:** `asia-southeast1-b` (Singapore)
- **Cấu hình:** `e2-standard-4` (4 vCPU, 16 GB RAM, 100 GB SSD)

### SSH vào VM
```powershell
gcloud compute ssh vnpt-track2-runner --project=vnpt-track2-2026-lvfast --zone=asia-southeast1-b
```

### Tắt / Bật / Kiểm tra trạng thái VM *(nhớ tắt khi không chạy để tiết kiệm credit \$300)*
```powershell
# Tắt VM
gcloud compute instances stop vnpt-track2-runner --project=vnpt-track2-2026-lvfast --zone=asia-southeast1-b

# Bật lại VM
gcloud compute instances start vnpt-track2-runner --project=vnpt-track2-2026-lvfast --zone=asia-southeast1-b

# Xem trạng thái & IP hiện tại
gcloud compute instances list --project=vnpt-track2-2026-lvfast
```

### Đẩy code Harness từ máy bạn lên VM
```powershell
# Ví dụ thư mục code harness nằm tại c:\Users\Admin\Desktop\vnpt-ai\kit\harness
gcloud compute scp --recurse c:\Users\Admin\Desktop\vnpt-ai\kit\harness vnpt-track2-runner:kit/ --project=vnpt-track2-2026-lvfast --zone=asia-southeast1-b
```

### Tải file nộp `batch_<id>.zip` từ VM về máy Windows
```powershell
gcloud compute scp vnpt-track2-runner:kit/batch_b0001.zip c:\Users\Admin\Desktop\vnpt-ai\ --project=vnpt-track2-2026-lvfast --zone=asia-southeast1-b
```

---

## 2. Chạy `track2` trên GCP VM (trong phiên SSH)

```bash
cd ~/kit
source .venv/bin/activate

# Kiểm tra môi trường, Docker, image, gateway & 3 model
track2 doctor
```

### Chạy thử trên `tasks/examples/` (có điểm ngay `0.0`–`1.0`)
```bash
# Chạy 1 bài bằng lời giải mẫu (oracle)
track2 run -p tasks/examples/d1.tra-cuu-doanh-so.s0001 -a oracle

# Chạy 1 bài bằng terminus-2 (baseline)
track2 run -p tasks/examples/d2.tra-nhieu-ma.s0004 -a terminus-2 --job-name test-terminus-d2

# Chạy cả 6 bài examples bằng Harness của đội
track2 run -p tasks/examples --agent-import-path harness.agent:MyAgent -n 3 --job-name eval-examples-v1
```

### Chạy batch chính thức 100 bài `public` trong `tmux` (không bị ngắt khi tắt máy)
```bash
# Tạo phiên tmux mới cho batch (ví dụ b0002)
tmux new -s b0002

# Bên trong tmux (nên dùng -n 3 hoặc -n 4 để tránh dính HTTP 429 Rate Limit của gateway):
cd ~/kit && source .venv/bin/activate
track2 batch run --batch-id b0002 --agent-import-path harness.agent:MyAgent -n 3 2>&1 | tee b0002.log
```

### Các phím / lệnh `tmux` hay dùng
- **Thoát ra để chạy nền (detach):** bấm `Ctrl+B`, thả ra rồi bấm `D`.
- **Xem danh sách phiên đang chạy:** `tmux ls`
- **Quay lại xem màn hình chạy:** `tmux attach -t b0001`
- **Xem tiến độ nhanh từ ngoài tmux (không cần attach):**
  ```bash
  # Đếm số task đã có result.json / 100
  find ~/kit/jobs/b0001 -maxdepth 2 -name result.json | wc -l

  # Xem 30 dòng log cuối
  tail -n 30 ~/kit/b0001.log
  ```

### Chạy tiếp batch bị đứt & Đóng gói nộp bài
```bash
cd ~/kit && source .venv/bin/activate

# Nếu batch bị đứt giữa chừng (giữ nguyên các lượt đã xong)
track2 batch resume b0001

# Đóng gói thành ~/kit/batch_b0001.zip (kiểm tra dung lượng <= 200 MB và 0 rò rỉ key)
track2 submit pack b0001
```

### Dọn Docker rác khi đĩa dần đầy *(chỉ chạy khi không có batch nào đang chạy)*
```bash
docker system prune -f
df -h /
```

---

## 3. Chạy `track2` trên máy Local (WSL `Ubuntu-24.04`)

```bash
source ~/.venvs/track2/bin/activate
cd /mnt/c/Users/Admin/Desktop/vnpt-ai/kit

track2 doctor
track2 run -p tasks/examples/d2.tra-nhieu-ma.s0004 -a terminus-2 --job-name test-d2
```

---

## 4. Git (chạy trên PowerShell tại `c:\Users\Admin\Desktop\vnpt-ai`)

```powershell
git status
git add .
git commit -m "feat: mô tả ngắn thay đổi"
git push
```
