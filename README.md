# AI Bench Mac

Benchmark GPU chạy AI trên **máy Mac chip Apple** (M1 trở lên, đã tính tới M6), qua **Ollama** hoặc **LM Studio**.
Đây là bản riêng cho macOS, chỉ gồm phần Benchmark của AI Bench. Các bài đo giống hệt bản Windows nên so được kết quả.

| Dự án | Máy | Tính năng |
|---|---|---|
| [AI Bench](https://github.com/vietlanvietlan2000-crypto/AI-benchmark) | Windows x64, card NVIDIA | đầy đủ |
| [AI Bench Spark](https://github.com/vietlanvietlan2000-crypto/AI-benchmark-ARM) | Windows on ARM (RTX Spark) | đầy đủ |
| **AI Bench Mac** | macOS 14 trở lên, chip Apple | Benchmark |

## Cài đặt

Mở **Terminal** (Cmd + Space, gõ `Terminal`), dán lệnh sau rồi nhấn Enter:

```bash
curl -fsSL https://raw.githubusercontent.com/vietlanvietlan2000-crypto/AI-benchmark-Mac/main/install.sh | bash
```

Không cần mật khẩu quản trị, không cần Xcode hay Homebrew. Trình cài đặt sẽ:

1. Kiểm tra chip và phiên bản macOS, tải app vào `~/AI Bench Mac`.
2. Tải **macmon** (công cụ đo GPU mã nguồn mở, có đối chiếu mã SHA-256), Python và thư viện.
3. Hỏi dùng Ollama hay LM Studio. Máy có sẵn bên nào thì gợi ý dùng bên đó; chưa có Ollama thì tải bản chính thức,
   kiểm tra chữ ký số rồi mới cài.
4. Gợi ý model vừa với bộ nhớ của máy và tải về.
5. Tạo lối tắt **AI Bench Mac** ngoài Desktop.

Chạy lại đúng lệnh trên để cập nhật. Kết quả đã đo và cài đặt được giữ nguyên.

**Mở app:** bấm đúp lối tắt ngoài Desktop (hoặc `run.command`). Trình duyệt tự mở http://127.0.0.1:8775.
Giữ cửa sổ Terminal mở trong khi dùng; đóng cửa sổ để tắt app.

## Các bài đo

- **Benchmark GPU (LLM):** tốc độ sinh token, độ trễ token đầu, tốc độ đọc prompt, chạy song song, điểm tổng.
- **Benchmark phân tích hình ảnh:** tốc độ và độ chính xác khi model đọc ảnh ở nhiều độ phân giải.
- **Phân tích hóa đơn bán lẻ:** đọc hóa đơn (ảnh hoặc PDF) trong `Invoice_Ana/Raw_invoice`, xuất Excel.

Mỗi lần chạy lưu vào `results/`. Trong app xem lại được lịch sử, lọc, so sánh tối đa 5 lần chạy, và đẩy / lấy kết quả qua Google Drive.

## Để số đo chính xác

- **Cắm sạc** và tắt **Chế độ nguồn điện thấp**. App ghi cảnh báo nếu quên.
- Đóng bớt ứng dụng, nhất là trình duyệt nhiều tab. Máy Mac dùng chung bộ nhớ cho CPU và GPU.
- Kết quả có dòng **"Bộ nhớ tràn ra ổ cứng (swap)"** nghĩa là máy thiếu bộ nhớ, số đo thấp hơn khả năng thật: chọn model nhỏ hơn.
- App tự giữ máy không ngủ trong lúc đo.

**Bộ nhớ cho model.** Mặc định macOS chỉ cho GPU dùng khoảng 2/3 RAM (máy tới 36 GB) hoặc 3/4 RAM (máy lớn hơn). Đây là con số ước lượng:

| RAM | GPU dùng được | Model đề xuất (Ollama) |
|---|---|---|
| 16 GB | khoảng 10,7 GB | `gemma4:e4b` |
| 24 GB | khoảng 16 GB | `gemma4:12b` |
| 48 GB | khoảng 36 GB | `gemma3:27b` |

## So với máy NVIDIA

- **Token/giây, độ trễ, độ chính xác:** so được khi dùng cùng model, cùng mức nén (vd. Q4_K_M) và cùng runtime.
- **Công suất:** "Công suất TB" là riêng phần GPU trong chip. "Công suất cả chip" gồm cả CPU và bộ nhớ, gần với cách card NVIDIA
  báo (cả card, gồm VRAM) hơn, nhưng vẫn chỉ nên xem là tham khảo.
- **LM Studio:** model định dạng **MLX** thường nhanh hơn trên Mac. Muốn so với Windows thì dùng **GGUF**.

## Khi gặp lỗi

```bash
cd ~/"AI Bench Mac" && ~/.local/bin/uv run --no-sync python -m aibench sensors
```

Lệnh này in tên chip, bộ nhớ và số đo GPU trong 5 giây. Nếu không thấy `temp` / `power`, chạy lại lệnh cài đặt để tải macmon.

| Lệnh (chạy trong thư mục app, sau `uv run --no-sync python -m aibench`) | Việc |
|---|---|
| `setup` | chạy lại trình cài đặt: đổi runtime, tải thêm model |
| `models` | liệt kê model đang có |
| `run gpu_benchmark -p model=gemma4:e4b` | đo bằng dòng lệnh |

Gỡ cài đặt: xóa thư mục `~/AI Bench Mac` và lối tắt ngoài Desktop. Ollama / LM Studio và model là phần riêng, gỡ riêng nếu muốn.

## Mã nguồn

```
install.sh, run.command   bộ cài và file mở app
aibench/mac.py            hỏi macOS: chip, bộ nhớ, nguồn điện
aibench/gpu.py            đo GPU: macmon, không có thì dùng ioreg
aibench/engine.py         model chạy bằng GPU hay CPU
aibench/ollama.py, lmstudio.py, runtime.py   kết nối runtime
aibench/modules/          các bài đo (mỗi file 1 bài)
aibench/setup.py          trình cài đặt, catalog.json là danh sách model gợi ý
aibench/server.py, web/   giao diện web
```

[macmon](https://github.com/vladkens/macmon) của vladkens, giấy phép MIT, được tải riêng khi cài.
