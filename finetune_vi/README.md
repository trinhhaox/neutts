# Fine-tune & Chạy NeuTTS Tiếng Việt (Bản Tối Ưu Hóa)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/trinhhaox/neutts/blob/main/finetune_vi/colab_train_vi.ipynb)

> **Không có GPU ở nhà?** Bấm nút **Open In Colab** ở trên để chạy trọn gói fine-tune LoRA + xuất GGUF hoàn toàn miễn phí trên **Google Colab T4 16GB** (`finetune_vi/colab_train_vi.ipynb`).

Bộ pipeline hoàn chỉnh tích hợp vào `neutts`, kết hợp các ưu điểm từ:
- **`neuphonic/neutts-air`** (Qwen2.5-0.5B + NeuCodec, Apache 2.0)
- **`dinhthuan/neutts-air-vi`** (Checkpoint tiếng Việt pre-trained trên 2.6M+ mẫu, Apache 2.0)
- **`pnnbao97/VieNeu-TTS`** & **`pnnbao-ump/VieNeu-TTS-140h`** (Kỹ thuật EOS-safe budget filtering, LoRA single-speaker, pipeline Parquet/GGUF/ONNX, dataset 140h đa vùng miền)

---

## 1. Các tối ưu hóa đã tích hợp sẵn

1. **Bộ chuẩn hóa tiếng Việt thuần Python (`neutts/vi_normalizer.py`)**:
   - Chạy trên **macOS Apple Silicon, Linux, Windows** mà không cần binary C++ `vinorm` (tự động dùng `vinorm` nếu bạn bật `--prefer-vinorm` trên Linux).
   - Chuẩn hóa số đếm, số thập phân, phần trăm, ngày tháng (`23/12/2026`), giờ (`14:30`), tiền tệ (`150.000đ`, `500k`, `$10`), đơn vị (`km/h`, `kg`, `°C`, `GB`...) và viết tắt (`TP.HCM`, `PGS.TS`...).
   - Tích hợp `VietnamesePhonemizer` trong `neutts/phonemizers.py` hỗ trợ 3 phương ngữ `vi` (Bắc), `vi-vn-x-central` (Trung), `vi-vn-x-south` (Nam).
2. **Đọc văn bản dài vượt giới hạn 30 giây (`NeuTTS.infer_long`)**:
   - Tự tách câu theo dấu câu và ghép các đoạn audio bằng **cross-fade mượt mà** để không bị tiếng tách/gãy âm.
3. **Huấn luyện tối ưu (`finetune_vi/train_vi.py`)**:
   - **Warm-start từ `dinhthuan/neutts-air-vi`**: Chỉ cần 10–30 phút audio giọng riêng + LoRA là hội tụ nhanh và chuẩn thanh điệu.
   - **Dynamic Padding Collator**: Pad theo batch (bội số của 8) thay vì pad cứng 2048 tokens → nhanh hơn 3–4x, giảm mạnh VRAM.
   - **EOS-safe Filtering**: Lọc bỏ mẫu vượt `max_seq_len` thay vì cắt cụt làm mất `<|SPEECH_GENERATION_END|>`.
   - **In-context Voice Cloning Pairing (`cloning_pair_prob: 0.5`)**: Ghép ngẫu nhiên 2 câu của cùng speaker làm `(ref -> target)` và chỉ tính loss trên phần target để giữ vững khả năng nhân bản giọng 3–5 giây.
   - **Theo dõi `speech_token_acc`** trên tập eval để phát hiện sớm lỗi alignment giữa phoneme và audio codes.

---

## 2. Cài đặt môi trường

```bash
# Cài trọn bộ PyTorch + NeuCodec + Fine-tune (LoRA/Full) + FastAPI server tiếng Việt
pip install -e ".[vi]"

# (Tùy chọn) Nếu muốn chạy on-device CPU với GGUF + ONNX
pip install llama-cpp-python onnxruntime

# (Tùy chọn) Nếu muốn chấm WER tiếng Việt tự động bằng Whisper trong eval_vi.py
pip install faster-whisper
```

> **Lưu ý về Hugging Face:** Các repo như `neuphonic/neucodec`, `neuphonic/neutts-air`, và `pnnbao-ump/VieNeu-TTS-140h` yêu cầu đăng nhập `hf auth login` (hoặc đặt biến `HF_TOKEN`) và bấm đồng ý điều khoản trên trang Hugging Face trước khi tải.

---

## 3. Quy trình 4 bước

### Bước 1: Chuẩn bị dữ liệu (Encode NeuCodec → Parquet)

**Cách A — Dùng dataset công khai `pnnbao-ump/VieNeu-TTS-140h` (~140h đa vùng miền):**
```bash
python finetune_vi/prepare_dataset.py \
    --hf-dataset pnnbao-ump/VieNeu-TTS-140h \
    --split train \
    --out data/vieneu_140h.parquet
```
*(Thêm `--streaming --max-samples 5000` nếu muốn chạy thử nhanh không tải toàn bộ 49 shard.)*

**Cách B — Dùng giọng nói riêng của bạn (cấu trúc giống VieNeu-TTS):**
```text
data/my_voice/
  metadata.csv     # Mỗi dòng: file_name|nội dung văn bản[|speaker_id]
  raw_audio/       # Các file .wav/.mp3/.flac (3–15 giây, sạch, không nhạc nền)
```
```bash
python finetune_vi/prepare_dataset.py \
    --local-dir data/my_voice \
    --default-speaker my_voice \
    --out data/my_voice.parquet
```

---

### Bước 2: Fine-tune (LoRA hoặc Full)

**Kịch bản 1 — Fine-tune giọng riêng / miền văn bản (10 phút – 10 giờ, GPU 8–16 GB VRAM):**
Khởi tạo từ `dinhthuan/neutts-air-vi` bằng LoRA và tự merge ra model độc lập:
```bash
python finetune_vi/train_vi.py \
    --base-model dinhthuan/neutts-air-vi \
    --data data/my_voice.parquet \
    --mode lora --lora-r 16 --lora-alpha 32 --merge-lora \
    --lr 1e-4 --epochs 3 --batch-size 4 --grad-accum 4 \
    --cloning-pair-prob 0.5 \
    --output-dir outputs/my-voice-vi
```

**Kịch bản 2 — Full fine-tune quy mô lớn (50–140+ giờ như `VieNeu-TTS-140h`, GPU 24 GB VRAM):**
```bash
python finetune_vi/train_vi.py \
    --base-model neuphonic/neutts-air \
    --data data/vieneu_140h.parquet \
    --mode full \
    --lr 3e-5 --epochs 2 --batch-size 4 --grad-accum 8 \
    --cloning-pair-prob 0.5 \
    --output-dir outputs/neutts-air-vi-140h
```
Hoặc chạy qua file cấu hình: `python finetune_vi/train_vi.py --config finetune_vi/config_vi.yaml`.

---

### Bước 3: Xuất GGUF để chạy On-device CPU

```bash
python finetune_vi/export_gguf.py \
    --model-dir outputs/my-voice-vi/merged \
    --out-dir outputs/my-voice-gguf \
    --name neutts-air-vi \
    --llama-cpp-dir ~/llama.cpp \
    --quants Q8_0 Q4_K_M
```

---

### Bước 4: Chạy thử (Inference & Voice Cloning)

**Chạy bằng PyTorch (hoặc chạy ngay `dinhthuan/neutts-air-vi` chưa cần train):**
```bash
python finetune_vi/infer_vi.py \
    --backbone dinhthuan/neutts-air-vi \
    --ref-audio path/to/ref_5s.wav \
    --ref-text "Nội dung chính xác của đoạn âm thanh mẫu." \
    --text "Hôm nay ngày 23/12/2026, hệ thống TTS tiếng Việt chạy hoàn toàn trên thiết bị cá nhân." \
    --save-ref-codes ref_voice.pt \
    --out demo_vi.wav
```

**Chạy siêu nhẹ trên CPU (GGUF Q4_K_M + NeuCodec ONNX int8):**
```bash
python finetune_vi/infer_vi.py \
    --backbone outputs/my-voice-gguf/neutts-air-vi-q4_k_m.gguf \
    --codec neuphonic/neucodec-onnx-decoder-int8 \
    --backbone-device cpu --codec-device cpu \
    --ref-codes ref_voice.pt \
    --ref-text "Nội dung chính xác của đoạn âm thanh mẫu." \
    --text "Đoạn văn dài nhiều câu sẽ được tự động tách và nối cross-fade mượt mà." \
    --out demo_cpu.wav
```

---

### Bước 5: Đóng gói giọng mẫu, chạy API Server chuẩn OpenAI & Đánh giá chất lượng

**1. Đóng gói & kiểm tra chất lượng giọng mẫu (`voices_vi/`):**
```bash
python finetune_vi/make_voice_vi.py \
    --audio samples/my_voice.wav \
    --name ha_noi_nu \
    --transcript "Xin chào, tôi là trợ lý giọng nói tiếng Việt." \
    --region north --gender female \
    --out-dir voices_vi
```

**2. Chạy HTTP API Server chuẩn OpenAI (`/v1/audio/speech`):**
```bash
python finetune_vi/server_vi.py \
    --backbone dinhthuan/neutts-air-vi \
    --voices-dir voices_vi \
    --host 0.0.0.0 --port 8000
```
Gọi thử bằng `curl` (hoặc bất kỳ OpenAI SDK nào):
```bash
curl -X POST http://localhost:8000/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"model":"neutts-air-vi","voice":"ha_noi_nu","input":"Hôm nay ngày 23/12/2026, giá vé là 150.000đ.","response_format":"wav"}' \
    --output speech.wav
```

**3. Benchmark tốc độ (RTF) & độ chính xác phát âm (WER) giữa các checkpoint:**
```bash
python finetune_vi/eval_vi.py \
    --backbone outputs/my-voice-vi/merged \
    --ref-codes voices_vi/ha_noi_nu.pt \
    --ref-text "Xin chào, tôi là trợ lý giọng nói tiếng Việt." \
    --out-dir eval_results/run1 \
    --whisper-model small
```

---

## 4. Lưu ý quan trọng về Giấy phép (License)

| Thành phần | Giấy phép | Dùng thương mại? |
| :--- | :--- | :--- |
| `neuphonic/neutts-air` & `dinhthuan/neutts-air-vi` | **Apache 2.0** | Có (tự do thương mại) |
| `pnnbao97/VieNeu-TTS` (mã nguồn) | **Apache 2.0** | Có |
| `pnnbao-ump/VieNeu-TTS-140h` (dataset) | **CC BY-NC 4.0** | **Không** (chỉ dùng nghiên cứu / phi thương mại) |

> Nếu bạn phát triển sản phẩm **thương mại**, hãy khởi tạo từ `dinhthuan/neutts-air-vi` (Apache 2.0) và fine-tune bằng **dữ liệu tự thu thập hoặc dữ liệu có giấy phép thương mại**, tránh train trực tiếp trên dataset mang nhãn `NC` (`CC BY-NC-4.0`).
