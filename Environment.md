# Environment.md

## 系統
- Windows 11，NVIDIA GPU (實測 RTX 3050 Laptop 4GB)，16 GB RAM
- 不使用 Docker

## 工具與版本
| 工具 | 版本 | 說明 |
|---|---|---|
| uv | 最新 | setup_env.ps1 安裝；pyproject.toml + uv.lock 鎖版本 |
| Python | 3.12 (.python-version，uv 自動下載) | 不需要 PyTorch |
| onnxruntime-directml | 1.24.x (uv.lock) | Windows GPU：偵測、MangaOCR；LaMa 走 CPU |
| rapidocr-onnxruntime | uv.lock | 備援 OCR / 偵測 |
| llama.cpp (llama-server) | GitHub 最新 release (setup_llama.ps1 下載時記錄 tag) | Windows CUDA 12 / Vulkan / CPU 版 |
| 模型 | unsloth/Qwen3.5-4B-GGUF Q4_K_M (~2.7 GB) | 放在 models/ |
| comic-text-detector.onnx | manga-image-translator beta-0.3 | pdf_translate/data/models/onnx/ |
| lama_fp32.onnx | Carve/LaMa-ONNX | pdf_translate/data/models/onnx/ |
| MangaOCR ONNX | mayocream/manga-ocr-onnx | pdf_translate/data/models/manga-ocr-onnx/ |
| MTP 模型 (可選) | prithivMLmods/Qwen3.5-4B-MTP-GGUF Q4_K_M | setup_llama.ps1 -Mtp |

## 環境變數
| 變數 | 預設 | 用途 |
|---|---|---|
| HOST | 127.0.0.1 | 0.0.0.0 = 區網可存取 |
| PORT | 8000 | 網頁埠 |
| LLAMA_SERVER_BIN | llama/**/llama-server.exe | 指定 llama-server |
| LLAMA_MODEL_PATH | models/*.gguf | 指定模型 |
| LLAMA_KV_TYPE | q8_0 | KV cache 精度；f16 = 關閉 8-bit |
| LLAMA_MTP | auto | auto = GGUF 有 MTP 層才開；1 / 0 強制 |
| APP_PASSWORD | (空；區網模式自動產生) | 網頁登入密碼 |
| LLM_EXPECTED_VRAM_MB | (自動量測) | 手動指定 LLM 完整在顯存時的用量 |
| LLAMA_ARGS | (空) | 額外 llama-server 參數 |
| PDF_LLM_MAX_CTX | 8192 | LLM 上下文 |
| LLM_THINKING | (空) | 1 = 保留 Qwen 思考 |
| MANGA_OCR_BEAMS | 1 | 4 = 原版 beam search (慢 ~2-4 倍；合成測試準確度沒更好) |
| MANGA_OCR_INT8 | 1 | 0 = 用 fp32 模型 (int8 檔案存在時預設用 int8) |
| EXTRACT_DEVICE | cpu | auto = 顯存夠才把偵測 / MangaOCR 放 GPU。4GB 卡上不建議：2026-12-10 實測 GPU OCR 變慢且 LLM 卡住 |
| EXTRACT_VRAM_RESERVE_MB | 0 | GPU 擷取時保留不用的顯存 (預設全部使用) |
| PIPELINE_MODE | auto | auto：LaMa 在 CPU 時 stream (擷取+翻譯+消字同時)，GPU LaMa 時 overlap；也可 serial / overlap / overlap_render |
| TRANSLATE_BATCH_LINES | 12 | 每次送給 Qwen 的行數。2026-12-10 實測第5巻 25 頁 (stream)：6→133.4s、**12→130.2s**、24→140.6s、36→145.8s、48→145.4s；越大 LLM 總時間越少但開始得晚、尾段越長 |
| LAMA_PARALLEL_WHILE_EXTRACTING | LAMA_PARALLEL 的一半 | stream 模式擷取中同時跑的 LaMa 數，讓 OCR 保有 CPU |
| APP_LOG | data/app.log | 日誌檔位置 (測試用暫存檔) |

## 測試
```
uv run python -m unittest discover -s test
```
(Windows 上會跳過用 shell 假伺服器的測試；沒下載模型時跳過真模型測試)

MangaOCR 速度 / 準確度 bench：在 pdf_translate/ 執行 `uv run python ../test/bench_manga_ocr.py`
