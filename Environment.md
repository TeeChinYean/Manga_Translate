# Environment.md

## 系統
- Windows 11，NVIDIA GPU (實測 RTX 3050 Laptop 4GB)，16 GB RAM
- 不使用 Docker

## 工具與版本
| 工具 | 版本 | 說明 |
|---|---|---|
| uv | 最新 | setup_env.ps1 安裝；pyproject.toml + uv.lock 鎖版本 |
| ziglang (zig cc) | 0.17.1 (只在 `uv run --with ziglang` 時暫時安裝) | 只用來編 MangaTranslate.exe：`uv run --with ziglang python launcher/build.py`，任何作業系統都能編出 Windows 執行檔。執行程式不需要 |
| Python | 3.12 (.python-version，uv 自動下載) | 不需要 PyTorch |
| onnxruntime-directml | 1.24.x (uv.lock) | Windows GPU：偵測、MangaOCR；LaMa 走 CPU |
| rapidocr-onnxruntime | uv.lock | 備援 OCR / 偵測 |
| llama.cpp (llama-server) | GitHub 最新 release (setup_llama.ps1 下載時記錄 tag) | Windows CUDA 12 / Vulkan / CPU 版 |
| 模型 | unsloth/Qwen3.5-4B-GGUF Q4_K_M (~2.7 GB) | 放在 models/ |
| comic-text-detector.onnx | manga-image-translator beta-0.3 | pdf_translate/data/models/onnx/ |
| lama_fp32.onnx | Carve/LaMa-ONNX | pdf_translate/data/models/onnx/ |
| MangaOCR ONNX | mayocream/manga-ocr-onnx | pdf_translate/data/models/manga-ocr-onnx/ |
| onnxconverter-common | 最新 (只在 `uv run --with onnxconverter-common` 時暫時安裝) | 只給 optimize_models.py 產生 `encoder_model_fp16.onnx` (給內顯用的半精度編碼器)；沒有它只是跳過這一個檔 |
| onnx | 最新 (只在 `uv run --with onnx` 時暫時安裝) | 只給 pdf_translate/optimize_models.py 用；執行網頁不需要 |
| 加速版模型 | optimize_models.py 產生 (~580 MB) | comic-text-detector.opt*.onnx / .opt.data、decoder_cross*.onnx、decoder_step*.onnx、decoder_cached*.onnx、lama_dyn.onnx |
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
| LLAMA_SLOTS | 有 GPU 時 2，否則 1 | llama-server 同時處理幾個請求 (`--parallel`)。2026-12-12 實測第5巻 25 頁：1 個 72.2 s → 2 個 54.9 s，顯存 3511 → 3559 MB。上下文由各 slot 平分：2 個時每個 4096 token，一批 12 句最多用到約 2200，夠用；`context_chunk_size` 調到 30 句以上才會超過（會自動對半拆開重試） |
| EXTRACT_CACHE | 1 | 同一份 PDF 重跑時沿用上次的偵測 + OCR 結果 (`pdf_translate/data/extract_cache/`，一本一個檔，約 10-15 MB)。PDF 內容、語言、模型檔、影響結果的設定、擷取程式碼任何一項不同就重新擷取。0 = 每次都重新擷取 |
| EXTRACT_CACHE_MAX_MB | 400 | 上面那個資料夾的上限，超過時先刪最久沒用到的 |
| OCR_ENCODER_DEVICE | auto | MangaOCR 編碼器跑在哪裡：`auto` (NVIDIA 旁邊有內顯才試)、`cpu`、`igpu`、`dml:<編號>`。模型放在子行程 (`core/adapter_worker.py`，記錄在 `pdf_translate/data/adapter_worker.log`)；先和 CPU 並排比對，比 CPU 快一成以上才切換，之後任何失敗都回 CPU |
| DETECTOR_DEVICE | auto | 文字偵測跑在哪裡：`auto` (NVIDIA 旁邊有內顯就用內顯，否則 CPU)、`cpu`、`igpu` (筆電上閒置的內顯，經 DirectML)、`dml:<編號>` (指定顯示卡)。內顯開不起來、執行出錯或跑到 NVIDIA 那張卡上時自動回到 CPU。2026-12-13 實測第5巻 25 頁：61.2 s → 53.9 s |
| TRANSLATE_CONCURRENCY | 跟 LLAMA_SLOTS | stream / overlap 模式同時送幾批翻譯。每批仍照頁序開始；serial 模式不受影響 |
| LLAMA_ARGS | (空) | 額外 llama-server 參數 |
| PDF_LLM_MAX_CTX | 8192 | LLM 上下文 |
| LLM_THINKING | (空) | 1 = 保留 Qwen 思考 |
| MANGA_OCR_BEAMS | 1 | 4 = 原版 beam search (慢 ~2-4 倍；合成測試準確度沒更好) |
| MANGA_OCR_INT8 | 1 | 0 = 用 fp32 模型 (int8 檔案存在時預設用 int8) |
| EXTRACT_DEVICE | cpu | auto = 顯存夠才把偵測 / MangaOCR 放 GPU。4GB 卡上不建議：2026-12-10 實測 GPU OCR 變慢且 LLM 卡住 |
| EXTRACT_VRAM_RESERVE_MB | 0 | GPU 擷取時保留不用的顯存 (預設全部使用) |
| PIPELINE_MODE | auto | auto：LaMa 在 CPU 時 stream (擷取+翻譯+消字同時)，GPU LaMa 時 overlap；也可 serial / overlap / overlap_render |
| TRANSLATE_BATCH_LINES | 12 | 每次送給 Qwen 的行數。2026-12-10 實測第5巻 25 頁 (stream)：6→133.4s、**12→130.2s**、24→140.6s、36→145.8s、48→145.4s；越大 LLM 總時間越少但開始得晚、尾段越長 |
| TRANSLATE_CONTEXT_LINES | 6 | 每次翻譯時附上前面已翻好的幾句當上下文 (只給模型參考，不會重翻)；0 = 關閉 |
| LAMA_PARALLEL_WHILE_EXTRACTING | LAMA_PARALLEL 的一半 | stream 模式擷取中同時跑的 LaMa 數，讓 OCR 保有 CPU |
| DETECTOR_OPT | 1 | 0 = 不用加速版偵測模型 (comic-text-detector.opt.onnx) |
| DETECTOR_RECT | 1 | 0 = 偵測一律用 1024x1024；1 = 直式頁用 1024x768 等長方形輸入 (只在 CPU) |
| MANGA_OCR_SPLIT | 1 | 0 = 不用拆開的 MangaOCR 解碼器 (decoder_cross / decoder_step) |
| MANGA_OCR_KV_CACHE | 1 | 0 = 不用帶 self-attention cache 的解碼器 (decoder_cached)，改用 decoder_step。只在 CPU 使用 |
| MANGA_OCR_ENC_BATCH | CPU 1 / GPU 64 | MangaOCR 編碼器每次處理幾張小圖。2026-12-11 實測 4 核 16 張 int8：16→1.69s、8→1.71s、4→1.61s、2→1.51s、**1→1.36s** |
| TELEA_FLAT_FILL | 1 | 在平整白底 / 黑底上的字直接塗周圍的顏色，不跑 Telea。0 = 全部用 Telea (舊行為) |
| PASSTHROUGH_PAGES | 1 | 沒有譯文要畫的頁不重繪：PDF 放原頁、ZIP 放原圖。0 = 每頁都重繪 (舊行為) |
| CPU_BUDGET | 1 | 統一分配 CPU (core/cpu_budget.py)：模型的執行緒加起來不超過邏輯 CPU 數 − 保留 (≥8 個 CPU 時保留 2)。12 個 CPU：擷取 7 + LaMa 3；偵測和 OCR 不同時跑 (model_gate)；OpenCV 2 執行緒。0 = 舊預設 (各自全開) |
| EXTRACT_WORKERS | 1 (CPU_BUDGET=0 時 2) | stream / overlap 模式同時擷取幾頁 (有 CPU 分配時，就算調高，模型仍然一次只跑一個) |
| EXTRACT_WORKERS_SERIAL | 1 (CPU_BUDGET=0 時 4) | serial 模式同時擷取幾頁 |
| DETECTOR_THREADS | 0 | 偵測模型的 ORT 執行緒數；0 = 用 CPU 分配的值 (CPU_BUDGET=0 時 ORT 自己決定) |
| MANGA_OCR_THREADS | 0 | MangaOCR 的 ORT 執行緒數；0 = 同上 |
| LLAMA_PRIORITY | above | Windows 上 llama-server 的優先權高於一般 (CPU 被模型佔滿時，餵 GPU 的那條執行緒不用排隊)；normal = 不調整 |
| OCR_CROP_SCALE | 2 | MangaOCR 的小圖從 850px × 這個倍數的頁面裁 (1-4)。1 = 舊行為。2026-12-12 實測第5巻 16-30 頁：27 句讀法不同，肉眼核對 11 句變好、5 句變差、11 句一樣對 / 一樣錯；擷取多約 4% 時間 |
| BUBBLE_GUARD | 1 | 0 = 關閉「文字在封閉氣泡內就保留氣泡」的判斷 (回到舊行為) |
| LAMA_DYNAMIC | 1 | 0 = 不用 lama_dyn.onnx (任意輸入大小)，回到固定 512x512 的 lama_fp32.onnx |
| LAMA_MIN_SIDE | 256 | lama_dyn.onnx 的最小視窗邊長 (128-512)。越小越快；512 = 和以前一樣大的視窗 |
| ORT_SPIN | 0 | 1 = ONNX Runtime 執行緒等待時空轉 (ORT 原本預設)。0 時偵測 / OCR / LaMa 同時跑比較快，見 FEATURES.md |
| APP_LOG | data/app.log | 日誌檔位置 (測試用暫存檔) |

## 測試
```
uv run python -m unittest discover -s test
```
(Windows 上會跳過用 shell 假伺服器的測試；沒下載模型時跳過真模型測試)

含模型優化器的測試 (需要 onnx；加 `TEST_LAMA_OPT=1` 會連真的 LaMa 模型一起測，多約 20 秒)：
```
uv run --with onnx python -m unittest discover -s test
```

產生加速版模型 (setup_models.ps1 會自動執行；模型更新後再跑一次)：
```
uv run --with onnx --with onnxconverter-common python pdf_translate/optimize_models.py
```

MangaOCR 速度 / 準確度 bench：在 pdf_translate/ 執行 `uv run python ../test/bench_manga_ocr.py`

## 裝置量測 (CPU 對內顯)

雙擊 `bench_devices.bat` (或 `python test/bench_devices.py`)。先開著 `start_web_app.bat` 才會量「LLM 同時翻譯」那一段。輸入是 `pdf_translate/data/bench/` 裡的真實頁面 (不進 git)，結果在同一個資料夾的 `result.json`。加 `--all` 連 NVIDIA 那張也量 (它和 LLM 共用顯存，預設跳過)。
