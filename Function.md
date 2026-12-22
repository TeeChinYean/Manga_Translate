# Function.md — 檔案用途

| 檔案 | 用途 | 連接 |
|---|---|---|
| pdf_translate/main.py | FastAPI 伺服器、上傳 / 狀態 / 編輯 / 下載 / 術語表 API；`/api/v1/debug/tune` 只限本機，不重啟就能改執行緒 / 並行設定並重新載入模型 (調參用，不存檔)，`/api/v1/debug/llm_bench` 量本機 LLM 的每秒 token 數；沒有譯文的頁直接保留原頁 (`page_has_translation`、`original_page_image`、`write_result_zip`)；LaMa 在 CPU 時用 stream 模式；下載檔被占用時背景重試刪除；`HOST`、`PORT` 控制綁定位址，非本機時一定要密碼 | auth, engine, llama_local, extractor, renderer, document_skill, text_check, fonts, hardware, gpu_budget, async_stages |
| core/engine.py | 翻譯主邏輯；讀寫某系列的術語檔 (`read_series_terms` / `write_series_terms`，給網頁術語表用)；每批翻譯附上前幾句譯文當上下文 (`_context_begin` / `_context_end`，換任務時清空；同時翻兩批時，前一批還沒翻完的句子以原文附上)；檢查並自動啟動 LLM (port 18089)；請求預設關閉 Qwen 思考；啟動後量顯存，被擠掉時重啟 (B29) | llama_local, local_translator |
| core/llama_local.py | 找 `llama/` 內的 llama-server 與 `models/*.gguf`，直接啟動 (無 Docker)，KV cache 預設 8-bit；讀 GGUF 判斷 MTP，MTP 啟動失敗自動改不帶 MTP；日誌寫到 data/llama-server.log | 被 engine 使用 |
| core/manga_ocr_onnx.py | MangaOCR 用 ONNX Runtime 跑 (無 torch)：預設 int8 + greedy + no_repeat 3，解完的句子移出批次 (比 fp32 beam4 快約 8 倍)；int8 壞掉自動用 fp32；有 decoder_cross / decoder_step 時用拆開的解碼器，CPU 上有 decoder_cached 時用帶 cache 的；CPU 上編碼器一次一張 | 被 extractor 使用 |
| core/extract_cache.py | 每頁的擷取結果 (文字框、OCR 文字、文字遮罩) 留到下次：同一份 PDF、同樣的模型 / 設定 / 擷取程式碼再跑時直接讀回，不再偵測和 OCR。一本一個 `.jsonl` 檔 (`data/extract_cache/`)，超過上限刪最久沒用的 | 被 extractor 使用 |
| core/offload.py | MangaOCR 編碼器改由閒置的內顯執行 (`OCR_ENCODER_DEVICE`)：模型放在子行程，先和 CPU 並排比對輸出與速度 (`EncoderOffload`)，確定比較快才切換；逾時、行程死掉、輸出不對、變慢都回到 CPU | adapter_worker (子行程), hardware；被 manga_ocr_onnx 使用 |
| core/adapter_worker.py | 上面的子行程：在 DirectML 顯示卡上載入模型 (多個版本時挑輸出相同且最快的)、分批執行；當掉只影響自己 | hardware |
| pdf_translate/optimize_models.py | 一次性產生加速版模型：偵測模型去掉沒用到的 det 輸出、長方形輸入版本 (共用權重檔)；MangaOCR 解碼器拆成 cross (每張圖算一次) + step (每個字一次)，再加上 self-attention cache 版 (cached：每步只算新的一個字)；LaMa 改成任意輸入大小 (lama_dyn.onnx)。產生後自動和原模型比對 | 被 setup_models.ps1 呼叫；輸出給 extractor、manga_ocr_onnx 使用 |
| core/auth.py | 區網登入 (HTTP Basic，APP_PASSWORD) | 被 main.py 使用 |
| core/pipeline.py / async_stages.py | 擷取 → 翻譯 → 重繪 的流水線；`translate_concurrency` 決定同時送幾批翻譯 (一個 LLM slot 一批) | engine, extractor, renderer, gpu_budget |
| core/extractor.py | 偵測氣泡 + OCR；優先 ONNX MangaOCR，沒偵測模型時用 EasyOCR 或 RapidOCR；有加速版偵測模型時依頁面長寬選輸入大小 (`_detector_input_size`、`_rect_detector`)；MangaOCR 小圖從 2 倍解析度裁 (`OCR_CROP_SCALE`)；文字偵測可改跑在閒置的內顯上 (`DETECTOR_DEVICE`，失敗時回 CPU) | manga_ocr_onnx, manga_worker, hardware |
| core/renderer.py | LaMa 消字 + 中文排版；有 lama_dyn.onnx 時小區域用小視窗 (`_lama_plan`、`_lama_inpaint_window`，最小 256)，否則固定 512；`_closed_bubble` 判斷文字是否在封閉氣泡內 (是：只擦字、保留氣泡，不走描邊字 / LaMa) | fonts, lama_worker, hardware |
| core/local_translator.py | 本地翻譯備援 | — |
| core/text_check.py | 譯文檢查與重譯提示 | — |
| core/document_skill.py | Excel 台本匯出 / 回填 | fonts |
| core/cpu_budget.py | 統一的 CPU 分配：偵測 / OCR (一次一頁、不同時跑) 共用擷取份額，LaMa 一份，OpenCV 2 執行緒；總數不超過邏輯 CPU 數 | 被 extractor, manga_ocr_onnx, renderer, main 使用 |
| core/fonts.py / hardware.py / gpu_budget.py | 字型、GPU 偵測、顯存預算；hardware.ort_quiet_threads 關掉 ORT 執行緒空轉 (偵測 / OCR / LaMa 共用) | hardware |
| core/llm_filter.py | 舊 OCR 後處理 (目前沒被引用) | — |
| setup_env.ps1 / setup_models.ps1 | uv 建 .venv；下載 ONNX 模型，最後執行 optimize_models.py | pyproject.toml, uv.lock, optimize_models.py |
| setup_llama.ps1 | 一次性下載 llama.cpp 與 Qwen 3.5 4B GGUF | llama_local |
| start_web_app.bat / .ps1 | 一鍵啟動；`lan` / `-Lan` 開放區網 | main.py |
| MangaTranslate.exe (launcher/launcher.c) | 啟動程式。應用程式模式 (預設)：伺服器在沒有視窗的主控台執行 (整個行程樹放在一個 job object 裡)、輸出寫到 `data/server_output.log`，介面用 Edge / Chrome 的 `--app` 視窗開啟 (先顯示 launcher/loading.html)，關視窗就結束伺服器和本資料夾的 llama-server。`console` / `lan`：和 .bat 相同。只是啟動器，模型和 .venv 仍在資料夾裡 | main.py |

```mermaid
flowchart LR
  BAT[start_web_app] --> MAIN[main.py]
  MAIN --> ENG[engine.py] --> LL[llama_local.py] --> SRV[llama-server :18089]
  SETUP[setup_llama.ps1] --> SRV
  MAIN --> AUTH[auth.py]
  MAIN --> EXT[extractor.py] & REN[renderer.py]
  SM[setup_models.ps1] --> OPT[optimize_models.py] -.加速版模型.-> EXT
  EXT --> MOCR[manga_ocr_onnx.py]
  EXT & REN & MOCR --> HW[hardware.py]
```
