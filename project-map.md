# 專案導航圖 (project-map)

```mermaid
flowchart LR
  subgraph Start["啟動"]
    BAT["start_web_app.bat / .ps1"]
    EXE["MangaTranslate.exe<br/>launcher/launcher.c"]
    SETUP["setup_llama.ps1<br/>下載 llama.cpp + GGUF"]
    SMOD["setup_models.ps1<br/>下載 ONNX 模型"]
    OPT["加速版模型<br/>pdf_translate/optimize_models.py"]
  end
  subgraph API["API (main.py)"]
    MAIN["FastAPI app<br/>pdf_translate/main.py"]
    UI["網頁介面<br/>templates/index.html"]
    AUTH["登入<br/>core/auth.py"]
  end
  subgraph Pipeline["流程"]
    PIPE["core/pipeline.py"]
    ASYNC["core/async_stages.py"]
    EXT["core/extractor.py"]
    MOCR["core/manga_ocr_onnx.py"]
    OFF["內顯分擔<br/>core/offload.py"]
    XC["擷取結果快取<br/>core/extract_cache.py"]
    AW["子行程<br/>core/adapter_worker.py"]
    REN["core/renderer.py"]
  end
  subgraph LLM["翻譯 / LLM"]
    ENG["core/engine.py"]
    LL["core/llama_local.py<br/>直接啟動 llama-server"]
    LT["core/local_translator.py"]
    TC["core/text_check.py"]
    LF["core/llm_filter.py (未被引用)"]
  end
  subgraph Shared["Shared/Utils"]
    DOC["core/document_skill.py"]
    FON["core/fonts.py"]
    HW["core/hardware.py"]
    GPU["core/gpu_budget.py"]
    CPUB["CPU 分配<br/>core/cpu_budget.py"]
    MW["core/manga_worker.py"]
    LW["core/lama_worker.py"]
  end
  BAT --> MAIN
  EXE --> MAIN
  SETUP -.-> LL
  SMOD --> OPT
  OPT -.->|"opt*.onnx / decoder_cross / decoder_step / decoder_cached"| EXT & MOCR
  OPT -.->|"lama_dyn.onnx"| REN
  MOCR --> HW
  MOCR --> OFF
  EXT --> XC
  OFF --> HW
  OFF -.->|"子行程 + pipe"| AW
  AW --> HW
  MAIN --> UI & AUTH
  MAIN --> ENG & EXT & REN & DOC & TC & FON & HW & GPU & ASYNC
  MAIN -->|"llm_slots"| LL
  PIPE --> ENG & EXT & REN & GPU
  ENG --> LL & LT
  EXT --> MW & HW & MOCR
  REN --> FON & LW & HW
  GPU --> HW
  EXT & MOCR & REN & MAIN --> CPUB
  DOC --> FON
  LL -->|"port 18089"| LLAMA["llama/ llama-server.exe<br/>models/*.gguf"]
```

| Feature / Function | Related files |
|---|---|
| 本地 LLM 啟動 (llama.cpp) | core/llama_local.py, core/engine.py, setup_llama.ps1 |
| 網頁託管 / 區網 / 登入 | pdf_translate/main.py (HOST/PORT), core/auth.py, start_web_app.bat, start_web_app.ps1 |
| 雙擊啟動的 .exe (應用程式視窗 / 主控台模式 / 捷徑) | MangaTranslate.exe, launcher/launcher.c, launcher/loading.html, launcher/launcher.rc, launcher/app.ico, launcher/build.py |
| MTP / KV cache / 顯存檢查 | core/llama_local.py, core/engine.py |
| 翻譯 (含跨批次上下文) | core/engine.py, core/local_translator.py, core/text_check.py |
| 擷取 / OCR | core/extractor.py, core/manga_ocr_onnx.py, core/manga_worker.py (torch 可選) |
| 同一本重跑不再偵測 / OCR (擷取結果快取) | core/extract_cache.py, core/extractor.py (_cached_page, _cache_settings) |
| OCR 編碼器交給內顯 (子行程、先比對再切換、失敗回 CPU) | core/offload.py, core/adapter_worker.py, core/manga_ocr_onnx.py, core/extractor.py (ocr_encoder_status), pdf_translate/optimize_models.py (encoder_model_fp16.onnx) |
| 安裝 | setup_env.ps1, setup_models.ps1, setup_llama.ps1, pyproject.toml, uv.lock |
| 模型加速 (偵測裁剪 / 長方形輸入、OCR 解碼器拆開 + KV cache、LaMa 任意輸入大小、ORT 不空轉) | pdf_translate/optimize_models.py, core/extractor.py, core/manga_ocr_onnx.py, core/hardware.py, core/renderer.py, setup_models.ps1 |
| 消字 / 排版 (含封閉氣泡判斷、LaMa 視窗) | core/renderer.py, core/lama_worker.py, core/fonts.py |
| 顯存調度 | core/gpu_budget.py, core/hardware.py |
| CPU 分配 (模型之間不互搶) | core/cpu_budget.py, core/extractor.py, core/manga_ocr_onnx.py, core/renderer.py, pdf_translate/main.py, core/llama_local.py (優先權) |
| 沒有譯文的頁保留原頁 | pdf_translate/main.py (page_has_translation, original_page_image, write_result_zip) |
| 本機調參 (執行緒 / 並行數，不重啟) | pdf_translate/main.py (/api/v1/debug/tune), core/renderer.py (set_lama_layout), core/extractor.py (EXTRACT_WORKERS), core/hardware.py (ort_threads) |
| Excel 台本 / 校對 | core/document_skill.py |
| 術語表編輯 (網頁) | templates/index.html (termsEditor), pdf_translate/main.py (/api/v1/terms), core/engine.py (read_series_terms, write_series_terms), data/terms/<系列>.json |
