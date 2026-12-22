# file.md — 資料夾內容

**/ (根目錄)**
- start_web_app.bat / start_web_app.ps1 — 啟動腳本 (auto|cpu|gpu, lan)
- MangaTranslate.exe — 啟動用的小程式 (約 110 KB)：預設是「應用程式」模式 (自己的視窗、沒有主控台)，`console` 參數時和 .bat 一樣；由 launcher/ 編出來
- launcher/ — launcher.c (wWinMain, run_app, run_console, start_server, open_window, stop_llama, free_port, make_shortcuts, 模式設定表)、loading.html (視窗先顯示的等待頁)、launcher.rc + app.ico (圖示 / 版本資訊)、build.py (用 zig 編譯)
- setup_env.ps1 — uv 建 .venv (無 torch；-Torch 加舊路線)
- setup_models.ps1 — 下載 comic-text-detector / LaMa / MangaOCR ONNX
- pyproject.toml, uv.lock, .python-version — 套件與版本鎖
- setup_llama.ps1 — 下載 llama.cpp + GGUF
- llama/ (git 忽略) — llama-server.exe 等
- models/ (git 忽略) — *.gguf
- project-map.md, Function.md, file.md, Environment.md, Bug.md, README.md, FEATURES.md, ROADMAP.md

**pdf_translate/**
- main.py — FastAPI `app`；路由 `/`, `/api/v1/translate/*`, `/api/v1/edit/*`, `/api/v1/preview/render`, `/api/v1/fonts`, `/api/v1/terms` (GET / PUT), `/api/v1/debug/tune` (GET / POST), `/api/v1/debug/llm_bench` (POST), `/api/v1/download/{filename}`
- download_model.py, export_onnx.py — 模型下載 / ONNX 匯出
- optimize_models.py — prune_outputs, rect_variant, optimize_detector, free_input_size, optimize_lama, split_decoder, cache_decoder, optimize_manga_decoder, main (產生加速版模型)
- templates/index.html — 網頁介面 (含術語表編輯視窗：termsOpen, termsSave, termsAddRow, termsCollect)

**pdf_translate/core/**
- llama_local.py — find_llama_server, find_model, gguf_nextn_layers, mtp_wanted, kv_args, llm_slots, build_cmd, config_key, launch, note_stop
- auth.py — password, check_header, install
- manga_ocr_onnx.py — MangaOcrOnnx (batch, __call__, close, _encode_cpu, _memory, _take, _take_carried), _carried_kind, post_process, available
- extract_cache.py — PageCache (get, put), open_cache, prune, file_digest, signature, enabled
- offload.py — AdapterWorker (request, alive, close), EncoderOffload (encode, status, close), cosine_rows, encoder_device, manga_encoder
- adapter_worker.py — 子行程入口 main；provider, open_session, load, run_chunks, cosine, handle
- engine.py — restart_llm, series_terms_path, read_series_terms, write_series_terms, reset_dialogue_context, _remember_lines, _context_prompt, _context_begin, _context_end, ensure_turbovec_llm_ready, llm_available, restart_llm_if_evicted, record_llm_vram, _call_turbovec_llm_raw …
- pipeline.py — run_pipeline, cancel_task
- async_stages.py — run_three_stage_pipeline, PipelineCancelled
- extractor.py — PDFLayoutExtractor (_cached_page, _extract_page_now, _text_mask_page_now), _cache_settings, ocr_encoder_status, _detector_adapter, _detector_on_adapter, _detector_leave_adapter, detector_on_adapter, prepare_extract_devices, _detector_input_size, _rect_detector, _run_comic_detector, OCR / 偵測函式
- renderer.py — preload_lama, LaMa sessions, _lama_regions, _lama_plan, _lama_inpaint_window, _lama_inpaint_crop, _lama_run, _lama_inpaint, _closed_bubble, _outlined_text_mask, 排版
- local_translator.py — LocalTranslator, get_local_translator
- text_check.py — check_and_fix, find_issues …
- document_skill.py — LocalDocumentSkill, read_corrections …
- fonts.py — list_fonts, resolve_font
- cpu_budget.py — enabled, model_gate, logical_cpus, plan, share
- hardware.py — gpu_info, gpu_available, cpu_only_forced, ort_quiet_threads, ort_threads, torch_cuda_available, torch_empty_cache
- gpu_budget.py — free_vram_mb, plan_placement
- manga_worker.py / lama_worker.py — worker_main (子程序)
- llm_filter.py — LLMTextPreprocessor (未使用)

**test/**
- helpers.py — sys.path 與假專案目錄
- test_llama_local.py — llama-server 尋找 / 指令 / 啟動
- test_engine_launch.py — engine 自動啟動假 llama-server，檢查 enable_thinking=False
- test_hosting.py — HOST/PORT、無 Docker 預設
- test_setup_llama.py — 下載腳本的 release 掃描與檔名比對
- test_mtp.py — GGUF MTP 偵測、MTP 參數、失敗改不帶 MTP
- test_vram_record.py — 顯存基準 (B29) 記錄
- test_auth.py — 區網登入
- test_bat_syntax.py — .bat 區塊內 echo 括號檢查
- test_llama_flags.py — 啟動參數都存在於下載的 llama.cpp
- gguf_fixture.py — 產生測試用小 GGUF
- test_manga_ocr_onnx.py — ONNX MangaOCR 規則、解碼、真模型
- test_no_torch.py — 沒有 torch 也能啟動並用 ONNX
- test_logging.py — INFO 等級 + data/app.log
- test_manga_gpu_fallback.py — MangaOCR GPU 失敗改 CPU
- test_gpu_budget.py — 4GB 卡上 LLM 旁邊的 GPU 分配
- test_pipeline_speed.py — stream 模式選擇、LaMa 讓出 CPU、下載檔刪除重試
- test_telea_flat_fill.py — 白底 / 黑底的字不跑 Telea、有紋理的仍然跑、遮罩外不變
- test_passthrough.py — 沒有譯文的頁：判斷、取原圖 (只限單張滿版圖片的頁)、ZIP 每頁都有
- test_cpu_budget.py — CPU 分配不超過 CPU 數、可關閉、明確設定優先、llama-server 優先權
- test_tune_api.py — 調參介面只限本機、設定生效並重新載入模型、任務進行中拒絕
- test_ocr_crop_scale.py — OCR 小圖是 2 倍解析度、框座標不變、框編輯器重新辨識也一樣
- test_bubble_guard.py — 封閉氣泡判斷 (有框氣泡 / 黑底灰白氣泡 / 描邊字 / 開放白底)、氣泡只擦字不進 LaMa、描邊字仍連白邊一起擦
- test_lama_window.py — LaMa 視窗大小 (最小 / 長方形 / 縮小 / 不超出頁面)、只改遮罩內像素、固定模型仍用 512、優化器 (需 onnx)
- test_terms_api.py — 術語檔讀寫、無效詞條、同系列共用、/api/v1/terms
- bench_devices.py — 量測腳本 (不是單元測試)：同一個模型在 CPU 和每張 DirectML 顯示卡上的速度與輸出差異，LLM 同時翻譯時再量一次；由根目錄的 `bench_devices.bat` 執行，結果寫到 `pdf_translate/data/bench/result.json`
- test_extract_cache.py — 擷取結果快取：原樣取回且每次是新的副本、內容相同檔名不同算同一本、被截斷 / 壞掉的行重新擷取、語言 / 解析度 / 解碼設定 / 程式碼一變就換快取、執行緒數與裝置不影響、失敗頁不存、資料夾滿了先刪最久沒用的、真實頁面前後一致
- test_offload.py — 內顯分擔：先比對再切換、不比 CPU 快 / 輸出不同 / 中途失敗 / 變慢都回 CPU、比對不拖住工作；真的子行程 (CPU provider)：載入、分批、錯誤、逾時被終止、行程死掉；真編碼器在子行程時辨識結果相同
- test_extract_order.py — 串流擷取照頁序交出每一頁 (1 個或多個 worker)、失敗頁不打亂順序、後面的頁不拖住前面的頁、取消後不再開始新的頁
- test_launcher.py — MangaTranslate.exe 是 64 位元視窗程式、由目前的 launcher.c 編出、模式設定和 .bat 一致、等待頁從網址取得伺服器位置；`--check` 的輸出 (只在 Windows 上跑)
- test_detector_device.py — DETECTOR_DEVICE：只在 NVIDIA 旁邊有第二張卡時用內顯、開不起來 / 執行失敗 / 佔到 NVIDIA 顯存時回 CPU、內顯上不等 OCR 的 CPU 閘
- test_translate_concurrency.py — 同時幾批翻譯：不超過上限、照頁序開始、失敗會停；前一批沒翻完時附原文；設定跟 LLAMA_SLOTS
- test_dialogue_context.py — 下一批翻譯帶上前幾句、關閉 / 換任務 / 重譯時不帶
- test_model_opt.py — 加速版模型：偵測輸入大小 / 座標換算 / 失敗退回、MangaOCR 拆開 / 帶 cache 的解碼器結果相同、ORT 不空轉、優化器 (需 onnx)
- bench_manga_ocr.py — MangaOCR fp32/int8 × beam/greedy 速度與準確度 (非 unittest)
