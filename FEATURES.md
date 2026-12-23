# 功能说明

### [Home] 流水线模式切换（stream / overlap / serial）
- 说明：用来 A/B 对比三种调度方式的速度。完成时会报告各阶段的完成时刻。
  - `stream`（默认，原有行为）：提取、翻译、重绘三段同时进行。
  - `overlap`（模式1）：提取和翻译并行；提取结束后卸载 OCR 模型（释放 RAM/VRAM），再开始重绘，重绘期间翻译继续进行。
  - `serial`（模式2）：先提取全部页 → 卸载 OCR → 翻译全部页（大上下文：多页台词合进一次 LLM 调用，默认 36 行）→ 最后重绘全部页。
- 涉及文件/模块：
  - `pdf_translate/main.py`：`translation_worker` 中的 `translate_pages / run_serial / unload_ocr_models / stage_times`；上传接口新增 `pipeline_mode`、`context_chunk_size` 参数。
  - `pdf_translate/core/async_stages.py`：新增 `hold_render_until_source_done`、`on_source_done` 参数。
  - `pdf_translate/core/engine.py`：`translate_batch(context_chunk_size=)`、`_batch_max_tokens`、`_batch_timeout`，失败的大批次会自动对半拆分重试。
  - `pdf_translate/templates/index.html`：新增"流水线模式"下拉框，完成时在控制台打印各阶段时刻。
- 实现要点：
  - `overlap` 模式下，翻译结果队列不限长，这样翻译不会被还没启动的重绘卡住。
  - `serial` 模式按整页分组，每组不超过 `context_chunk_size` 行。
  - 大批次失败时（例如超出服务器上下文长度）会拆成两半重试，最小拆到 12 行，然后才走单句 / Google fallback，避免整批降级。
  - 输出预算随批次大小增长：`max_tokens` = 64×行数+256（范围 2048-4096），超时 = max(18s, 1.2×行数+10s)。
  - 卸载 OCR 之后，下一个任务需要重新加载模型（首页会慢一些）。
- 相关测试：
  - `tests/test_async_stages.py`：overlap 相关 2 个用例。
  - `tests/test_context_batch.py`：4 个用例。
  - stub 版依赖跑 `main.translation_worker`，三种模式的事件顺序都符合设计，取消也正常。
  - 真实速度对比：`scratch/bench_modes.py`（需在 Windows 上跑）。
- 实测（2026-09-28，第5巻 1-10 页，RTX 3050 4GB + 12 线程）：serial 109.2s / stream 129.7s。两者都已修复 B13，翻译 0 失败；serial 只用 1 次 LLM 调用翻完 26 句。
- 默认模式：serial（`DEFAULT_PIPELINE_MODE`，可用环境变量 `PIPELINE_MODE` 覆盖；前端下拉框默认选中 serial）。
- 状态：Done

### [全局] 提取模型按剩余显存自动上 GPU
- 说明：每个任务开始时探测剩余显存（LLM 已占用的部分不算在内）。放得下的提取模型放到 GPU，放不下的留在 CPU。运行中遇到 GPU OOM / 设备错误时，该模型自动降级到 CPU 并重试当前这一步。
- 涉及文件/模块：
  - `pdf_translate/core/gpu_budget.py`（新增）：显存探测 + 分配计划。
  - `pdf_translate/core/extractor.py`：`prepare_extract_devices`、`_device_for`、`_demote_to_cpu`；三个模型的 getter 按分配结果选择设备。
  - `main.py`：每个任务开始时调用；完成信息里带 `extract_devices`，前端控制台会显示。
  - `scratch/gpu_diag.py`：环境诊断脚本。
- 实现要点：
  - 显存探测顺序：`torch.cuda.mem_get_info` → `nvidia-smi` → Windows WMI GPU 计数器。用 WMI 类名而不是 Get-Counter 路径，是因为后者在中文 Windows 上会被本地化。
  - 显存估算：CTD 700MB、MangaOCR 900MB、PaddleOCR 300MB，按这个顺序优先分配。预留 `EXTRACT_VRAM_RESERVE_MB`（默认 400MB）给 LLM 的 KV cache 增长和桌面使用。
  - 已经在 GPU 上的模型有迟滞：剩余显存 ≥ 预留的一半就继续留在 GPU，避免每个任务来回切换。
  - 后端：ORT 模型用 CUDA EP 或 DirectML EP；MangaOCR 需要 CUDA 版 PyTorch，CPU 版 torch 下永远留在 CPU。
  - 环境变量 `EXTRACT_DEVICE=auto|cpu|gpu` 可手动覆盖。
  - 自动校准：模型第一次上 GPU 时，测量「加载 + 首次推理」前后的剩余显存差 ×1.2，写入 `data/gpu_model_vram.json`（本机专用，已加入 gitignore）。之后的任务按实测值分配，不再用估算值。
  - 行为变化：以前只要装了 DirectML，CTD 就一律上 GPU。现在如果探测不到剩余显存，会留在 CPU（保守默认）。
- 相关测试：`tests/test_gpu_budget.py`（13 个用例），已加入 pre-commit。
- 状态：Done（待用户在 Windows 上跑 `scratch/gpu_diag.py` 确认探测方式）

### [全局] 重绘并行 + 重绘耗时分解
- 说明：serial 模式下重绘不再一页一页串行跑，同时开 `RENDER_CONCURRENCY` 页（默认 3）。LaMa 允许 `LAMA_PARALLEL` 个 crop 同时推理（逻辑核数 ≥8 时默认 2，否则 1），每个推理用 `LAMA_THREADS` 线程（默认 逻辑核数/2/LAMA_PARALLEL，至少 2）。完成时报告 `render_breakdown`：rasterize / masks / telea / lama_page / lama_run / lama_wait / draw_save / page_total 各自的调用次数和秒数。
- 涉及文件/模块：`core/renderer.py`（`_LAMA_RUN_SEM`、`_rstat`、`get_render_stats`）、`main.py`（`run_serial` 并发重绘、`render_breakdown`）、`scratch/bench_modes.py`。
- 实现要点：ORT 的 `InferenceSession.run` 本身线程安全，原来的全局锁换成了 BoundedSemaphore。背景：用户实测 serial 模式重绘 106s（10 页）是瓶颈。在 VM（2 核）上 4 个 crop 的测试：LAMA_PARALLEL 1 → 28.2s，2 → 19.8s。
- 相关测试：`tests/test_render_async.py` 新增 2 个用例（耗时分解、多页 CPU 阶段确实重叠）。
- 状态：Done，默认关闭（实测：OCR 11.3s→2.2s，但每个任务启动子进程的开销让提取 19.6s→28.8s、全程 42.8s→54.1s；MANGA_OCR_GPU_WORKER=1 开启）

### [实验] LaMa 用 DirectML 跑 GPU —— 不可行
- 结果（2026-09-28，RTX 3050 Laptop，已停 LLM）：DML session 能创建，但第一次推理时，FFC 的 `FourierUnit ... Transpose_56` 节点报 `887A0005 The GPU device instance has been suspended`（GPU 设备被挂起）。这与 renderer 里"LaMa 在 CPU 上跑以保证 FFC DFT 稳定"的原注释一致。
- 处理：生产代码保持 LaMa 只走 CPU（原本就如此，没有改动）。测试脚本 `scratch/lama_gpu_test.py` 保留，以后换 CUDA EP 时可以复用。

### [实验] LaMa 用 CUDA EP（onnxruntime-gpu）跑 GPU —— 不可行
- 结果（2026-09-28，RTX 3050 Laptop 4GB，已停 LLM，隔离环境 `.venv-cuda`）：
  - 默认图优化下，session 创建直接失败：`DFT ... one-sided DFT requires real input`。
  - 改成 `ORT_DISABLE_ALL` 后能创建 session，但第 1 块区域的预热就花了 280.8 秒（CPU 每块约 6-8 秒）。预热期间显存一路涨到 3955MB（显存满了），GPU 使用率只有 10-44%，之后单块推理也超过 20 秒。
- 结论：这个 LaMa ONNX 导出在 4GB 显卡的 CUDA 上跑，比 CPU 慢 30 倍以上，放弃。生产代码不受影响（LaMa 一直都在 CPU 上）。
- 可以清理：`.venv-cuda\` 文件夹（约 2GB，已加入 gitignore）可以手动删掉。

### [实验] LaMa 多区域拼图（一次调用处理多块）—— 暂不采用
- 背景：`lama.onnx` 输入固定为 512x512，没办法用更小的推理尺寸；唯一能减少调用次数的办法是把多块小区域拼进同一张 512 的图里。
- 结果（用户实测，第5巻 1-20 页，在 B15 修复之前）：LaMa 调用从 20 次减到 16 次，耗时从 143.9s 降到 117.9s（快 1.22 倍）。但拼图结果和原方式的差异较大：mask 内 PSNR 在 10.8-31.8 dB 之间，12 页里有 9 页低于 25 dB。原因是 FFC 的感受野覆盖整张图，同一张图里的其他小块会影响补出来的内容。
- 结论：只省下约 18% 的 LaMa 时间（10 页约 10s），画质却变得不可预测，所以不采用。脚本保留在 `scratch/lama_pack_test.py`。
- B14 + B15 修复后的实测（第5巻 1-10 页，serial 模式）：总耗时 109.2s（与之前持平）；LaMa 调用 14 → 12 次，CPU 计算时间 115s → 101s；提取阶段 28.1s → 35.6s，属于测量波动或模型冷启动；消字质量明显改善。

### [全局] stream / overlap 模式按行数攒批翻译
- 说明：stream / overlap 模式原来每提取完一页就单独翻译一页（每批最多 12 行，上下文很小）。现在先把提取好的页攒起来，累计到 `translate_batch_lines` 行（默认 36，和 serial 的每批行数一致）或者提取全部结束时，才一次性翻译这些页。LLM 能看到跨页的对话，调用次数也更少。
- 涉及文件/模块：`core/async_stages.py`（`translate_batch` / `batch_lines` / `page_lines` 参数、`batched_translator`）、`main.py`（`DEFAULT_STREAM_BATCH_LINES`，环境变量 `TRANSLATE_BATCH_LINES`，上传参数 `translate_batch_lines`；设为 0 就回到原来每页翻译一次）、`scratch/bench_modes.py --batch-lines`。
- 实现要点：只攒整页，不把一页拆到两批里。已有缓存的页照常跳过。出错时仍然走 abort，不会死锁。代价是重绘要等第一批（约 36 行，大约 4-8 页）翻译完才能开始。
- 相关测试：`tests/test_async_stages.py` 新增 2 个用例（按行数分批、跳过缓存页并正确传出错误）。用 stub 依赖跑 main：每页 10 行、阈值 36 时，stream 和 overlap 都是每 4 页翻译一次（t1234 / t5678），serial 不受影响。
- 状态：Done（待实测）

### [全局] 汉化组风格：译文用词语气 + 字体字号
- 说明：让输出更像普通的中文汉化版日漫。
- 用词语气（`core/engine.py`）：日语批量翻译改用 `MANGA_SYSTEM_PROMPT`，定位是汉化组翻译兼嵌字编辑。要求口语化短句、长度接近原文；用中文语气词体现 ね/よ/な/ぞ；称谓本土化；拟声词译成中文象声词；附 4 条示例。`_manga_punct()` 统一标点：不用句号，省略号统一为"……"，"!?"→"！？"，"~"→"～"，句尾不留逗号。省略号在 `_clean_output` 最前面就转换，避免后面"去掉句尾点号"的步骤把它删掉。
- 字体（`core/renderer.py`）：优先使用常规字重，不再默认用微软雅黑粗体（msyhbd），粗体只作为最后的备选。可以用环境变量 `MANGA_FONT=<路径>` 指定字体，或把 .ttf/.otf/.ttc 放进 `pdf_translate/fonts/`（例如汉仪中圆、方正准圆、思源黑体 Medium），会优先使用。
- 字号：`_estimate_glyph_px()` 用 CTD 的文字分割估算原文字号（竖排取列宽中位数，横排取行高中位数，忽略振假名这类细条），译文字号上限 = 1.05 × 原文字号，不再把气泡塞满大字。
- 描边：干净气泡里不再给字加白边（以前加了会显得很粗）；画面、网点上的字保留细描边（fs/14），保证看得清。
- `RENDER_CACHE_VERSION` 已更新，旧的页面缓存不会被复用。
- 相关测试：`tests/test_manga_style.py`（5 个用例），已加入 pre-commit。示意图：`scratch/style_p11.jpg`（原图 | 新排版；图中译文是随便放的示例句）。
- 状态：Done，默认关闭（实测：OCR 11.3s→2.2s，但每个任务启动子进程的开销让提取 19.6s→28.8s、全程 42.8s→54.1s；MANGA_OCR_GPU_WORKER=1 开启）

### [全局] 三种模式实测对比（2026-09-28，第5巻 1-10 页，B14-B17 与攒批翻译之后）
| 模式 | 总耗时 | 提取完成 | 翻译完成 | 说明 |
|---|---|---|---|---|
| serial | **95.5s** | 26.8s | 37.8s | 重绘时同时处理 3 页 |
| overlap | 131.9s | 25.6s | 37.5s | 重绘只能一页一页来 |
| stream | 153.9s | 33.8s | 45.1s | 提取时和 LLM 抢资源；重绘一页一页来 |
- 三种模式都只调用了 1 次 LLM（26 句不到攒批阈值 36 行，所以一次翻完），0 失败。
- 差距主要在重绘：stream 和 overlap 的重绘 worker 只有一个。所以 `run_three_stage_pipeline` 新增了 `render_concurrency`，main 对所有模式都传 `RENDER_CONCURRENCY`（默认 3）。预计 overlap 能接近 serial。
- 默认模式保持 serial。

### [全局] 默认模式改为 auto（按页数自动选择）
- 实测（2026-09-28，第5巻 1-50 页，用户机器）：
  - overlap 472.1s：提取 331.0s（LLM 同时在跑，所以提取慢一些），翻译在提取结束后 15s 就完成，重绘 138s。
  - serial 566.5s：提取 281.0s，之后翻译 147s，重绘 136s。跑 serial 时用户同时在用 Claude 改代码，结果可能偏慢。
  - 结论：页数一多，翻译时间（约 145s LLM）就值得藏到提取后面同时进行；只有 10 页时翻译约 10s，没什么可藏的，serial 更快（95.5s）。两种模式的重绘时间现在基本一样（渲染并发已修）。
- 改动：`PIPELINE_MODES` 加入 `auto`，`resolve_pipeline_mode()`：少于 `AUTO_OVERLAP_MIN_PAGES`（默认 20，可用环境变量调整）页用 serial，否则用 overlap。默认 `PIPELINE_MODE=auto`，前端下拉框默认选中"自动"。完成信息里会显示成类似 `auto->overlap`。
- 相关测试：`tests/test_low_bugs.py::test_auto_mode_*`。用 stub 依赖跑：8 页 → serial 流程；把阈值设为 5 → overlap 流程。

### [全局] MangaOCR 批量识别（每页几次 generate，代替每个框一次）
- 说明：50 页里提取约占总时间的 70%，其中 MangaOCR 在 CPU 上每个文本框约 1 秒。现在同一页的所有框先裁好图，按 `MANGA_OCR_BATCH`（默认 8）一批，堆叠后调一次 `model.generate()`。每个框仍然是单独识别的（只是一起送进模型），结果按框存进 `manga_cache`，后续的 OCR 链、写入块、重绘都用原来的框和位置（用户要求：重绘要回到原本的位置）。
- 涉及文件/模块：`core/extractor.py`（`_manga_ocr_batch`、`_extract_single_page` 里的 2b 步骤）、`scratch/mangaocr_batch_test.py`（在真实裁图上对比逐个识别和批量识别的耗时，以及文字是否一致）。
- 实现要点：批量识别失败时自动退回逐个识别；某个框结果为空时照常走 PaddleOCR / EasyOCR fallback。ONNX 方案（`manga_ocr_encoder.onnx`）只导出了 encoder，在 VM 上加载 345MB 的外部数据文件就超时了，这次先不做。
- 相关测试：`tests/test_manga_batch.py`（2 个用例），已加入 pre-commit。
- 状态：Done（待用户用脚本实测加速倍数）

### [Extract] 提取耗时分解 (extract breakdown)
- 说明：统计每页提取各阶段耗时，找出真正瓶颈；MangaOCR batch 默认改为 16（实测 0.35→0.22s/crop，文本一致 13/13）。
- 涉及文件/模块：core/extractor.py（_xstat / reset_extract_stats / get_extract_stats）、main.py（metrics.extract_breakdown、SSE complete）、scratch/bench_modes.py。
- 实现要点：阶段 rasterize / load_detector / detect / load_ocr_models / manga_ocr_batch / ocr_per_box / page_total；线程安全累加。
- 相关测试：tests/test_extract_stats.py
- 状态：Done

### [Render] LaMa CPU 并行布局 3×4
- 说明：LaMa 默认改为 3 个并发 × 4 线程（12 逻辑核），实测 3.78→2.22s/crop（x1.70），输出一致；图优化级别无收益，保留 ORT_DISABLE_ALL。
- 涉及文件/模块：core/renderer.py `_default_lama_layout`；scratch/lama_speed_test.py（新增 4×3、6×2 组合）
- 实现要点：用满全部逻辑核；环境变量 LAMA_PARALLEL / LAMA_THREADS 仍可覆盖；serial 模式重绘页并发跟随 LAMA_PARALLEL。
- 相关测试：tests/test_lama_layout.py
- 状态：Done

### [Extract] OCR 模型按需常驻（OCR_UNLOAD）
- 说明：提取结束只释放占 VRAM 的模型；CPU 模型在可用 RAM ≥ 3000MB 时常驻，下一次任务省掉约 23s 冷加载。
- 涉及文件/模块：core/extractor.py `_models_to_unload` / `unload_models`；main.py 日志；requirements.txt 增加 psutil
- 实现要点：OCR_UNLOAD=auto（默认）/always（旧行为）/never；OCR_KEEP_MIN_FREE_MB 调阈值；无 psutil 时退回全部释放。
- 相关测试：tests/test_ocr_unload.py
- 状态：Done

### [Render] 同页 LaMa 区域并行
- 说明：一页有多个 LaMa 区域时并发执行（全局仍受 LAMA_PARALLEL 限制），避免"最后一页 3 个区域串行、其他核空闲"的长尾。
- 涉及文件/模块：core/renderer.py `_lama_inpaint`
- 实现要点：每个窗口用原图像素作输入（窗口内的遮罩像素本来就全部重绘），按原顺序回写；结果与串行一致。
- 相关测试：tests/test_lama_parallel_regions.py
- 状态：Done

### [Render] LaMa 预加载
- 说明：提取结束（serial：翻译进行时 CPU 空闲）就在后台加载 LaMa；重绘开始前等待加载完成，避免冷加载卡住其他页的 masks（冷启动时 masks 10 页 23–33s，热启动 0.5s）。
- 涉及文件/模块：core/renderer.py `preload_lama`、`lama_load` 计时；main.py `start_lama_preload`
- 实现要点：只加载一次（共享 future）；render_page 先 await；stream 模式在首个渲染页触发。
- 相关测试：tests/test_lama_preload.py
- 状态：Done

### [Startup] 启动预加载覆盖首个任务实际用到的模型
- 说明：启动时后台依次加载 GPU 布局、CTD、MangaOCR（含一次热身）、PaddleOCR、LaMa；EasyOCR 只是 fallback，改为按需加载。首个任务不再付 ~23s OCR + ~12s LaMa 冷加载。
- 涉及文件/模块：main.py `preload_all_models`
- 实现要点：每步单独 try/计时日志；ORT 建 session 时持有 GIL，放在启动期不会卡住任务（冷启动时翻译阶段被 LaMa 加载拖长 11s 的现象由此消除）。
- 相关测试：tests/test_lama_preload.py `test_startup_preloader_covers_primary_models`
- 状态：Done

### [Render] 气泡检测 + 字号尽量放大（B25）
- 说明：检测文字所在的对话气泡，在气泡内部可用范围里让译文尽量大且不超出；没有闭合气泡（字写在画上、开放白底）则跳过，沿用原字号逻辑。
- 涉及文件/模块：core/renderer.py `_bubble_rects`、`_layout_translations`
- 实现要点：去字后的文字框 ≥85% 为白（≥225）→ 取其所在白色连通区；区域碰到搜索窗口边界或面积 >40 倍文字框 → 视为开放区域跳过；填洞后按气泡尺寸 7% 内缩；以文字中心为轴生成 8 种高度的最大内接矩形（避开同页其他块），逐个试 `_best_font`，取字号最大者；气泡内字号上限 72px；仍保留与已排文字重叠时缩小的保护。单次检测约 60ms。
- 相关测试：tests/test_bubble_fit.py
- 状态：Done

### [Extract/Render] GPU：MangaOCR fp16 + LaMa torch CUDA（可选）
- 说明：实测（scratch/gpu_ocr_lama_check.py，RTX 3050 4GB，LLM 开着 3121MB）：MangaOCR CUDA fp16 x10–11、文字 9/9 一致，+~800MB 显存；LaMa big-lama torch CUDA 0.4s/窗口 vs ONNX CPU 6–7s（x15–17），+~600MB 显存；两者都能挨着 LLM 放下（分阶段使用，不同时）
- 涉及文件/模块：core/extractor.py（GPU 上自动 fp16，MANGA_OCR_FP16=0 关闭；输入按模型 dtype 转换）；core/gpu_budget.py（manga_ocr 预估 600MB）；core/renderer.py（`_TorchLamaSession`，LAMA_BACKEND=torch 启用，默认 onnx；找不到 CUDA / big-lama.pt 自动回退 ONNX）
- 实现要点：需要主程序的 Python 装 CUDA 版 PyTorch（目前是 +cpu）；big-lama.pt 默认从 ~/.cache/torch/hub/checkpoints 读取（simple-lama 下载的位置），或 LAMA_TORCH_PATH；torch LaMa 输出与 lama.onnx 不同（PSNR 中位 20.8 dB），需看对比图后再启用
- 相关测试：tests/test_lama_backend.py、tests/test_manga_batch.py
- 状态：Done（对比图确认画质相当或更干净 → LAMA_BACKEND 默认 auto：有 CUDA 版 PyTorch + big-lama.pt 就用 GPU，否则 ONNX CPU）

### [Extract] MangaOCR 在 GPU 子进程里跑（serial 提取阶段，B30）
- 说明：serial 模式提取开始时启动 core/manga_worker.py（CUDA fp16），提取结束（unload_models）立即结束子进程，显存全部释放后再翻译；主进程不建 CUDA 上下文（见 B29）。启动不阻塞：子进程加载时 CTD 先处理前几页，第一次 OCR 时才等待就绪
- 涉及文件/模块：core/manga_worker.py、core/extractor.py（`_MangaGpuProxy`、start/stop_manga_gpu_worker、`_manga_gpu_worker`）、main.py（run_serial）
- 实现要点：接口与 MangaOcr 一致（batch / __call__），`_manga_ocr_batch` 直接转发；子进程启动失败或超时 → 本任务回退 CPU MangaOCR；MANGA_OCR_GPU_WORKER=0 关闭；overlap/stream 模式不启用（提取与翻译同时进行，会和 LLM 抢显存）
- 相关测试：tests/test_manga_gpu_worker.py
- 状态：Done，默认关闭（实测：OCR 11.3s→2.2s，但每个任务启动子进程的开销让提取 19.6s→28.8s、全程 42.8s→54.1s；MANGA_OCR_GPU_WORKER=1 开启）

### [Render] 不用 torch 时 LaMa 改用 lama_fp32.onnx（CPU x1.83）
- 说明：scratch/lama_matrix.py 一次测完 3 个 ONNX 模型 × CPU/DirectML/CUDA × 线程/优化参数 + torch fp32/fp16（8 个窗口）：lama.onnx CPU 5.19 s/窗口 → lama_fp32.onnx 2.84 s/窗口（与 big-lama.pt 同一权重，PSNR 相同）；DirectML 全部失败；ONNX CUDA 0.29 s/窗口但 +1109MB 显存（4GB 卡挨着 LLM 放不下）；torch fp16 输出损坏（4.8 dB）→ GPU 继续用 torch fp32 子进程（+669MB）
- 涉及文件/模块：core/renderer.py（`_lama_onnx_path`、`_OnnxLamaSession`、`_get_lama_session`；RENDER_CACHE_VERSION 更新）
- 实现要点：优先 lama_fp32.onnx，没有则 lama.onnx；LAMA_ONNX_MODEL=lama-manga.onnx 可切换漫画训练版；包装层把 l_image_/l_mask_ 映射到模型实际输入名（image/mask），0..1 输出自动 ×255
- 相关测试：tests/test_lama_backend.py（名称映射 + 缩放、模型选择与 env 覆盖）
- 状态：Done

### [Pipeline] GPU LaMa 时 auto 改为 overlap：提取与翻译同时进行，重绘在翻译完成后
- 说明：用户实测「提取和翻译一起」比 serial 快。提取在 CPU，不占显存，可以和 LLM 翻译同时跑；只有 GPU LaMa 不能和正在翻译的 LLM 共用 4GB 显存（B28），所以重绘等全部翻译完成后才开始
- 涉及文件/模块：core/async_stages.py（`hold_render_until_translate_done`）、main.py（`resolve_pipeline_mode` → AUTO_GPU_MODE，overlap 开始前检查 LLM 是否被挤出显存并重启）
- 实现要点：hold 时已翻译队列不限长度，翻译不会被还没开始的重绘卡住；翻译出错时重绘不会死等；AUTO_GPU_MODE=serial 恢复旧行为；CPU LaMa 时 auto 规则不变（<20 页 serial，≥20 页 overlap）；手动选 overlap 且 LaMa 在 GPU 时同样等翻译完成再重绘
- 相关测试：tests/test_async_stages.py（重绘在所有翻译之后、翻译与提取重叠、出错不死锁）、tests/test_low_bugs.py（GPU 时 auto → overlap）
- 状态：Done。实测第5巻（scratch/bench_modes.py）：1-10 页 overlap 46.3s / serial 46.9s（只有 24 句 < 一批 36 句，翻译只能等提取完才开始）；1-30 页 overlap 173.2s / serial 244.3s（x1.41，约 90s 翻译藏进 128s 提取里，提取结束后只多等 15.5s）

### [Extract] MangaOCR CPU 参数矩阵（结论：维持现状，不改）
- 说明：scratch/mocr_matrix.py 一次测完（第5巻 1-30 页真实框，取 96 个，6 线程）：现行 torch batch16 = 0.302 s/框；batch 8 / 32 = 0.286 / 0.316；线程 4 / 8 = 0.383 / 0.351（6 最好）；ONNX encoder（导出固定 batch=1）+ torch decoder = 0.313；int8 decoder 0.278 但文字只 83/96 相同（「６月」→「８月」）→ 否决；两批同时跑 0.287
- 实现要点：所有方案差距 ±5%（测量噪声内），不值得改；encoder 占 62%（0.186 s/框），固定 224×224 输入，无法缩小。流水线里实际约 0.5 s/框，比单独测慢 1.65 倍，原因是和 CTD 同时抢 CPU（总 CPU 工作量不变，并行帮不上）
- 相关测试：无（未改代码）
- 状态：Done（测量完成，保持 batch 16 / 默认线程）

### [Extract] MangaOCR GPU 子进程用于 overlap 模式（>20 页自动开启）
- 说明：串行 30 页实测 MANGA_OCR_GPU_WORKER=1：OCR 101.5s → 16.0s，提取 118s → 61.5s，LLM 未被挤出（翻译 81s 与之前相同），全程 175.9s（与 overlap CPU 版 173.2s 持平）。overlap 模式也启动它：提取 GPU OCR + 同时翻译，预期 30 页约 130-140s
- 涉及文件/模块：main.py（overlap 分支在流水线前调用 start_manga_gpu_worker；提取结束 unload_ocr_models → stop_manga_gpu_worker）
- 实现要点：默认 auto = 超过 20 页（MANGA_OCR_GPU_MIN_PAGES）才启用，短任务子进程启动开销不划算；MANGA_OCR_GPU_WORKER=1/0 强制开/关；GPU 不可用或子进程启动失败自动回退 CPU
- 实测（第5巻 1-30 页 overlap，修复 B33 后）：173.2s → 144.5s（x1.2），提取 129.9s → 55.5s，翻译 87s 与之前相同（GPU OCR 和 LLM 同时推理没有互相拖慢），LLM 未被挤出；瓶颈转为翻译（translate_done 118.5s）
- 相关测试：tests/test_manga_gpu_worker.py（`test_overlap_starts_worker_and_unload_stops_it`、页数门槛）
- 状态：Done

### [Translate] 专有名词库按漫画分开（通用于不同漫画）
- 说明：删除全局 proper_nouns.json / proper_nouns_auto.json 和 local_translator 里写死的《図書館の大魔術師》人名表；每部漫画一个独立词库，名字不会串到别的漫画
- 涉及文件/模块：core/engine.py（`series_key_from_filename`、`set_active_series`、`_save_auto_terms`）、core/local_translator.py（改用当前漫画的词库）、main.py（每个任务开始时切换词库；上传接口可选 `series` 字段覆盖）、data/terms/
- 实现要点：
  - 系列名 = PDF 文件名去掉卷号/话数/括号标签/末尾数字（「図書館の大魔術師 第5巻」→「図書館の大魔術師」，「One_Piece_Vol.12」→「One Piece」），所以同一系列各卷共用；文件名不分大小写
  - data/terms/<系列>.json = 人工词库（第一次翻译时自动建空文件 `{}`，可手动填「原文: 译名」）；data/terms/<系列>.auto.json = 旧版 LLM 自动发现的词条（只做提示，不强制替换，gitignored；自动发现已于 2026-12-23 删除，已有文件照旧读取）
  - 原有 295 条 + local_translator 的 13 条英文名已迁移到 data/terms/図書館の大魔術師.json（共 308 条），自动词条迁到 .auto.json
  - glossary.json（通用 IT/AI 术语）保持全局
  - 任务是一个接一个执行的，所以切换全局词库是安全的
- 相关测试：tests/test_terms.py（系列名解析、不同漫画互不影响、自动词条只写入当前漫画、local_translator 不再有写死的名字）
- 状态：Done

### 任务结束后自动清理缓存与输出文件（static / cache / uploads / 临时渲染目录）
- 说明：不再在磁盘上累积文件。页缓存 data/cache/<pdf-hash>/ 和临时渲染目录 pdf_render_* 在任务结束时（成功、失败或取消）删除；static/ 里的输出文件（PDF / ZIP / DOC / JSON）下载一次后立即删除，没下载的在下一个任务开始时删除；如果下载后突然关机或服务崩溃，下次启动时清空 static/、data/cache/、data/uploads/ 和残留的 pdf_render_* 目录
- 涉及文件/模块：main.py（`clear_dir_contents`、`clear_leftovers`（startup 调用）、worker `finally`、下载接口 `BackgroundTask(_remove_quietly)`）、templates/index.html（`oneShotDownload`：按钮点一次后变灰，因为文件已被删除）
- 实现要点：
  - 取代 B10 的「static 保留最新 20 个文件」策略；之前任务的下载链接不再保留
  - 页缓存只在任务内有效，同一 PDF 再次翻译会重新翻译所有页（用户确认）
  - 下载接口因为会删除文件，新增路径校验：只允许 STATIC_DIR 下一层的普通文件，拒绝 `..\xxx`、`..`、`.gitkeep`（返回 400）
  - .gitkeep 占位文件保留
- 相关测试：tests/test_low_bugs.py（`test_clear_dir_contents_removes_files_and_dirs_but_keeps_gitkeep`、`test_cleanup_wiring`、`test_download_rejects_path_escape`）；TestClient 实测：第一次下载 200 且文件被删，第二次 404，`..%5Cmain.py` 400
- 状态：Done

### [Home] Excel 校对台本 + 校对回填（取代 Word / 隐藏 JSON 与调节面板）
- 说明：翻译完成后提供「Excel 校对台本 (.xlsx)」（取代 Word .doc）。用户在 Excel 里修改「译文」一栏，再在页面切换到「✏️ 校对回填」，上传同一个 PDF + 改好的 Excel，系统不调用 LLM，直接把修改后的译文重新消字、排版进 PDF。页面上隐藏了「实时重绘调优」面板和 JSON 下载按钮（固定使用默认参数）；选择 PDF 时不再自动打开调节面板或跑预览
- 涉及文件/模块：core/document_skill.py（`generate_bilingual_xlsx`、`read_corrections`、`match_corrections`）、main.py（上传接口可选 `corrections` 字段、`_load_corrections`、worker 回填分支）、templates/index.html（模式切换、Excel 上传区、按钮改名）、requirements.txt（openpyxl>=3.1）
- 实现要点：
  - 「台本」工作表：页码 / 气泡 / 原文 / 译文（可修改）+ 隐藏的 bbox 四栏；隐藏的 meta 工作表：PDF 的 MD5、源语言、重绘参数
  - 回填时重新提取气泡，按「同页 + bbox IoU ≥ 0.5」匹配 Excel 行（id 只用于平局），所以 id 有变化也能对上；没匹配到的气泡保持原图
  - 校验：只接受 .xlsx、≤20MB、必须有「台本」和 meta 工作表且表头未改；PDF 的 MD5 必须与台本一致，否则返回 400 并提示「PDF 与 Excel 台本不匹配」；上传的 xlsx 解析后立即删除
  - 回填强制使用串行模式，页码与参数沿用台本里记录的值；跳过 LLM 启动和重启
  - 译文单元格强制为文本类型，以「=」开头的译文不会变成公式
  - main.py 不再写页缓存（每个任务结束都会删除，不可能被复用）；这也修复了真实测试里缓存目录缺失导致任务失败的问题
- 相关测试：tests/test_excel_reinsert.py（导出→修改→读回、公式安全、id 变化 / bbox 偏移匹配、坏文件和外来文件拒绝、PDF 不匹配 400 且不留文件），已接入 test_pre_commit；真实测试：第5巻 第10页 5 个气泡，Excel 回填 5/5 匹配，45.9s 完成，未启动 LLM
- 状态：Done

### [Home] 移除「LLM 推理监控与性能看板」
- 说明：右侧卡片不再显示标题与三个指标（翻译吞吐速率 Tokens/Sec、投机草稿接受率、首字捕捉延迟）；下方 SSE 控制台保留
- 涉及文件/模块：templates/index.html（删除看板 HTML、`.metrics-grid`/`.metric-*` CSS、`metricSpeed/Rate/Time` 相关 JS）
- 实现要点：后端 SSE 仍可能携带 `data.metrics`，前端直接忽略，无需改后端
- 相关测试：tests/test_low_bugs.py `test_llm_metrics_board_removed_from_page`
- 状态：Done

### OCR 结束后显存够就让 GPU LaMa 与翻译同时重绘（overlap 模式）
- 说明：LLM（llama-server）启动时按固定 -c 分配 KV cache，提示缓存在主机内存（--cache-ram），翻译过程中显存不增长。以前 overlap + GPU LaMa 一律等全部翻译结束才重绘（B28）；现在 OCR 模型卸载后测一次空闲显存，够就立刻开始重绘，边翻译边重绘
- 涉及文件/模块：core/async_stages.py（`hold_render_until_translate_done` 可传函数，OCR 卸载后在线程里调用一次，返回 False 即放行重绘）、core/gpu_budget.py（`lama_fits_beside_llm()`）、main.py（`hold_gpu_render`）
- 实现要点：
  - 空闲显存用 nvidia-smi 连续取样直到稳定（MangaOCR GPU 子进程刚退出时数字会变），需要 LaMa 子进程 700MB（B29 实测整个子进程 ~670MB）+ 余量 100MB；本机 LLM 驻留时空闲 822MB → 可以
  - 测不到显存 → 保守等待翻译结束
  - 环境变量：`LAMA_WITH_LLM`=auto（默认）/0（总是等）/1（不检查直接放行）；`LAMA_GPU_CHILD_MB`、`LAMA_WITH_LLM_MARGIN_MB` 可调
  - 决定结果写入 stage_times.lama_with_llm 与 total_metrics.lama_with_llm，便于对比
- 风险：若 WDDM 仍把 LLM 显存挤到共享内存，overlap 中途不能重启 LLM，剩余翻译会变慢；需实测确认（见待确认问题）
- 相关测试：tests/test_async_stages.py（放行时重绘早于最后一批翻译 / 返回 True 仍等待 / 检查函数出错会抛出）、tests/test_gpu_budget.py `test_lama_beside_llm_decision`
- 状态：Done（待实测 A/B）

### Excel 回填：未匹配的行在完成信息里提示
- 说明：回填不依赖服务器记录，只用上传的 PDF + Excel（隐藏列 E–H 存气泡坐标，meta 表存 PDF md5 与重绘参数）。重新检测后坐标重叠度 < 0.5 的行以前会被悄悄跳过，现在完成信息与控制台显示「N 行校对译文未匹配到气泡（该气泡保留原文）: 第 X 页 n 行」，日志记录行号
- 涉及文件/模块：core/document_skill.py（`match_corrections(..., unmatched)`、`build_unmatched_warning`）、main.py（按页统计，与提取失败提示合并到 warning）
- 实现要点：译文清空的行不算未匹配；与提取失败提示用「；」合并，前端沿用现有 `data.warning` 显示
- 相关测试：tests/test_excel_reinsert.py `test_unmatched_rows_are_reported`
- 状态：Done

### Excel 回填跳过 OCR 与翻译，只跑文字遮罩检测
- 说明：回填时气泡直接取自 Excel（隐藏列 E–H 的坐标、C 列原文、D 列译文），不再跑 MangaOCR / PaddleOCR，也不调用 LLM；每页只栅格化并跑 comic-text-detector 生成文字像素遮罩，擦除效果和正常翻译一样（振假名、描边、抗锯齿边缘，B15）
- 涉及文件/模块：core/extractor.py（`extract_layout_stream(mask_only=True)` → `_text_mask_single_page`）、core/document_skill.py（`blocks_from_corrections`，`read_corrections` 行里多了 `raw`）、main.py（回填时用 Excel 的行作为 blocks，不启动 MangaOCR GPU 子进程）
- 实现要点：坐标与 Excel 完全一致，bbox 匹配 IoU=1；没有坐标的行放不进页面，按「未匹配」提示
- 实测：第１巻 p1-3 回填 10.1s（遮罩 3.0s，翻译 0s，重绘 7.1s），第 1 页译文正确写入
- 相关测试：tests/test_excel_reinsert.py `test_reinsert_skips_ocr_and_uses_excel_positions`、`test_mask_only_page_has_mask_and_no_ocr`
- 状态：Done

### [Translate] 译文语言检查（假名 / 外文字母 / 多余符号）
- 说明：LLM 那一步只要求回复里「至少有一个汉字」，所以译文仍可能夹带日文假名、韩文、西里尔字母、原文没有的英文单词，或 ※ ◆ * # 之类的装饰符号。翻译完成后（渲染前）逐行检查，问题行自动修复，完成信息里列出改过的行
- 涉及文件/模块：core/text_check.py（检查 / 清理 / 重译流程 / 提示文字）、core/engine.py（`translate_batch(..., extra_hint=)`）、main.py（`apply_language_check`、`translate_pages` 里调用、完成信息合并）
- 实现要点：
  - 硬问题（假名、韩文、其他文字、不在原文里的英文单词）→ 只把问题行重新发给 LLM（提示里点名非法字符，温度 0.2→0.4），最多重译 2 次；仍不合格才删掉非法字符；删完没有汉字则译文置空（该气泡保留原图，和「未翻译」一致）
  - 软问题（装饰符号）→ 直接清理，不重译（重译对符号没有帮助）
  - 保留：语气符号 `！？…～‼⁉♪♫♡♥❤★☆✨` 和 emoji；句子标点 `，。、：；—·「」『』“”‘’（）《》`；数字旁的 `% . : / - + × ÷`；原文里也出现的英文单词（OK、HP）。ASCII 标点自动换成中文标点
  - 只在目标语言为中文时检查；「校对回填」里用户自己写的译文只警告（第 X 页#id + 字符），不自动改
  - 允许 / 保留字符集在 text_check.py 顶部的常量里，需要放宽或收紧直接改常量
- 相关测试：tests/test_text_check.py（字符分类、清理、重译流程、重译失败回退、警告文字、`apply_language_check` 只重发问题行且用原文），已接入 test_pre_commit
- 状态：Done（未覆盖：繁体字混入，见「待确认问题」）

### [Home] 翻译完成后手动调整检测框（框编辑器）
- 说明：翻译完成后，结果区多一个「✏️ 调整检测框 / 编辑译文」按钮，打开全屏编辑器：在原始页面上叠一层 canvas（逻辑参考用户给的「PDF 框选标注」页面：归一化坐标、指针事件、拖动画框、删除、撤销），可以移动 / 拖角缩放已有框、画新框、删除框、直接改译文。点「重绘并生成新 PDF」后，用修改后的框和译文重新消字与排版，不重新 OCR、不重新翻译
- 涉及文件/模块：templates/index.html（编辑器 UI、`runTask(extraFields)` 由原来的点击处理函数拆出）、main.py（`/api/v1/edit/open|{id}/page/{n}|{id}/ocr|DELETE {id}`、上传接口 `corrections_json`、完成事件里的 `edit_data`）、core/document_skill.py（`parse_corrections_json`）、core/extractor.py（`ocr_region`）
- 实现要点：
  - 数据来源：完成事件带 `edit_data`（每页的宽高 pt + 每个气泡的 id / bbox / 原文 / 译文）；页面图片由服务器用打开编辑器时上传的 PDF 副本渲染（`/edit/open`，只留一份，关闭 / 新任务开始 / 启动时都会删）；服务器不保存任何翻译结果，任务结束后照样清理
  - 坐标：框以「占页面宽高的比例」保存，提交时换回 PDF 点（左上角原点）—— 和 Excel 台本的 bbox 完全同一坐标系，所以后端直接走已有的「校对回填」分支（`blocks_from_corrections`，只跑文字遮罩检测）
  - 新画的框：自动只对该框跑 MangaOCR（`ocr_region`，日文，失败回退 RapidOCR）+ 翻译 + 语言检查；识别不到文字时提示手动输入；已有框移动后可点「识别并翻译此框」重新识别
  - 删除框 = 该处保留原图；译文清空同理；撤销栈 60 步（移动 / 缩放 / 新增 / 删除 / 识别 / 改译文）；有修改才能点重绘，取消时有确认
  - 重绘会开一个新任务，替换当前结果（旧的未下载文件会被清掉，编辑器里有提示）；所有页都会重新排版（不在范围内的页保持原图）
  - 校验：`corrections_json` 必须是 `{"pages": {"页码": [{id, bbox, text, raw}]}}`，bbox 有限且宽高 ≥1pt、同页 id 不重复、译文 ≤2000 字、≤5000 个框，否则 400 且不留上传文件
- Excel 导出：没有 OCR 原文但有译文的框（编辑器里手动输入的新框）现在也会导出，否则重绘后的 Excel 里会少这一行（tests/test_excel_reinsert.py `test_box_with_translation_but_no_ocr_text_is_exported`）
- 只重绘被调整的页：编辑器逐页对比修改前后，只把改过的页提交（`corrections_json` 只含这些页）并带上 `base_task_id`；服务器在每个任务成功后把渲染好的页面 JPEG 和气泡数据留一份（`data/cache/last_result/<task_id>/`，`main.last_result`），编辑任务只处理改过的页，其余页原样取自上次结果，PDF / ZIP / Excel 台本 / 编辑器数据仍然覆盖所有页，可以连续多次编辑
  - 保留策略：只保留最新一个结果；新翻译任务（无 base）开始时删除、被下一次编辑替换时删除旧的、启动时随 cache 清理；`KEEP_LAST_RESULT=0` 关闭（关闭后编辑器会重绘全部页）。这是对「任务完成后删除缓存」的一处例外：只多留页面 JPEG（每页约几百 KB），下载文件仍是一次性的
  - 上次结果已过期（服务器重启 / 已开始新任务）时，`/edit/open` 返回 `base_available: false`，编辑器自动改为重绘全部页；带过期 `base_task_id` 提交会得到 409
- 相关测试：tests/test_box_editor.py（JSON 校验、页面图片 / 会话生命周期、OCR 接口含语言检查与出错分支、`ocr_region` 裁剪、JSON 回填入队、页面接线），已接入 test_pre_commit；另外用无头 Chromium 对真实 `main.app` 做了端到端操作：移动 +30px、缩放 +20px、撤销、改译文、画新框自动识别、删除、翻页、提交 —— 入队的 bbox / 译文全部正确
- 状态：Done（未在真实漫画 + 模型上实测重绘效果，见「待确认问题」）

### [Home] 先调框再继续（提取 + 翻译后暂停）
- 说明：开始翻译前在设置区选「调整检测框的时机」：默认「翻译结束后再调」；选「先调框再继续」时，任务在**提取和翻译都完成、但还没重绘**时暂停，自动弹出框编辑器（框 + 原文 + 译文都可改），点「继续重绘」后按调整后的框**只重绘一次**；「不调整，直接重绘」等于原样继续。这样最慢的重绘不会先做一遍又重做
- 涉及文件/模块：`main.py`（`review_first` 上传参数、`review_pause` / `plan_review` / `review_reocr` / `build_edit_pages`、`POST /api/v1/translate/review/{task_id}`、SSE `review` 事件、取消支持 `review` 状态）、`templates/index.html`（`#adjustTiming`、编辑器 review 模式：`beOpen({taskId, editData})`、`beReviewSend`）、`core/document_skill.py` / `core/renderer.py`（`edited` / `user_edited`）
- 实现要点：
  - 只有 serial 模式存在「全部翻译完、还没开始重绘」这一刻，所以选「先调框」会强制串行（页面选项里有说明）；Excel 回填任务不受影响（本来就不提取 / 翻译）
  - 暂停期间 `status_db[task_id].status = "review"`，`edit_data` 随 SSE `review` 事件下发（与完成后编辑器数据同格式）；等待用 `asyncio.Event`，每 0.5 秒检查取消；`REVIEW_TIMEOUT_SEC`（默认 3600 秒）没人回应就按原结果继续，不会卡住队列
  - 继续时编辑器只提交改过的页；服务器 `plan_review` 原地改 layout：删除的框去掉、画的新框加入、移动 / 缩放超过 1pt 的框换新位置；**移动过且译文没动**的框、以及**新画但没有任何文字**的框，用 `review_reocr` 对新框区域重新 OCR → 翻译 → 语言检查；手动改过译文的框保留手打内容；没读到文字的框保留原图并在完成提示里列出
  - 页面图片沿用编辑会话（浏览器再上传一次 PDF），编辑器打开失败时自动发 `skip`，任务不会一直等
  - 完成后的结果、Excel 台本、last_result 与普通任务完全一致，之后仍可「结束后再调框」
- 相关测试：tests/test_review_first.py（13 项：`plan_review` 的移动 / 删除 / 新框 / 忽略未知页、`review_reocr`、真实 `translation_worker` 带假提取 / 假引擎 / 假渲染器的暂停→继续 / 跳过 / 400 后仍在等待 / 取消 / 超时、上传参数、SSE `review` 事件只发一次、页面接线），已接入 test_pre_commit；无头 Chromium 对模拟服务器端到端：选项→暂停弹出编辑器→拖动框→继续（提交数据正确）、不调整直接重绘、默认模式不弹
- 状态：Done（未在真实漫画 + 模型上实测，见「待确认问题」）

### [Box Editor] 重绘时保留用户改的译文（B38）
- 说明：编辑器里新画 / 移动 / 改字的框带 `edited` 标记，重绘时不参与「嵌套框去重」，一定会画出；译文里手打的换行会分行
- 涉及文件/模块：`core/renderer.py`（`_layout_translations`、`_wrap_cjk`）、`core/document_skill.py`（`parse_corrections_json`、`blocks_from_corrections`）、`templates/index.html`（`beApply`）
- 相关测试：tests/test_edit_render_fidelity.py
- 状态：Done

### [Home] 译文排版方向：横排 / 竖排（每个框可单独改）
- 说明：设置区「译文排版方向」选默认方向——横排（从左到右，默认）或竖排（从上到下，列从左到右）；框编辑器里每个框还有「此框排版方向」下拉，可单独改成另一个方向（画布上竖排的框标「竖」）。两种方式都可用于「先调框」和「结束后调框」
- 涉及文件/模块：`core/renderer.py`（`_vertical_columns` / `_best_font_vertical` / `_draw_vertical_text`、`_layout_translations` / `_draw_translations` 的竖排分支、`PDFLayoutRenderer(text_direction=)`、`_is_vertical`）、`core/document_skill.py`（`direction` 字段）、`main.py`（`text_direction` 上传参数、`build_edit_pages` / `plan_review` 带方向）、`templates/index.html`（`#textDirection`、`#beDir`）
- 实现要点：
  - 竖排规则：字从上到下，多列时从左到右排列；一列放不下就换列，字号取能放进气泡的最大值（与横排共用气泡内接矩形、原字号上限、重叠时缩小）；手打的换行 = 新起一列
  - 标点：`，。、` 放在格子右上角；括号 / 引号 / 破折号 / 省略号 / 波浪线 顺时针旋转 90°（`「」` 变成竖排括号形状，`……` 变竖点）；`，。！？` 等收尾标点不会出现在列首，而是挂在上一列末尾
  - 优先级：框上的 `direction` > 任务默认；编辑器打开时每个框都带有生效的方向（`edit_data.text_direction` 是新画框的默认）；改方向的框算「被改过」，重绘时不参与嵌套去重，只重绘改过的页
  - 页缓存键包含方向；Excel 回填任务用上传表单里的默认方向（Excel 里没有方向列）；没被重绘的页保持上次的方向
- 相关测试：tests/test_text_direction.py（分列 / 避头点 / 字号适配 / 竖排绘制方向与列顺序 / 旋转与上移标点 / 默认与单框覆盖 / JSON 与 edit_data 携带方向 / 上传参数 / 页面接线）、tests/test_review_first.py `test_text_direction_reaches_the_renderer_and_the_editor_data`（真实 worker）；无头 Chromium 对模拟服务器：设置区选竖排 → 上传字段正确 → 编辑器里单框改回横排 → 提交数据正确
- 状态：Done（竖排字形在沙箱字体下检查过，真实漫画字体 / 效果待你实测，见「待确认问题」）

### [Repo] 开源准备：MIT 许可证、第三方声明、去掉内置 GPL 源码
- 说明：为公开仓库做的整理——加 `LICENSE`（MIT）；`THIRD_PARTY_NOTICES.md` 列出每个模型 / 库的用途、许可证、来源和是否已核对；README 去掉 Before/After 的漫画截图、补充免责声明（不含 / 不提供 / 不抓取漫画、需合法副本、非商业、AI 翻译可能有错）和许可说明；删除仓库里内置的 manga-image-translator 源码（GPL-3.0，174 个文件，代码并未引用）
- 涉及文件/模块：`LICENSE`、`THIRD_PARTY_NOTICES.md`、`README.md`、`pdf_translate/export_onnx.py`（改为用环境变量 `MIT_SOURCE_DIR` 指向自己另外克隆的 manga-image-translator）、`tests/test_no_personal_paths.py`（不再需要排除第三方目录）
- 实现要点：模型权重本来就不在仓库里（`.gitignore` 排除 `*.onnx/*.bin/...`）；PyMuPDF 是 AGPL-3.0，个人本地使用无额外要求，打包分发或做网络服务需看 THIRD_PARTY_NOTICES.md 的说明；已核对的许可证：comic-text-detector GPL-3.0、manga-ocr 与 manga-ocr-base Apache-2.0、EasyOCR / RapidOCR Apache-2.0、big-lama 权重页 Apache-2.0、Qwen3.5-4B Apache-2.0
- 相关测试：tests/test_open_source_ready.py（LICENSE 为 MIT、第三方声明覆盖 README 提到的模型、仓库不含 GPL 源码和模型权重、README 无截图并链接许可证、export_onnx 不依赖内置源码），已接入 test_pre_commit
- 状态：Done（公开前还有待确认项，见「待确认问题」）

### [Home] 译文排版方向新增「竖排·列从右到左」和「自动」
- 说明：「译文排版方向」现在有四个选项：横排、竖排（列从左到右）、竖排（列从右到左，日漫读序）、自动。「自动」逐框判断：先看渲染时检测到的原文文字掩膜（seg mask）——原文是一整列 / 一整行就直接判定；接近正方形的多列 / 多行块，比较列间距与字间距哪个轴的空隙明显更宽；仍判断不出来（如只有一个字）就取本页多数框的方向，再不行才用框形状（高 ≥ 宽 → 竖排）。全局下拉和框编辑器单框下拉都有这些选项；单框明确选择的优先于全局；「自动」判断出的竖排列顺序为从左到右
- 涉及文件/模块：`core/renderer.py`（`_source_orientation`、`_resolve_direction`、`TEXT_DIRECTIONS`；右到左 = 排好的列整体倒序）、`core/document_skill.py`（`DIRECTIONS`）、`main.py`（`normalize_direction`）、`templates/index.html`
- 实现要点：orient 在 `_build_masks` 里由 `_source_orientation` 写进每个框的 style；框编辑器里「自动」框只显示「自动」（判断要等渲染时的掩膜，编辑器里预先不知道）；默认值仍是「横排」，旧行为不变
- 相关测试：tests/test_text_direction.py（掩膜判断单列 / 单行 / 多列 / 多行 / 无法判断、按原文而非框形状、本页多数兜底、右到左列顺序、方向常量同步、JSON 往返、上传参数、页面控件）
- 状态：Done（自动判断的准确度需要用真实漫画页确认，见「待确认问题」）

### [Home] 源语言新增韩语（한국어）
- 说明：源语言下拉多了「韩语」。OCR 用 EasyOCR 的 `ko`（韩文 + 英文）识别模型，在 CPU 上跑，不占显存；翻译走 Google Translate（源语言固定为 ko），不走本地 Qwen（提示词是日语专用的），也不走英文专用的 OPUS-MT 和润色步骤
- 涉及文件/模块：`core/extractor.py`（`ocr_korean_crop`、`_get_ocr_reader("Korean")`、提取 OCR 链、`ocr_region`、`_is_meaningful_text`）、`core/engine.py`（`_has_cjk` 把韩文字母算作真实文字，避免被当成噪音 / 乱码 / 无元音单词丢掉；ko 源语言）、`templates/index.html`
- 实现要点：文字检测仍用 comic-text-detector（对韩文也能框出文字，但没有专门训练）；框编辑器里「识别并翻译此框」同样支持韩文；译文里如果还残留韩文，会被译文语言检查当作错误重翻
- 相关测试：tests/test_korean_and_llm_fallback.py（ko 识别器参数、识别结果拼接、区域识别、韩文不被当噪音、翻译源语言为 ko 且不走 LLM）
- 状态：Done（还没有用真实韩文漫画页和真实 EasyOCR 模型验证，见「待确认问题」）

### [Translate] 没检测到本地 LLM 就直接用 Google
- 说明：日语翻译开始前检查本地 Qwen 服务；检测不到（也启动不了）就整批直接交给 Google Translate，不再逐块等 LLM 超时。检查失败的结果会记住 60 秒，接下来的批次（流水线模式每批都会调用）不再重复探测
- 涉及文件/模块：`core/engine.py`（`llm_available`、`LLM_DOWN_RETRY_S`、日语分支）
- 实现要点：Google 也失败的行保持「未翻译」（渲染时保留原图），引擎标记为「Google Translate API (未检测到 LLM)」；LLM 正常时流程不变；LLM 中途挂掉时仍走原来的逐块 Google 兜底
- 相关测试：tests/test_korean_and_llm_fallback.py（无 LLM 走 Google、Google 也失败、失败结果被记住并可恢复）
- 状态：Done

### [Box Editor] 显示最终字号 + 每个框可指定字号
- 说明：框编辑器里每个有译文的框，在画布标签上显示「最终会用多大的字」（如 `#3 12.5pt`），选中框时表单里有详细说明；表单新增「此框字号 (pt)」输入框、± 1 pt 按钮和「自动」按钮，留空 = 自动；指定后重绘时固定使用这个字号，不受原文字号上限、气泡大小和"与相邻文字重叠就缩小"的影响，范围 4–150 pt
- 涉及文件/模块：`core/renderer.py`（`_layout_translations` 记录每个框的 `fs_pt / glyph_pt / bubble_pt`，`font_size_pt` 强制字号）、`core/document_skill.py`（`font_size` 解析，`clean_font_size`）、`main.py`（`build_edit_pages`、`plan_review`、`estimate_font_sizes`、`POST /api/v1/edit/fontsize`）、`templates/index.html`
- 实现要点：① 没动过的框显示上次重绘用的真实字号，实时估算时复用当时的原文字号和气泡，所以数字与上次重绘一致；② 框移动 / 新画的框、或页面还没重绘过（先调框模式），只按框大小估算，标签前加 `≈`；③ 估算走渲染器同一套排版代码，不渲染、不 OCR、不用 LLM，改文字 / 方向 / 字号 / 框后 0.35 秒防抖再请求；④ 只改字号也会把框标记为「已编辑」，不会被嵌套重复框过滤掉
- 相关测试：tests/test_font_size.py（记录字号、指定字号不缩小、忽略字号上限、真实渲染数据进入编辑数据、解析与钳位、仅改字号不触发 OCR、估算的精确 / 估计标志、接口、页面控件）；另外用浏览器 + 模拟服务器跑过一遍交互（+/−、输入、超范围钳位、自动、拖动、提交）
- 状态：Done

### [Home / Box Editor] 可选字体（全局 + 每个框单独选）
- 说明：主页新增「译文字体」下拉，框编辑器里每个框新增「此框字体」下拉（默认「跟随全局字体」）。字体列表由服务器提供（`GET /api/v1/fonts`）：① 你放进 `pdf_translate/fonts/` 的 .ttf / .otf / .ttc；② 环境变量 `MANGA_FONT` 指定的字体；③ 系统里常见的中文字体（微软雅黑、黑体、宋体、楷体、仿宋、等线、华文系列、思源黑体 / 宋体、苹方、文泉驿等），只列出真的带简体中文字形的。默认「自动」保持原来的选择逻辑
- 涉及文件/模块：新增 `core/fonts.py`（`catalog / list_fonts / resolve_font / normalize_font_id / covers_chinese`）、`core/renderer.py`（`_get_font(fs, path)`、`_best_font*` 的 `font_path`、`PDFLayoutRenderer(font_path=)`、`_font_for(block)`、缓存键含字体）、`core/document_skill.py`、`main.py`（上传参数 `font_name`、`/api/v1/fonts`、编辑数据、`plan_review`、字号估算）、`templates/index.html`
- 实现要点：客户端只能传字体 id（`sys:msyh.ttc` / `file:xxx.ttf` / `env`），服务器用目录解析成路径，不接受任意路径，未知 id 一律当成「自动」；字形检查用「渲染样本字并与豆腐块比较」，不依赖额外库；`fonts/` 文件夹每次请求都会重新读取，新放进去的字体刷新页面就能选；系统字体列表在进程内缓存，新装系统字体需重启程序；只改字体也会把框标记为「已编辑」；字号估算也会用所选字体
- 已知限制：仓库不自带字体（版权），需要自己放；「先调框 / 结束后调框」局部重绘时，全局字体只作用于重新绘制的页，没重绘的页保持上次的字体；Windows 上的字体清单没有在 Windows 上实测过
- 相关测试：tests/test_fonts.py（目录只列真中文字体、不泄漏路径、拒绝任意路径 / 目录穿越、字形检查、拟合用指定字体、任务字体与单框字体优先级、缓存键、JSON 白名单、编辑数据与复核、字号估算、接口与上传、页面控件）；另外用浏览器 + 模拟服务器验证了两个下拉的交互
- 状态：Done

### [Box Editor] 在框里预览译文 + 字号标签更清楚
- 说明：反馈「字号没显示清楚」——原来的标签是紫色小字，落在深色图片上几乎看不见，而且只有数字。现在每个框的标签是深色底板：白字写框号 / 方向，黄字写最终字号（如 `#2 自动 38pt`）；并且工具栏新增勾选项「预览译文」（默认开），在每个框里按最终字号、最终换行 / 分列把译文画出来，可以直接看到成品大概是什么样
- 涉及文件/模块：`main.py`（`estimate_font_sizes` 额外返回 `lines / vertical`）、`templates/index.html`（`beDrawTag`、`beDrawPreview`、`#bePreview`）
- 实现要点：换行、分列和字号都来自服务器的排版代码；浏览器只负责画。浏览器用系统里的中文字体画，所以字形和最终 PDF 里的字体可能略有差别（字号、换行是一致的）；竖排的标点不会旋转，只是近似
- 相关测试：tests/test_font_size.py（估算接口返回 lines / vertical、页面控件）；浏览器截图确认标签和预览可读
- 状态：Done

### [全局] 没有 GPU 时自动完全使用 CPU
- 说明：启动时统一检测有没有 GPU，没有就所有环节走 CPU（LaMa 用 ONNX CPU、MangaOCR / 文字检测 / RapidOCR 走 CPU、不启动 GPU 子进程、不做显存探测）。也可以用环境变量 `CPU_ONLY=1` 在有 GPU 的机器上手动强制纯 CPU。启动日志会写一行 `[Hardware] ...` 说明结果
- 涉及文件/模块：新增 `core/hardware.py`（`gpu_info / gpu_available / cpu_only_forced / describe`）；`core/extractor.py`（`_ort_gpu_provider`、`_torch_cuda_available`、`manga_gpu_worker_wanted`）、`core/renderer.py`（`lama_uses_gpu`）、`core/gpu_budget.py`（`free_vram_mb`、`plan_placement`）、`main.py`（启动日志；`CPU_ONLY=1` 时在导入 torch 之前设 `CUDA_VISIBLE_DEVICES=-1`，子进程也继承）
- 实现要点：检测顺序 = `CPU_ONLY` → `torch.cuda.is_available()`（每次实时查，便宜）→ `nvidia-smi -L`（结果缓存）→ Windows 上「真实显卡 + onnxruntime DirectML」（排除 Microsoft Basic、远程 / 虚拟显示器；结果缓存）。以前 `onnxruntime-gpu` 装了但机器没有 GPU 时，会先尝试 CUDA provider 再回退；现在直接不试。翻译仍按原规则：有本地 LLM 用 Qwen，没有用 Google（LLM 是否用 GPU 由外部 llama-server 决定，不在本程序里）
- 已知限制：Intel 核显 + DirectML 会被当成「有 GPU」（默认 `EXTRACT_DEVICE=cpu` 下仍然只有 LaMa 用 GPU）；不想用就设 `CPU_ONLY=1`
- 相关测试：tests/test_hardware.py（10 项：各种探测来源、CPU_ONLY 压过一切、慢探测只跑一次、Windows 虚拟显卡过滤、ONNX provider 需要真 GPU、所有 GPU 入口在 CPU_ONLY 下关闭、显存预算无 GPU 时全 CPU）
- 状态：Done

### [全局] 选择 CPU / GPU 启动（start_web_app.bat cpu|gpu）
- 说明：`start_web_app.bat cpu` = 纯 CPU；`start_web_app.bat gpu` = 优先 GPU；不带参数 = 自动（检测到 GPU 才用）。PowerShell 版用 `start_web_app.ps1 -Mode cpu|gpu|auto`。（曾有 `start_cpu.bat` / `start_gpu.bat` 两个一行包装脚本，已按要求删除）
- 涉及文件/模块：`start_web_app.bat`（新增模式参数）、`start_web_app.ps1`（新增 `-Mode`）、README「一键启动」
- 实现要点：CPU 模式设 `CPU_ONLY=1`、`LAMA_BACKEND=onnx`、`EXTRACT_DEVICE=cpu`、`MANGA_OCR_GPU_WORKER=0`，并跳过 Qwen 启动（Qwen 跑在 GPU 上，翻译改走 Google；已经在运行的 LLM 仍会被使用）。GPU 模式清掉 `CPU_ONLY`，设 `LAMA_BACKEND=auto`、`EXTRACT_DEVICE=auto`（按剩余显存决定哪些模型上 GPU，不会强行挤掉 LLM）、`MANGA_OCR_GPU_WORKER=1`（GPU 版 MangaOCR 子进程始终启用，串行模式的短任务也用 GPU OCR；默认「自动」仍是超过 20 页才启用，因为实测 10 页时子进程启动约 18 秒反而更慢：42.8 → 54.1 秒）。机器没有 GPU 时 GPU 模式也会自动退回 CPU
- 相关测试：tests/test_launchers.py（静态检查脚本内容：开关、Qwen 跳过、CRLF、批处理括号安全、ps1 大括号配对 / param 位置）
- 状态：Done（脚本没有在 Windows 上实际执行过，需要你本机点一次确认）

### [Home] 默认值：排版方向「自动」
- 说明：「译文排版方向」默认改为「自动」（按原文文字的排列逐框判断）。上传接口没带 `text_direction` 时也按「自动」处理，字号估算接口同理。「调整检测框的时机」曾短暂改成默认「先调框再继续」，已改回默认「翻译结束后再调」（用户要求）
- 涉及文件/模块：`templates/index.html`（`#textDirection` 的 selected）、`main.py`（`upload` 的 `text_direction` 默认值、`FontSizeRequest.text_direction`）
- 实现要点：无效的方向值仍退回横排；「先调框再继续」仍可在下拉里手动选，它会强制串行模式
- 相关测试：tests/test_text_direction.py（`test_defaults_are_auto_direction_and_adjust_boxes_after`、上传默认值）
- 状态：Done

### [全局] 提取与 LLM 翻译同时进行，翻译全部完成后才启动 LaMa
- 说明：之前所有任务被强制成 serial（提取 → 翻译 → 重绘依次进行），提取时 LLM 闲置。现在提取和 LLM 并行，LaMa 仍然要等 LLM 完全结束，不和 LLM 抢 GPU。
- 涉及文件/模块：pdf_translate/main.py（resolve_pipeline_mode、run_three_stage_pipeline 调用、DEFAULT_STREAM_BATCH_LINES），pdf_translate/templates/index.html（模式说明文字）
- 实现要点：除了明确选择「串行」，auto / stream / overlap 都解析为 overlap；overlap 下 `hold_render_until_translate_done=True`（不再看 GPU 是否放得下）；翻译批次默认 12 句（= 一次 LLM 调用），提取到 12 句 LLM 就开始，之前是 180 句（约 30 页）才开始。
- 相关测试：tests/test_low_bugs.py::test_every_mode_resolves_to_overlap_except_explicit_serial；tests/test_async_stages.py::test_overlap_extraction_never_waits_for_translation、test_gpu_overlap_renders_only_after_all_translation
- 状态：Done

### [Home] 新流水线模式 overlap_render：OCR+翻译 → 卸载 OCR → 翻译+LaMa
- 说明：OCR 与 LLM 同时跑；提取结束立刻卸载 OCR；然后 LaMa 重绘与剩余翻译同时进行，不用等翻译全部完成。下拉框选「OCR+翻译 → 卸载 OCR → 翻译+LaMa 同时进行」。
- 涉及文件/模块：pdf_translate/main.py（PIPELINE_MODES、OVERLAP_MODES、resolve_pipeline_mode、run_three_stage_pipeline 调用），pdf_translate/templates/index.html
- 实现要点：hold_render_until_source_done=True + on_source_done=unload_ocr_models；GPU LaMa 时 hold_render_until_translate_done=hold_gpu_render（显存放得下就和 LLM 一起跑，放不下自动等翻译完，避免 4GB 卡 OOM，B28）；CPU LaMa 直接并行。auto 仍是 overlap（LaMa 等 LLM 完全结束）。
- 相关测试：tests/test_low_bugs.py::test_every_mode_resolves_to_overlap_except_explicit_serial；tests/test_async_stages.py::test_overlap_mode_renders_only_after_source_done_and_unload、test_gpu_overlap_renders_beside_llm_when_vram_fits
- 状态：Done

### [全局] 两个项目用不同的 LLM 上下文（pdf_translate 8k，RAG 填满显存）
- 说明：同一个 llama-server（端口 18089）启动时决定 -c。由本项目自动启动时限制 -c <= 8192，给 OCR / LaMa 留显存；由 qwen_turbovec_rag 启动时照旧 --fit 用满显存。先启动的一方决定上下文。
- 涉及文件/模块：pdf_translate/core/engine.py（PDF_LLM_MAX_CTX，Popen 传 env LLM_MAX_CTX）；qwen_turbovec_rag/app/llm_launcher.py（launch(max_ctx=)、--max-ctx、env LLM_MAX_CTX）
- 实现要点：有上限时不用 --fit（--fit 总是加到红线），改走估算+实测路径，并把模型的 max_ctx 临时压到上限；用环境变量而不是命令行参数，旧版启动器不认识也不会报错。
- 相关测试：tests/test_llm_evict.py::test_auto_launch_caps_llm_context；qwen_turbovec_rag/app/tests/test_llm_launcher.py::test_max_ctx_caps_context_and_skips_fit、test_cli_reads_llm_max_ctx_env
- 状态：Done

### [全局] llama-server 不占 RAM（--no-mmap）
- 说明：本项目启动的 llama-server 用 --no-mmap，权重只在 VRAM，不再在 RAM 里留一份约 2.6 GB 的映射。python.exe 里的 OCR / LaMa 模型按原来的策略保留（下一个任务启动快）。
- 涉及文件/模块：pdf_translate/core/engine.py（Popen 传 LLM_NO_MMAP=1）、qwen_turbovec_rag/app/llm_launcher.py（build_cmd）
- 实现要点：--no-mmap 只在环境变量 LLM_NO_MMAP=1 时加，RAG 自己启动不受影响。
- 相关测试：tests/test_llm_evict.py::test_auto_launch_caps_llm_context、tests/test_low_bugs.py::test_job_end_keeps_ocr_and_lama_models；qwen_turbovec_rag/app/tests/test_llm_launcher.py::test_no_mmap_only_when_requested
- 状态：Done

### [Render] 彩色漫画：译文跟随原文字颜色
- 说明：以前译文只会是黑字或白字（提取阶段把颜色写死成黑色）。现在从原图里取每个文字块的笔画颜色，彩色字（红色喊叫、黄字黑边等）译文也用同样颜色和描边。
- 涉及文件/模块：pdf_translate/core/renderer.py（_sample_text_ink、_pick_text_colors、_build_masks / render_preview_images 的 style["ink"]）
- 实现要点：在擦除 mask 内取离背景远的像素当墨色；k-means 分两色，离边缘更深的是填充色，另一色若不在「背景→填充色」连线上（不是抗锯齿过渡）就当描边色。彩度 < 40（黑/灰/白字）返回 None → 原来的黑白逻辑完全不变。墨色与重绘后背景亮度差 < 50 时退回黑白。RENDER_CACHE_VERSION 更新，旧页缓存不再复用。
- 相关测试：tests/test_text_ink.py（10 项，已加入 pre-commit）
- 状态：Done


### [Repo] 删除不再使用的代码（2026-12-23）
- 说明：删除网页版用不到、也没有任何地方引用的代码；翻译、擦字、排版流程不变。
- 删除：C# 入口（Program.cs、PdfTranslate.Native.cs、NativeEngine/、PdfTranslate.CSharp/、setup_csharp_env.sh）、core/pipeline.py（只给 C# 入口用）、core/llm_filter.py、setup_ollama_env.sh、mit_config.json、config/trtllm_config.json；已隐藏的「实时重绘调优」侧栏（前端 CSS/HTML/JS、`/api/v1/preview/render`、`render_preview_images`）以及没有调用者的 `render_translated_pdf` / `_embed_image_on_page`；失效的 `AUTO_OVERLAP_MIN_PAGES`、`AUTO_GPU_MODE`；下拉框里与「自动」相同的 stream / overlap 选项（旧值仍按 overlap 处理）。
- 保留：export_onnx.py（导出 ONNX 模型用）、EasyOCR、韩文 / 英文路线。
- 相关测试：test/test_dead_code_removal.py
- 状态：Done

### [Translate] 关闭 Qwen 思考模式（P1）
- 说明：所有发给本地 LLM 的请求都带 `chat_template_kwargs: {"enable_thinking": false}`。原来流式解析只保留 `delta.content`，模型若在思考，思考 token 照样花时间却看不到。
- 涉及文件/模块：core/engine.py（`_call_turbovec_llm_raw`、`_NO_THINK_OK`、`_disable_no_think`）
- 实现要点：发送的是副本，调用方的 payload 不变；服务器对这个字段回 400 时，同一请求去掉它再发一次，成功就记住以后都不带；其他原因的 400 照旧返回。
- 验证：p1_token_check.py 对比开关前后的秒数、每句 token 数和译文（需在本机 llama-server 上跑）。
- 相关测试：test/test_p1_thinking_off.py
- 状态：Done（待本机实测）

### [Translate] 批次翻译改用 1..n 短编号（P2）
- 说明：每批发给 LLM 的台词编号从「整本书里的块序号」改成 1..n，JSON 键更短，模型每行少输出几个 token；解析时再对应回原来的块。
- 涉及文件/模块：core/engine.py（`translate_batch` 的提示词、`response_format`、结果解析）
- 实现要点：键不在本批里的回答直接忽略；拆半重试和单句 / Google 兜底流程不变。
- 相关测试：test/test_p2_local_ids.py
- 状态：Done

### [Pipeline] 擦字提前到翻译期间（P3，overlap 模式）
- 说明：擦字只需要知道「哪些框会被翻译」，不需要译文内容。现在 overlap 模式在提取结束、OCR 卸载后，马上在后台擦所有页，LLM 同时继续翻译；译文回来后每页只剩排字（约 40 ms/页）。原来要等全部翻译完才开始擦字。
- 涉及文件/模块：core/engine.py（新增 `will_translate()`，按 translate_batch 的规则判断会不会翻）、core/renderer.py（`render_single_page_to_temp` 拆成 `erase_page()` + `letter_page()`，原函数保留且输出逐像素相同；`_build_masks` 新增 `erase_ids` 和每框区域；`_lama_inpaint(cpu_only)`、`_get_lama_cpu_session()`、`_load_onnx_lama()`）、main.py（`start_erase_ahead`、`render_page`、`unload_ocr_models`、`ERASE_AHEAD`）
- 实现要点：
  - GPU LaMa 仍然不和 LLM 同时用显存（B28），提前擦字改用 ONNX CPU LaMa（lama_fp32.onnx）；只在 LaMa 本来就是 CPU 时才用主 session
  - 猜会翻译但最后没译出来的框，用原图把那块贴回去（保持 B8：没翻的气泡保持原样）
  - 有框译出来却没被提前擦（猜漏），这一页自动改走原来的完整重绘
  - 擦好的页存成 erased_<页>.png（临时目录，任务结束删除），内存里不留整页图
  - 并发受 RENDER_CONCURRENCY 和 LAMA_PARALLEL 限制；取消或出错时停止剩余擦字
  - `ERASE_AHEAD=0` 恢复原来的顺序（方便 A/B）；serial、overlap_render、校对回填、框编辑器重绘不受影响
- 相关测试：test/test_p3_erase_split.py、test/test_p3_pipeline.py（stub 提取 + stub LLM 跑真实 worker：erase_ahead_done 早于 translate_done，输出 PDF 与 ERASE_AHEAD=0 相同）
- 风险：GPU LaMa 机器上，提前擦字用的是 ONNX 输出（与 torch 输出 PSNR 中位 20.8 dB，之前对比图判断画质相当）；多一个 ONNX LaMa 在内存里
- 状态：Done（待本机用 scratch/bench_modes.py 1-30 页实测）

### [Box Editor] 只改文字 / 字体 / 字号 / 方向时不重新擦字（P4）
- 说明：每页擦好的图（erased_<页>.png）和擦字时的框位置、样式会跟 last_result 一起保留。框编辑器重绘某页时，如果被擦的框都没有移动、删除，擦字参数也没变，就直接在保留的擦字图上重新排字（约 40 ms/页），不再重新做遮罩、Telea、LaMa。
- 涉及文件/模块：core/renderer.py（`erased_meta`、`erased_from_cache()`、`_same_bbox`、`BBOX_TOLERANCE_PT`）、main.py（`store_last_result(..., erased)`、`last_result["erased"]`、`render_page`）
- 实现要点：
  - 框编辑器坐标来回换算会有极小误差，bbox 差 ≤ 0.5pt 视为没动
  - 新增的框、原来没擦现在有译文的框 → 这一页改走完整重绘；清空译文的框 → 贴回原图
  - 没重绘的页沿用上次的擦字图，下一次编辑仍可用
  - 磁盘：每页多一张 PNG（compress_level=1），开始新翻译时和 last_result 一起删除；KEEP_LAST_RESULT=0 时不保留
- 相关测试：test/test_p4_reletter_cache.py（与完整重绘逐像素相同、框移动 / 删除 / 参数变 / 文件不见时不用缓存、真实 worker 两次运行：第二次没有 masks / telea / lama 统计且输出一致）
- 状态：Done

### [Repo] 修 4 个旧问题（B1–B4，2026-12-23）
- B1：requirements.txt 加上 manga-ocr（日文主力 OCR，原来照 README 安装会缺）。
- B2：所有 `import fitz` 改成 `import pymupdf as fitz`（新版 PyMuPDF 对旧名字发出「将移除」警告），requirements 锁 `pymupdf>=1.24.3,<3`。
- B3：删掉 translate_batch 里永远走不到的「纯数字直通」（`_is_noise` 先把纯数字当音效）；行为不变：数字框保持原图。
- B4：main.py 重复的 import、没用的 `render_tasks`，renderer.py 没用的 `import sys`。
- 相关测试：test/test_bugfixes.py
- 状态：Done

### [Render] 擦字图后台保存、提前擦字的页留在内存（D1）
- 说明：P3/P4 加的擦字 PNG 每页要 ~118 ms（雲端實測，1132×1600），原来排在重绘路径上。现在 PNG 在后台线程写，排字不用等；KEEP_LAST_RESULT=0 时完全不写。提前擦字（P3）在可用内存够时（每页约 6 MB + 保留 2 GB）直接留在内存，不再写 PNG 再读回（读回 ~32 ms/页）；内存不够照旧写盘。
- 涉及文件/模块：core/renderer.py（`erase_page(keep_healed)`、`flush_erased()`、`_save_erased_png`、`render_single_page_to_temp(keep_erased)`）、main.py（`ram_allows_mb`、`ERASED_PAGE_MB`、`ERASED_RAM_RESERVE_MB`、`start_erase_ahead`、`render_page`、流水线结束时 `flush_erased`）
- 相关测试：test/test_p3_erase_split.py（内存 / 磁盘两条路结果相同、PNG 没写完排字已完成、不保留结果时不写 PNG）
- 状态：Done

### [Output] ZIP 里的页面 JPEG 不再压缩（D2）
- 说明：JPEG 本身已压缩，deflate 只再省约 7%，却要 ~16 ms/页（30 页 ~492 ms → ~30 ms，雲端實測）。页面 JPEG 用 ZIP_STORED；xlsx / json 照旧压缩。
- 涉及文件/模块：main.py（worker 里的 write_zip）
- 相关测试：test/test_data_movement.py
- 状态：Done

### [Editor] 框编辑器和它的重绘不再重新上传 PDF（D3）
- 说明：原始 PDF 跟上次结果一起保留（data/cache/last_result/<task>/source.pdf，能硬链接就不复制）。打开编辑器、只重绘改动页时，网页不再发送整本 PDF；服务器说结果已过期（409）时，打开编辑器会自动改回上传。下一次翻译开始或清理缓存时一起删除。
- 涉及文件/模块：main.py（`link_or_copy`、`kept_source_pdf`、`store_last_result(source=)`、`edit_open`、`upload_pdf_file` 的 file 可省略）、templates/index.html（beOpen、runTask）
- 相关测试：test/test_data_movement.py
- 状态：Done

### [Upload] 上传时顺便算 MD5（D4）
- 说明：worker 原来要把 PDF 从磁盘再读一遍算 MD5（100 MB 约 156 ms）。现在上传时用已在内存里的内容算好，随任务传给 worker；没带时照旧读文件。
- 涉及文件/模块：main.py（`upload_pdf_file`、worker 的 pdf_hash）
- 相关测试：test/test_data_movement.py
- 状态：Done

### [Translate] 删除专有名词自动发现 + 清 lint（2026-12-23）
- 说明：AUTO_PROPER_NOUNS（默认关闭，实测每页多 ~10 s）连同 `_extract_proper_nouns_from_batch`、`_filter_discovered_terms`、`_save_auto_terms` 删除；已有的 `<系列>.auto.json` 照旧当 prompt 提示，翻译不变。新名词请手动加进 `<系列>.json`。另删掉没用的 import / 变量（ruff F 类全清），main.py 只 import sys 一次。
- 涉及文件/模块：core/engine.py、core/local_translator.py、core/lama_worker.py、core/manga_worker.py、core/extractor.py、download_model.py、main.py
- 相关测试：test/test_cleanup.py
- 状态：Done

### [Repo] 测试进 repo、GitHub Actions、uv 锁版本（2026-12-23）
- 说明：test/（90 个测试，不需要模型和 GPU）不再被 .gitignore 排除；私人的 tests/ 仍不上传。`.github/workflows/test.yml` 每次 push / PR 在 Ubuntu + Python 3.11 跑 ruff（F 类）和全部测试。依赖改由 `pyproject.toml` + `uv.lock` 管理（基本 / `ocr` 选装 / `dev` 三组，Windows 的 torch 指向 CUDA 11.8 源），`pdf_translate/requirements.txt` 改成由 uv.lock 导出的固定版本，pip 照样能用。Python 限 3.10–3.12（rapidocr-onnxruntime 还没有 3.13 版）。
- 待办：uv.lock 还没有 PyTorch / MangaOCR / EasyOCR（雲端連不到 PyTorch 源），第一次在筆電上 `uv sync --extra ocr` 或 `uv lock` 后提交更新的 uv.lock，再重新导出 requirements.txt。
- 涉及文件/模块：pyproject.toml、uv.lock、.github/workflows/test.yml、.gitignore、README.md、pdf_translate/requirements.txt、test/
- 状态：Done（鎖檔的 PyTorch 部分待補）
