# Environment.md

## 系統
- Windows 11，NVIDIA GPU (實測 RTX 3050 Laptop 4GB)，16 GB RAM
- 不使用 Docker

## 工具與版本
| 工具 | 版本 | 說明 |
|---|---|---|
| Python | 3.10+ | 依賴見 pdf_translate/requirements.txt |
| llama.cpp (llama-server) | GitHub 最新 release (setup_llama.ps1 下載時記錄 tag) | Windows CUDA 12 / Vulkan / CPU 版 |
| 模型 | unsloth/Qwen3.5-4B-GGUF Q4_K_M (~2.7 GB) | 放在 models/ |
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

## 測試
```
pip install httpx fastapi
python -m unittest discover -s test
```
(Windows 上會跳過兩個用 shell 假伺服器的測試)
