# 多 Agent 系統開發實戰：範例程式

本儲存庫收錄《多 Agent 系統開發實戰》全書 14 章的範例程式。每一章都有兩種格式，內容完全相同：

- `chXX.ipynb`：Jupyter Notebook，建議搭配書本逐格執行。
- `chXX.py`：以 `# %%` 分隔儲存格的 Python 檔，可以在 VS Code 或 Spyder 中逐格執行。

全書使用 Qwen 開源模型在本機執行，不需要任何 API 金鑰；多 Agent 的各個元件都以純 Python 撰寫，不依賴 Agent 框架。

## 環境需求

| 項目 | 說明 |
|---|---|
| Python | 3.10 以上 |
| 顯示卡 | 建議使用 NVIDIA 顯示卡，顯示卡記憶體 8 GB 以上可執行 Qwen3-4B；記憶體較小可改用 Qwen3-1.7B |
| 網路 | 第一次載入模型時會從 Hugging Face 下載，Qwen3-4B 約 8 GB |

## 安裝

1. 依照 [PyTorch 官網](https://pytorch.org/get-started/locally/) 的指示，安裝符合你顯示卡 CUDA 版本的 PyTorch。
2. 安裝其他套件：

```bash
pip install -r requirements.txt
```

3. 啟動 Jupyter，開啟要學習的章節：

```bash
jupyter notebook
```

## 資料夾結構

```
├── README.md
├── requirements.txt
├── ch01/  AI Agent 入門與開發環境建置
├── ch02/  與大型語言模型對話：對話模板、文字生成與提示設計
│   ├── ch02.ipynb
│   ├── ch02.py
│   └── qwen_llm.py        # 本章建立的 QwenLLM 類別
├── ch03/ … ch11/          # 每章附上前面章節的模組
├── ch12/
│   ├── ch12.ipynb / ch12.py
│   ├── miniagents/        # 本章整理出來的多 Agent 套件
│   └── coding_flow.py
├── ch13/
│   ├── ch13.ipynb / ch13.py
│   ├── miniagents/
│   ├── knowledge.py       # 研究資料與檢索器
│   ├── research_team.py   # 四個角色與工作流
│   └── run_research.py    # 用 Qwen 執行研究報告團隊
└── ch14/
    ├── ch14.ipynb / ch14.py
    ├── ops14.py           # 評估、成本、安全與服務的工具
    ├── run_server.py      # 研究報告服務（http://localhost:8000）
    ├── make_tiny_qwen3.py # 建立測試用的小模型 ./tiny-qwen3
    └── report.md          # 第 13 章產生的研究報告
```

**每個章節資料夾都可以獨立執行。** 書中後面的章節會沿用前面寫過的類別與函式，所以每個資料夾都附上了需要的模組，Notebook 開頭的「本章準備」儲存格會把它們匯入：

| 模組 | 內容 |
|---|---|
| `qwen_llm.py` | 第 2 章：`QwenLLM` |
| `classifier2.py` | 第 2 章：`parse_json()`、分類提示 |
| `assistant3.py` | 第 3 章：對話記憶、長期記憶 |
| `tools4.py` | 第 4 章：工具描述、解析與執行，`ScriptLLM` |
| `agent5.py` | 第 5 章：`Agent`、`Trace` |
| `rag6.py` | 第 6 章：`QwenEmbedder`、切塊、`MiniRAG` |
| `rag7.py` | 第 7 章：`VectorStore`、`BM25`、混合檢索、重新排序 |
| `team8.py` | 第 8 章：`RoleSpec`、`LLMWorker`、`Pipeline` |
| `plan9.py` | 第 9 章：`Supervisor`、`ScriptMember` |
| `board10.py` | 第 10 章：`Blackboard`、`ParallelSupervisor`、`LockedLLM` |
| `review11.py` | 第 11 章：`Judge`、反思迴圈、程式檢查與測試 |
| `market.py` | 第 10 章：市場調查用的三個資料工具 |

每個模組都會匯入前一章的模組，所以 `from review11 import *` 就能取得第 2～11 章的所有元件。

## 執行說明

- **不需要下載模型也能執行的部分。** 書中大部分範例會先用假模型測試流程，例如 `ScriptLLM`、`ScriptMember`、`CharEmbedder`、`OverlapReranker`。這些儲存格不需要顯示卡，也不需要網路，可以先執行它們來理解流程。
- **需要模型的部分。** 含有 `QwenLLM(...)`、`QwenEmbedder(...)`、`QwenReranker(...)` 或 `from_pretrained(...)` 的儲存格會下載並載入模型，請確認顯示卡與網路環境。模型的輸出每次可能略有不同，「書中的執行結果」僅供對照。
- **第 4 章的 `calculator()`。** 4.2 節的範例會故意傳入危險的算式，示範 `safe_eval()` 如何拒絕它，所以這個儲存格會出現 `ValueError`，這是預期的結果。使用「Run All」時 Jupyter 會停在這裡，請從下一個儲存格繼續執行。
- **第 6、7 章的資料。** 書中在「程式碼實作與解析」一節才列出員工手冊 `HANDBOOK` 與校規 `RULES`，但前面的小節就會用到。Notebook 在第一次用到之前先建立了它們，內容與書中相同。
- **第 14 章的小模型。** 14.2 節示範 KV Cache 與量化時使用測試用的小模型 `./tiny-qwen3`。請先在 `ch14` 資料夾中執行一次 `python make_tiny_qwen3.py` 建立它（只會下載 Qwen 的 Tokenizer）。這個模型的權重是隨機的，輸出文字沒有意義；因為 Tokenizer 的詞彙量很大，權重大小的數字會比書中大，但量化前後輸出相同、替換 14 個 Linear 層的結果一致。
- **第 14 章的研究報告服務。** 在 `ch14` 資料夾中執行 `python run_server.py`，再用瀏覽器開啟 http://localhost:8000 。

## 授權

範例程式僅供學習本書使用。
