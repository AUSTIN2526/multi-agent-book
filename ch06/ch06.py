# -*- coding: utf-8 -*-
# 第 6 章　讓 Agent 讀懂你的資料：RAG 原理
# 本檔與 ch06.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 6 章　讓 Agent 讀懂你的資料：RAG 原理
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`agent5.py` 收錄了到第 5 章為止的定義。

# %%
from agent5 import *

# %% [markdown]
# ## 6.1 為什麼需要 RAG：幻覺與知識斷點
#
# ## 6.2 詞嵌入（Embedding）與餘弦相似度：用 Qwen3-Embedding 把句子變成向量
#
# 分子是兩個向量的內積，分母是兩個向量長度的乘積。它的值介於 -1 到 1 之間：方向完全相同時為 1、互相垂直時為 0、方向完全相反時為 -1。我們用 NumPy 實作，並用三組二維向量來驗證：

# %%
import numpy as np

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

a = np.array([1.0, 2.0])
print(cosine_similarity(a, np.array([2.0, 4.0])))   # 同方向，長度不同
print(cosine_similarity(a, np.array([-2.0, 1.0])))  # 互相垂直
print(cosine_similarity(a, np.array([2.0, 1.0])))   # 方向接近

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 0.9999999999999998
# 0.0
# 0.8
# ```
#
# 接下來我們需要一個把句子轉成向量的模型。本書使用的是 Qwen3-Embedding-0.6B，它和我們的對話模型屬於同一個系列，預設會把一段文字轉成 1024 維的向量。依照它的 模型說明頁，使用時要注意幾件事：分詞器要把補齊的空位放在左邊（padding_side="left"），並取最後一個 Token 的輸出當作整句的向量，再把向量正規化成長度 1；另外，問題要加上一句任務說明，文件則不用。我們把這些規則寫成一個類別：

# %%
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

class QwenEmbedder:
    def __init__(self, model_name="Qwen/Qwen3-Embedding-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModel.from_pretrained(model_name, dtype="auto", device_map="auto")
        self.model.eval()

    def encode(self, texts, instruction=None, batch_size=16, max_length=8192):
        if instruction:
            texts = [f"Instruct: {instruction}\nQuery:{t}" for t in texts]
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=max_length, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            emb = hidden[:, -1]
            emb = F.normalize(emb.float(), p=2, dim=1)
            vectors.append(emb.cpu().numpy())
        return np.concatenate(vectors, axis=0)

# %% [markdown]
# 我們來測試一個問題與兩句文件的相似度：

# %%
embedder = QwenEmbedder()
QUERY_INSTRUCTION = "Given an employee question, retrieve handbook passages that answer the question"

q = embedder.encode(["生病可以休幾天？"], instruction=QUERY_INSTRUCTION)
docs = embedder.encode(["病假一年以三十天為限。", "密碼每九十天需更換一次。"])
print(q.shape, docs.shape)
print(docs @ q[0])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# (1, 1024) (2, 1024)
# [0.71 0.18]
# ```
#
# ## 6.3 文件切塊（Chunking）：切太大與切太小的問題
#
# 另一個常見的問題是一句話被切成兩半。如果我們單純每 60 個字切一刀，很可能會把病假一年以三十天為限切成病假一年以三與十天為限。因此我們的做法是先用句號、問號、驚嘆號與換行把文件切成句子，再把句子一句一句放進同一塊，直到快要超過大小上限時才換下一塊。換塊時，我們會把上一塊的最後一句帶進新的一塊，這稱為重疊（Overlap），讓兩塊之間不會斷得太突然。

# %%
import re

SENT_END = re.compile(r"(?<=[。！？\n])")

def split_sentences(text):
    return [s.strip() for s in SENT_END.split(text) if s.strip()]

def chunk_text(text, chunk_size=60, overlap_sentences=1):
    sentences = split_sentences(text)
    chunks, current = [], []
    for sent in sentences:
        if current and len("".join(current)) + len(sent) > chunk_size:
            chunks.append("".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sent)
    if current:
        chunks.append("".join(current))
    return chunks

# %% [markdown]
# > 書中在 6.5 節才列出這份資料。為了讓本節的範例可以直接執行，我們先在這裡建立它，內容與 6.5 節相同。

# %%
HANDBOOK = {
"上班與出勤": """公司採彈性上班制，核心工作時間為上午十點到下午四點。每日工作時數為八小時，午休一小時不計入工時。
員工每週可申請兩天遠端工作，需在前一個工作日下午五點前於系統中登記。連續遲到三次者，將由主管進行面談。""",
"請假規定": """特休假依年資計算，到職滿半年給予三天，滿一年給予七天。特休假需在三天前提出申請。
病假一年以三十天為限，連續請病假超過三天需附醫院證明。事假一年以十四天為限，事假期間不支薪。""",
"加班與補休": """加班需事先經主管同意並於系統中申請。平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算。
員工也可以選擇以補休代替加班費，補休需在六個月內使用完畢，逾期將折算為加班費。""",
"資訊安全": """公司電腦禁止安裝未經資訊部核准的軟體。離開座位時必須鎖定螢幕。
密碼每九十天需更換一次，長度至少十二個字元，且需包含英文字母與數字。發現可疑郵件時，請直接轉寄給資訊部，不要點擊其中的連結。""",
}

# %% [markdown]
# 我們用員工手冊中請假規定這一段來測試：

# %%
text = HANDBOOK["請假規定"]
print(split_sentences(text))
for chunk in chunk_text(text, chunk_size=60):
    print(len(chunk), chunk)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ['特休假依年資計算，到職滿半年給予三天，滿一年給予七天。', '特休假需在三天前提出申請。', '病假一年以三十天為限，連續請病假超過三天需附醫院證明。', '事假一年以十四天為限，事假期間不支薪。']
# 40 特休假依年資計算，到職滿半年給予三天，滿一年給予七天。特休假需在三天前提出申請。
# 59 特休假需在三天前提出申請。病假一年以三十天為限，連續請病假超過三天需附醫院證明。事假一年以十四天為限，事假期間不支薪。
# ```
#
# ## 6.4 檢索、組合、生成：RAG 的三個步驟
#
# ## 6.5 程式碼實作與解析
#
# ### STEP 1：準備員工手冊
#
# 我們用一個字典來存放手冊，鍵是章節名稱，值是該章的內容。你也可以改成讀取自己的文字檔。

# %%
HANDBOOK = {
"上班與出勤": """公司採彈性上班制，核心工作時間為上午十點到下午四點。每日工作時數為八小時，午休一小時不計入工時。
員工每週可申請兩天遠端工作，需在前一個工作日下午五點前於系統中登記。連續遲到三次者，將由主管進行面談。""",
"請假規定": """特休假依年資計算，到職滿半年給予三天，滿一年給予七天。特休假需在三天前提出申請。
病假一年以三十天為限，連續請病假超過三天需附醫院證明。事假一年以十四天為限，事假期間不支薪。""",
"加班與補休": """加班需事先經主管同意並於系統中申請。平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算。
員工也可以選擇以補休代替加班費，補休需在六個月內使用完畢，逾期將折算為加班費。""",
"資訊安全": """公司電腦禁止安裝未經資訊部核准的軟體。離開座位時必須鎖定螢幕。
密碼每九十天需更換一次，長度至少十二個字元，且需包含英文字母與數字。發現可疑郵件時，請直接轉寄給資訊部，不要點擊其中的連結。""",
}

# %% [markdown]
# ### STEP 2：建立假的向量模型
#
# 和之前一樣，我們先用一個假的向量模型來測試整個流程。CharEmbedder 的做法非常簡單：統計每個字出現的次數，當作句子的向量，再正規化成長度 1。它完全不懂意思，只看字面，但它不需要下載任何模型，而且每次的結果都一樣。

# %%
class CharEmbedder:
    """假的向量模型：用字元出現次數當作向量，只用來測試流程"""
    def __init__(self, dim=512):
        self.dim = dim

    def encode(self, texts, instruction=None, batch_size=16):
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for ch in text:
                if ch.strip() and ch not in "，。、：；！？「」（）":
                    vectors[row, ord(ch) % self.dim] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-8)

# %% [markdown]
# ### STEP 3：建立 MiniRAG 類別
#
# 現在我們把檢索、組合、生成這三個步驟寫成一個類別，並加上儲存與讀取索引的功能：

# %%
import json

QUERY_INSTRUCTION = "Given an employee question, retrieve handbook passages that answer the question"

class MiniRAG:
    def __init__(self, embedder, llm=None, top_k=3):
        self.embedder = embedder
        self.llm = llm
        self.top_k = top_k
        self.chunks = []
        self.vectors = None

    def add_document(self, title, text, chunk_size=60):
        new_chunks = [{"source": title, "text": c} for c in chunk_text(text, chunk_size)]
        new_vectors = self.embedder.encode([c["text"] for c in new_chunks])
        self.chunks.extend(new_chunks)
        self.vectors = (new_vectors if self.vectors is None
                        else np.vstack([self.vectors, new_vectors]))
        return len(new_chunks)

    def retrieve(self, question):
        q = self.embedder.encode([question], instruction=QUERY_INSTRUCTION)[0]
        scores = self.vectors @ q
        top = np.argsort(scores)[::-1][:self.top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

    def build_prompt(self, question, hits):
        context = "\n\n".join(f"[{n}]（{h['source']}）{h['text']}"
                              for n, h in enumerate(hits, 1))
        system = ("你是公司的員工手冊小幫手。請只根據下方提供的參考資料回答，"
                  "並在句子後面用 [編號] 標註出處。如果參考資料中沒有答案，"
                  "請直接回答「手冊中沒有提到這件事」，不要自己猜測。")
        user = f"參考資料：\n{context}\n\n問題：{question}"
        return [{"role": "system", "content": system},
                {"role": "user", "content": user}]

    def ask(self, question):
        hits = self.retrieve(question)
        messages = self.build_prompt(question, hits)
        answer = self.llm.chat(messages, temperature=0, max_new_tokens=512)
        return answer, hits

    def save(self, path):
        np.save(path + ".npy", self.vectors)
        with open(path + ".json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def load(self, path):
        self.vectors = np.load(path + ".npy")
        with open(path + ".json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

# %% [markdown]
# ### STEP 4：建立索引並測試檢索
#
# 我們先用 CharEmbedder 建立索引，並問三個問題：兩個手冊中有答案、一個手冊中沒有。

# %%
rag = MiniRAG(CharEmbedder(), top_k=3)
for title, text in HANDBOOK.items():
    n = rag.add_document(title, text)
    print(f"{title}：切成 {n} 塊")
print(rag.vectors.shape)

for q in ["病假最多可以請幾天？", "密碼多久要換一次？", "公司有提供員工旅遊嗎？"]:
    print("問題：", q)
    for h in rag.retrieve(q):
        print(f"  {h['score']:.3f}｜{h['source']}｜{h['text'][:24]}…")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 上班與出勤：切成 3 塊
# 請假規定：切成 2 塊
# 加班與補休：切成 2 塊
# 資訊安全：切成 3 塊
# (10, 512)
# 問題： 病假最多可以請幾天？
#   0.535｜請假規定｜特休假需在三天前提出申請。病假一年以三十天為限，…
#   0.296｜請假規定｜特休假依年資計算，到職滿半年給予三天，滿一年給予…
#   0.202｜資訊安全｜密碼每九十天需更換一次，長度至少十二個字元，且需…
# 問題： 密碼多久要換一次？
#   0.257｜資訊安全｜密碼每九十天需更換一次，長度至少十二個字元，且需…
#   0.245｜資訊安全｜離開座位時必須鎖定螢幕。密碼每九十天需更換一次，…
#   0.131｜資訊安全｜公司電腦禁止安裝未經資訊部核准的軟體。離開座位時…
# 問題： 公司有提供員工旅遊嗎？
#   0.227｜上班與出勤｜每日工作時數為八小時，午休一小時不計入工時。員工…
#   0.196｜上班與出勤｜員工每週可申請兩天遠端工作，需在前一個工作日下午…
#   0.192｜上班與出勤｜公司採彈性上班制，核心工作時間為上午十點到下午四…
# ```
#
# ### STEP 5：檢查組合後的提示
#
# 在把檢索結果交給模型之前，我們先印出組合好的提示，確認模型會看到什麼。這次把 top_k 設為 2：

# %%
rag.top_k = 2
question = "病假最多可以請幾天？"
messages = rag.build_prompt(question, rag.retrieve(question))
print(messages[1]["content"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 參考資料：
# [1]（請假規定）特休假需在三天前提出申請。病假一年以三十天為限，連續請病假超過三天需附醫院證明。事假一年以十四天為限，事假期間不支薪。
#
# [2]（請假規定）特休假依年資計算，到職滿半年給予三天，滿一年給予七天。特休假需在三天前提出申請。
#
# 問題：病假最多可以請幾天？
# ```
#
# ### STEP 6：換上 Qwen3-Embedding 與 Qwen
#
# 流程確認無誤之後，我們把 CharEmbedder 換成真正的向量模型，並加上對話模型：

# %%
embedder = QwenEmbedder("Qwen/Qwen3-Embedding-0.6B")
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")

rag = MiniRAG(embedder, llm, top_k=3)
for title, text in HANDBOOK.items():
    rag.add_document(title, text)

for q in ["生病可以休幾天？要不要證明？", "我平日加班三小時，加班費怎麼算？", "公司有提供員工旅遊嗎？"]:
    answer, hits = rag.ask(q)
    print("問：", q)
    print("來源：", [f"{h['source']}({h['score']:.2f})" for h in hits])
    print("答：", answer, "\n")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 問： 生病可以休幾天？要不要證明？
# 來源： ['請假規定(0.68)', '請假規定(0.52)', '上班與出勤(0.31)']
# 答： 病假一年最多可以請三十天 [1]。如果連續請病假超過三天，需要附上醫院證明 [1]。
#
# 問： 我平日加班三小時，加班費怎麼算？
# 來源： ['加班與補休(0.63)', '加班與補休(0.47)', '上班與出勤(0.33)']
# 答： 平日加班的前兩小時以 1.34 倍計算，第三小時以 1.67 倍計算 [1]。加班需事先經主管同意並在系統中申請 [1]。
#
# 問： 公司有提供員工旅遊嗎？
# 來源： ['上班與出勤(0.29)', '請假規定(0.27)', '加班與補休(0.25)']
# 答： 手冊中沒有提到這件事。
# ```
#
# ### STEP 7：儲存與讀取索引
#
# 最後，把索引存成檔案。下次啟動程式時，只要讀取檔案就能直接使用，不必重新計算每一塊的向量：

# %%
rag.save("handbook_index")

new_rag = MiniRAG(embedder, llm)
new_rag.load("handbook_index")
print(new_rag.vectors.shape, len(new_rag.chunks))
print(new_rag.chunks[0])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# (10, 1024) 10
# {'source': '上班與出勤', 'text': '公司採彈性上班制，核心工作時間為上午十點到下午四點。每日工作時數為八小時，午休一小時不計入工時。'}
# ```
