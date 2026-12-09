# -*- coding: utf-8 -*-
# 第 7 章　RAG 進階：向量資料庫與檢索優化
# 本檔與 ch07.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 7 章　RAG 進階：向量資料庫與檢索優化
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`rag6.py` 收錄了到第 6 章為止的定義。

# %%
from rag6 import *

# %% [markdown]
# ## 7.1 自己打造向量資料庫：儲存、搜尋與寫入硬碟
#
# 註記是這一節的重點。每一塊文字除了內容之外，還會帶著一些描述它的資訊，例如來自哪一章、是第幾塊。有了註記，我們就能只在第四章裡找，也能在回答時標註第四章第 2 塊這樣的出處。

# %%
import json, os
import numpy as np

class VectorStore:
    def __init__(self, embedder, instruction=None):
        self.embedder = embedder
        self.instruction = instruction
        self.records = []
        self.vectors = None

    def __len__(self):
        return len(self.records)

    def add(self, texts, metadatas):
        start = len(self.records)
        for i, (text, meta) in enumerate(zip(texts, metadatas)):
            self.records.append({"id": start + i, "text": text, **meta})
        new_vectors = self.embedder.encode(texts)
        self.vectors = (new_vectors if self.vectors is None
                        else np.vstack([self.vectors, new_vectors]))

    def search(self, query, top_k=5, where=None, min_score=None):
        if not self.records:
            return []
        q = self.embedder.encode([query], instruction=self.instruction)[0]
        scores = self.vectors @ q
        results = []
        for i in np.argsort(scores)[::-1]:
            rec = self.records[i]
            if where and any(rec.get(k) != v for k, v in where.items()):
                continue
            if min_score is not None and scores[i] < min_score:
                break
            results.append({**rec, "score": float(scores[i])})
            if len(results) == top_k:
                break
        return results

    def delete(self, where):
        keep = [i for i, r in enumerate(self.records)
                if not all(r.get(k) == v for k, v in where.items())]
        removed = len(self.records) - len(keep)
        self.records = [self.records[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else None
        return removed

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        np.save(os.path.join(folder, "vectors.npy"), self.vectors)
        with open(os.path.join(folder, "records.json"), "w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)

    def load(self, folder):
        self.vectors = np.load(os.path.join(folder, "vectors.npy"))
        with open(os.path.join(folder, "records.json"), "r", encoding="utf-8") as f:
            self.records = json.load(f)

# %% [markdown]
# > 書中在 7.5 節才列出這份資料。為了讓本節的範例可以直接執行，我們先在這裡建立它，內容與 7.5 節相同。

# %%
RULES = {
"第一章 請假": """學生請假需於事前透過校務系統提出，並經導師核准。
病假於返校後三日內補交證明即可，連續病假三日以上須附醫師診斷證明。
事假每學期合計不得超過七日，超過者須由家長到校說明。""",
"第二章 服裝儀容": """上學期間應穿著學校制服或運動服，週一升旗須穿著制服。
冬季可於制服外加穿素色外套。不得染髮，耳環以一對為限。""",
"第三章 手機使用": """上課期間手機應關機或設為靜音並收入書包。
經授課教師同意，可於課堂中使用手機查詢資料。
違規使用者，手機由教師暫時保管，於放學時歸還；同一學期違規三次者記警告一次。""",
"第四章 獎懲": """獎勵分為嘉獎、小功、大功；懲罰分為警告、小過、大過。
三次嘉獎等於一次小功，三次小功等於一次大功，警告、小過、大過之換算亦同。
學期累計滿三大過者，依規定辦理轉學輔導。""",
"第五章 考試": """段考每學期三次，缺考者須於三日內辦理補考申請。
因病缺考並附證明者，補考成績以實際分數計算；其他原因補考成績超過六十分者以六十分計。
考試作弊者該科以零分計算，並記小過一次。""",
}

# %% [markdown]
# 我們用一份虛構的校規 RULES 來測試，向量模型先使用 CharEmbedder：

# %%
store = VectorStore(CharEmbedder())
for chap, text in RULES.items():
    chunks = chunk_text(text, chunk_size=60)
    store.add(chunks, [{"source": chap, "chunk": i} for i in range(len(chunks))])
print(len(store), store.vectors.shape)
print(store.records[0])

for r in store.search("考試作弊會怎樣？", top_k=3):
    print(f"{r['score']:.3f}｜{r['source']}｜{r['text'][:22]}…")
print([r["source"] for r in store.search("考試作弊會怎樣？", top_k=3,
                                         where={"source": "第四章 獎懲"})])
print(len(store.search("考試作弊會怎樣？", top_k=10, min_score=0.25)))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 11 (11, 512)
# {'id': 0, 'text': '學生請假需於事前透過校務系統提出，並經導師核准。病假於返校後三日內補交證明即可，連續病假三日以上須附醫師診斷證明。', 'source': '第一章 請假', 'chunk': 0}
# 0.280｜第五章 考試｜因病缺考並附證明者，補考成績以實際分數計算；…
# 0.225｜第五章 考試｜段考每學期三次，缺考者須於三日內辦理補考申請…
# 0.211｜第五章 考試｜段考每學期三次，缺考者須於三日內辦理補考申請…
# ['第四章 獎懲', '第四章 獎懲', '第四章 獎懲']
# 1
# ```
#
# 五章校規共切成 11 塊，每一筆資料都帶有 id、source 與 chunk。加上 where 條件後，搜尋結果就只會來自第四章；加上 min_score=0.25 後，只有一筆的分數達到門檻。最後，我們測試刪除與存檔：

# %%
store.save("rules_db")
print(store.delete({"source": "第二章 服裝儀容"}), len(store), store.vectors.shape)

store = VectorStore(CharEmbedder())
store.load("rules_db")
print(len(store))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 1 10 (10, 512)
# 11
# ```
#
# ## 7.2 混合檢索：手寫 BM25 關鍵字搜尋並與向量結合
#
# 英文的單字之間有空格，但中文沒有。最簡單又不需要任何斷詞工具的做法，是使用雙字詞（Bigram）：把每兩個相鄰的字當成一個詞。小過、警告這類兩個字的詞剛好會被完整保留下來。

# %%
import math, re
from collections import Counter

PUNCT = re.compile(r"[\s，。、：；！？「」（）()\[\],.!?:;]")

def bigram_tokenize(text):
    chars = [c for c in PUNCT.sub("", text)]
    if len(chars) < 2:
        return chars
    return ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]

print(bigram_tokenize("手機可以帶進教室嗎？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ['手機', '機可', '可以', '以帶', '帶進', '進教', '教室', '室嗎']
# ```
#
# 雖然機可、以帶這些不是真正的詞，但它們很少出現在其他文件中，對分數的影響有限；而手機、教室這些真正有意義的詞則都被保留下來了。接著把公式寫成程式：

# %%
class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b

    def fit(self, docs):
        self.doc_tokens = [bigram_tokenize(d) for d in docs]
        self.doc_freqs = [Counter(t) for t in self.doc_tokens]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_lens) / len(self.doc_lens)
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(docs)
        self.idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}
        return self

    def scores(self, query):
        q_tokens = bigram_tokenize(query)
        result = []
        for freqs, length in zip(self.doc_freqs, self.doc_lens):
            s = 0.0
            for w in q_tokens:
                if w not in freqs:
                    continue
                tf = freqs[w]
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                s += self.idf[w] * tf * (self.k1 + 1) / norm
            result.append(s)
        return np.array(result)

# %% [markdown]
# fit() 負責事前準備：統計每份文件中每個詞的次數、每份文件的長度，以及每個詞的 IDF。其中 df.update(set(tokens)) 用 set() 去掉重複，是因為 IDF 要的是有多少份文件包含這個詞，而不是這個詞總共出現幾次。scores() 則對每一份文件，把問題中每個詞的分數加總起來。我們來搜尋記小過：

# %%
bm25 = BM25().fit([r["text"] for r in store.records])
scores = bm25.scores("記小過")
for i in np.argsort(scores)[::-1][:3]:
    print(f"{scores[i]:.3f}｜{store.records[i]['source']}｜{store.records[i]['text'][:22]}…")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 2.760｜第五章 考試｜因病缺考並附證明者，補考成績以實際分數計算；…
# 1.354｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 1.326｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# ```
#
# 一份文件在某個排名中排第 1 名，就得到 1/(k+1) 分，排第 2 名就得到 1/(k+2) 分，沒有出現就不得分，最後把各個排名的分數加總。k 通常設為 60，它的作用是讓第 1 名與第 2 名的差距不要太大，避免某一種檢索方式的第 1 名獨占結果。

# %%
def rrf_fuse(rankings, k=60):
    fused = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)

print(rrf_fuse([["A", "B", "C"], ["B", "D", "A"]]))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [('B', 0.03252247488101534), ('A', 0.032266458495966696), ('D', 0.016129032258064516), ('C', 0.015873015873015872)]
# ```
#
# B 在兩個排名中分別是第 2 名與第 1 名，A 則是第 1 名與第 3 名，兩者都在兩個排名中出現，所以分數遠高於只出現一次的 C 與 D。RRF 的想法是，兩種方法都認為重要的文件，比只有一種方法非常喜歡的文件更值得信任。最後，我們把向量檢索、BM25 與 RRF 包裝成一個 HybridRetriever：

# %%
class HybridRetriever:
    def __init__(self, store):
        self.store = store
        self.bm25 = BM25().fit([r["text"] for r in store.records])

    def search(self, query, top_k=5, candidates=10):
        vec_ids = [r["id"] for r in self.store.search(query, top_k=candidates)]
        bm25_scores = self.bm25.scores(query)
        bm25_ids = [self.store.records[i]["id"]
                    for i in np.argsort(bm25_scores)[::-1][:candidates]
                    if bm25_scores[i] > 0]
        fused = rrf_fuse([vec_ids, bm25_ids])[:top_k]
        by_id = {r["id"]: r for r in self.store.records}
        return [{**by_id[i], "rrf": round(s, 4)} for i, s in fused]

# %% [markdown]
# 比較一下只用向量與混合檢索對同一個問題的結果：

# %%
question = "記小過的情況有哪些？"
for r in store.search(question, top_k=4):
    print(f"{r['score']:.3f}｜{r['source']}｜{r['text'][:22]}…")
hybrid = HybridRetriever(store)
for r in hybrid.search(question, top_k=4):
    print(f"{r['rrf']:.4f}｜{r['source']}｜{r['text'][:22]}…")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 0.238｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 0.229｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 0.192｜第四章 獎懲｜三次嘉獎等於一次小功，三次小功等於一次大功，…
# 0.154｜第五章 考試｜因病缺考並附證明者，補考成績以實際分數計算；…
# 0.0325｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 0.0320｜第五章 考試｜因病缺考並附證明者，補考成績以實際分數計算；…
# 0.0320｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 0.0315｜第四章 獎懲｜三次嘉獎等於一次小功，三次小功等於一次大功，…
# ```
#
# ## 7.3 重新排序（Rerank）與引用來源：使用 Qwen3-Reranker
#
# 這個做法你應該很熟悉，它就是生成文字時用到的 logits[0, -1, :]，只是我們不取分數最高的 Token，而是只比較 yes 與 no 這兩個 Token。

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM

RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
                 "the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
                 "<|im_end|>\n<|im_start|>user\n")
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

class QwenReranker:
    def __init__(self, model_name="Qwen/Qwen3-Reranker-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto",
                                                          device_map="auto")
        self.model.eval()
        self.yes_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.tokenizer.convert_tokens_to_ids("no")

    def score(self, query, docs, instruction, batch_size=8):
        texts = [RERANK_PREFIX
                 + f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {d}"
                 + RERANK_SUFFIX for d in docs]
        scores = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                   max_length=8192, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                logits = self.model(**batch).logits[:, -1, :]
            pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1)
            probs = torch.softmax(pair.float(), dim=1)[:, 1]
            scores.extend(probs.cpu().tolist())
        return scores

# %% [markdown]
# 和之前一樣，我們也為重新排序準備一個假的版本，用問題與文件有多少比例的雙字詞重疊當作分數，再寫一個通用的 rerank() 函數：

# %%
class OverlapReranker:
    """假的重新排序模型：用雙字詞重疊比例當作分數，只用來測試流程"""
    def score(self, query, docs, instruction=None):
        q = set(bigram_tokenize(query))
        return [len(q & set(bigram_tokenize(d))) / max(len(q), 1) for d in docs]

def rerank(reranker, query, hits, instruction, top_n=3, min_score=0.0):
    scores = reranker.score(query, [h["text"] for h in hits], instruction)
    ranked = sorted(zip(hits, scores), key=lambda x: x[1], reverse=True)
    return [{**h, "rerank": round(s, 3)} for h, s in ranked if s >= min_score][:top_n]

RERANK_INSTRUCTION = "Given a student's question, judge whether the school rule passage helps answer it"
hits = hybrid.search(question, top_k=6)
for r in rerank(OverlapReranker(), question, hits, RERANK_INSTRUCTION, top_n=3):
    print(f"{r['rerank']:.3f}｜{r['source']}｜{r['text'][:22]}…")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 0.250｜第五章 考試｜因病缺考並附證明者，補考成績以實際分數計算；…
# 0.125｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# 0.125｜第四章 獎懲｜獎勵分為嘉獎、小功、大功；懲罰分為警告、小過…
# ```
#
# ## 7.4 把 RAG 包裝成 Agent 的工具
#
# 要把 RAG 變成工具，我們需要一個符合工具規定的函數：有型別提示、有說明文件。但這個函數需要用到 retriever 與 reranker，我們又不希望把它們寫成工具的參數（模型不應該知道這些細節）。這時就可以使用 Python 的閉包（Closure）：在一個函數裡面定義另一個函數，內層函數可以使用外層函數的變數。

# %%
def make_search_tool(retriever, reranker, top_n=3, min_score=0.1):
    def search_rules(query: str):
        """搜尋校規條文，回傳最相關的條文與出處編號
        query: 要搜尋的內容，例如 上課 使用手機 違規
        """
        hits = retriever.search(query, top_k=8)
        best = rerank(reranker, query, hits, RERANK_INSTRUCTION,
                      top_n=top_n, min_score=min_score)
        if not best:
            return {"message": "校規中找不到相關條文"}
        return [{"ref": f"{h['source']}-{h['chunk'] + 1}", "text": h["text"]} for h in best]
    return search_rules

# %% [markdown]
# ## 7.5 程式碼實作與解析
#
# ### STEP 1：準備校規
#
# STEP 1：準備校規

# %%
RULES = {
"第一章 請假": """學生請假需於事前透過校務系統提出，並經導師核准。
病假於返校後三日內補交證明即可，連續病假三日以上須附醫師診斷證明。
事假每學期合計不得超過七日，超過者須由家長到校說明。""",
"第二章 服裝儀容": """上學期間應穿著學校制服或運動服，週一升旗須穿著制服。
冬季可於制服外加穿素色外套。不得染髮，耳環以一對為限。""",
"第三章 手機使用": """上課期間手機應關機或設為靜音並收入書包。
經授課教師同意，可於課堂中使用手機查詢資料。
違規使用者，手機由教師暫時保管，於放學時歸還；同一學期違規三次者記警告一次。""",
"第四章 獎懲": """獎勵分為嘉獎、小功、大功；懲罰分為警告、小過、大過。
三次嘉獎等於一次小功，三次小功等於一次大功，警告、小過、大過之換算亦同。
學期累計滿三大過者，依規定辦理轉學輔導。""",
"第五章 考試": """段考每學期三次，缺考者須於三日內辦理補考申請。
因病缺考並附證明者，補考成績以實際分數計算；其他原因補考成績超過六十分者以六十分計。
考試作弊者該科以零分計算，並記小過一次。""",
}

# %% [markdown]
# ### STEP 2：建立資料庫與檢索器
#
# 我們先用假的向量模型與假的重新排序模型把整個流程串起來：

# %%
store = VectorStore(CharEmbedder())
for chap, text in RULES.items():
    chunks = chunk_text(text, chunk_size=60)
    store.add(chunks, [{"source": chap, "chunk": i} for i in range(len(chunks))])

retriever = HybridRetriever(store)
search_rules = make_search_tool(retriever, OverlapReranker())
print(json.dumps(function_to_schema(search_rules), ensure_ascii=False))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {"name": "search_rules", "description": "搜尋校規條文，回傳最相關的條文與出處編號", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "要搜尋的內容，例如 上課 使用手機 違規"}}, "required": ["query"]}}
# ```
#
# ### STEP 3：先單獨測試工具
#
# 在把工具交給 Agent 之前，我們先自己呼叫幾次，確認它的回傳值符合預期：

# %%
print(search_rules("上課 使用手機 違規"))
print(search_rules("警告 換算 小過"))
print(search_rules("營養午餐菜單"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [{'ref': '第三章 手機使用-2', 'text': '經授課教師同意，可於課堂中使用手機查詢資料。違規使用者，手機由教師暫時保管，於放學時歸還；同一學期違規三次者記警告一次。'}, {'ref': '第三章 手機使用-1', 'text': '上課期間手機應關機或設為靜音並收入書包。經授課教師同意，可於課堂中使用手機查詢資料。'}]
# [{'ref': '第四章 獎懲-2', 'text': '獎勵分為嘉獎、小功、大功；懲罰分為警告、小過、大過。三次嘉獎等於一次小功，三次小功等於一次大功，警告、小過、大過之換算亦同。'}, {'ref': '第四章 獎懲-3', 'text': '三次嘉獎等於一次小功，三次小功等於一次大功，警告、小過、大過之換算亦同。學期累計滿三大過者，依規定辦理轉學輔導。'}, {'ref': '第四章 獎懲-1', 'text': '獎勵分為嘉獎、小功、大功；懲罰分為警告、小過、大過。'}]
# {'message': '校規中找不到相關條文'}
# ```
#
# ### STEP 4：組合 Agent，並用劇本測試
#
# 現在我們為 Agent 撰寫角色提示。除了說明它的身分之外，還加上了三條規則，要求它回答前必須先查、只能根據查到的條文回答並標註出處，並說明查不到時該怎麼回應。接著用一份劇本模擬先查手機規定、再查獎懲換算的過程：

# %%
ROLE = """你是晨曦高中的校規問答助理。回答前必須先用 search_rules 查詢校規，
只能根據查到的條文回答，並在句子後面用【出處編號】標註，例如【第一章 請假-1】。
如果查不到相關條文，請回答「校規中沒有相關規定，建議詢問學務處」。"""

script = [
    '思考：先查上課使用手機違規的規定。\n<tool_call>\n'
    '{"name": "search_rules", "arguments": {"query": "上課 使用手機 違規"}}\n</tool_call>',
    '思考：違規三次記警告一次，接著查警告和小過怎麼換算。\n<tool_call>\n'
    '{"name": "search_rules", "arguments": {"query": "警告 換算 小過"}}\n</tool_call>',
    '思考：資料都有了。\n最終答案：同一學期上課違規使用手機三次，會記警告一次【第三章 手機使用-2】，'
    '還不是小過。依照獎懲的換算，要累積三次警告才等於一次小過【第四章 獎懲-2】。',
]
agent = Agent("校規問答助理", ScriptLLM(script), [search_rules], ROLE)
result = agent.run("上課玩手機被抓三次會怎樣？那這樣等於一支小過嗎？")
print(result["status"])
result["trace"].show()

# %% [markdown]
# 書中的執行結果：
#
# ```text
# finished
# ===== 校規問答助理 的執行紀錄 =====
# 任務：上課玩手機被抓三次會怎樣？那這樣等於一支小過嗎？
# --- 第 1 步（0.0 秒）---
# 思考：先查上課使用手機違規的規定。
# 行動：search_rules({'query': '上課 使用手機 違規'})
# 觀察：{'result': [{'ref': '第三章 手機使用-2', 'text': '經授課教師同意，…同一學期違規三次者記警告一次。'}, {'ref': '第三章 手機使用-1', ...}]}
# --- 第 2 步（0.0 秒）---
# 思考：違規三次記警告一次，接著查警告和小過怎麼換算。
# 行動：search_rules({'query': '警告 換算 小過'})
# 觀察：{'result': [{'ref': '第四章 獎懲-2', 'text': '獎勵分為嘉獎、…警告、小過、大過之換算亦同。'}, ...]}
# --- 第 3 步（0.0 秒）---
# 思考：資料都有了。
# 最終答案：同一學期上課違規使用手機三次，會記警告一次【第三章 手機使用-2】，還不是小過。依照獎懲的換算，要累積三次警告才等於一次小過【第四章 獎懲-2】。
# ```
#
# ### STEP 5：換上真正的模型
#
# 最後，我們把三個假的元件全部換成 Qwen 系列：向量模型用 Qwen3-Embedding、重新排序用 Qwen3-Reranker、Agent 使用的模型是 Qwen3-4B-Instruct。由於三個模型同時載入會佔用較多顯存，如果你的顯示卡不夠大，可以把模型換成 Qwen3-1.7B。

# %%
EMBED_INSTRUCTION = "Given a student's question, retrieve school rule passages that answer it"
store = VectorStore(QwenEmbedder("Qwen/Qwen3-Embedding-0.6B"), instruction=EMBED_INSTRUCTION)
for chap, text in RULES.items():
    chunks = chunk_text(text, chunk_size=60)
    store.add(chunks, [{"source": chap, "chunk": i} for i in range(len(chunks))])
store.save("rules_db")

retriever = HybridRetriever(store)
search_rules = make_search_tool(retriever, QwenReranker("Qwen/Qwen3-Reranker-0.6B"),
                                min_score=0.3)
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
agent = Agent("校規問答助理", llm, [search_rules], ROLE)

for q in ["上課玩手機被抓三次會怎樣？那這樣等於一支小過嗎？",
          "我感冒缺考，補考會被打折嗎？",
          "學校的營養午餐一個月多少錢？"]:
    result = agent.run(q)
    print("問：", q)
    print("答：", result["answer"], f"（{len(result['trace'].steps)} 步）\n")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 問： 上課玩手機被抓三次會怎樣？那這樣等於一支小過嗎？
# 答： 同一學期違規使用手機三次會記警告一次【第三章 手機使用-2】。這還不等於小過，三次警告才等於一次小過【第四章 獎懲-2】。（3 步）
#
# 問： 我感冒缺考，補考會被打折嗎？
# 答： 如果你是因病缺考並附上證明，補考成績會以實際分數計算，不會打折【第五章 考試-2】。請記得在三日內辦理補考申請【第五章 考試-1】。（2 步）
#
# 問： 學校的營養午餐一個月多少錢？
# 答： 校規中沒有相關規定，建議詢問學務處。（2 步）
# ```
