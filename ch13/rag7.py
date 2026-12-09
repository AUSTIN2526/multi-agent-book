# -*- coding: utf-8 -*-
"""第 7 章：向量資料庫、混合檢索與重新排序

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from rag7 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json, os
import numpy as np
import math, re
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from rag6 import *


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


PUNCT = re.compile(r"[\s，。、：；！？「」（）()\[\],.!?:;]")


def bigram_tokenize(text):
    chars = [c for c in PUNCT.sub("", text)]
    if len(chars) < 2:
        return chars
    return ["".join(chars[i:i + 2]) for i in range(len(chars) - 1)]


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


def rrf_fuse(rankings, k=60):
    fused = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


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


ROLE = """你是晨曦高中的校規問答助理。回答前必須先用 search_rules 查詢校規，
只能根據查到的條文回答，並在句子後面用【出處編號】標註，例如【第一章 請假-1】。
如果查不到相關條文，請回答「校規中沒有相關規定，建議詢問學務處」。"""


EMBED_INSTRUCTION = "Given a student's question, retrieve school rule passages that answer it"
