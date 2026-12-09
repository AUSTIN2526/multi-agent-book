# -*- coding: utf-8 -*-
"""miniagents.rag：向量、切塊、混合檢索與重新排序。"""
import json
import math
import numpy as np
import os
import re
import torch
import torch.nn.functional as F
from collections import Counter
from transformers import AutoModel
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer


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
