# -*- coding: utf-8 -*-
"""第 6 章：RAG 基礎

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from rag6 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import re
import json
from agent5 import *


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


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
