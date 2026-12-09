# -*- coding: utf-8 -*-
"""第 3 章：記憶與上下文管理

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from assistant3 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json, os
from transformers import AutoTokenizer
import os
from classifier2 import *


class ChatSession:
    def __init__(self, llm, system_prompt):
        self.llm = llm
        self.system = {"role": "system", "content": system_prompt}
        self.history = []

    def build_messages(self):
        return [self.system] + self.history

    def ask(self, user_text):
        self.history.append({"role": "user", "content": user_text})
        reply = self.llm.chat(self.build_messages())
        self.history.append({"role": "assistant", "content": reply})
        return reply


def count_tokens(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    return len(tokenizer.encode(text))


class WindowSession(ChatSession):
    def __init__(self, llm, system_prompt, max_turns=3):
        super().__init__(llm, system_prompt)
        self.max_turns = max_turns

    def build_messages(self):
        recent = self.history[-(self.max_turns * 2 + 1):]
        return [self.system] + recent


SUMMARY_PROMPT = """你是一位對話記錄員。請把以下對話濃縮成一段摘要，
保留使用者的姓名、目標、偏好與尚未完成的事項，不超過 100 字。"""


class SummarySession(ChatSession):
    def __init__(self, llm, system_prompt, tokenizer,
                 max_tokens=1500, keep_turns=2):
        super().__init__(llm, system_prompt)
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.keep_turns = keep_turns
        self.summary = ""

    def build_messages(self):
        system_text = self.system["content"]
        if self.summary:
            system_text += f"\n\n【先前對話摘要】{self.summary}"
        return [{"role": "system", "content": system_text}] + self.history

    def compress(self):
        keep = self.keep_turns * 2
        old, self.history = self.history[:-keep], self.history[-keep:]
        dialog = "\n".join(f"{m['role']}：{m['content']}" for m in old)
        if self.summary:
            dialog = f"舊摘要：{self.summary}\n{dialog}"
        self.summary = self.llm.chat(
            [{"role": "system", "content": SUMMARY_PROMPT},
             {"role": "user", "content": dialog}],
            temperature=0, max_new_tokens=200,
        )

    def ask(self, user_text):
        reply = super().ask(user_text)
        too_long = count_tokens(self.tokenizer, self.build_messages()) > self.max_tokens
        if too_long and len(self.history) > self.keep_turns * 2:
            self.compress()
        return reply


class LongTermMemory:
    def __init__(self, path):
        self.path = path
        self.facts = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.facts = json.load(f)

    def add(self, new_facts):
        for fact in new_facts:
            if fact not in self.facts:
                self.facts.append(fact)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.facts, f, ensure_ascii=False, indent=2)

    def as_text(self):
        return "\n".join(f"- {fact}" for fact in self.facts)


class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, temperature=0.7, max_new_tokens=512):
        self.calls.append(messages)
        system = messages[0]["content"]
        if system.startswith("你是一位對話記錄員"):
            return "使用者叫小明，正在準備多益考試。"
        if system.startswith("你是一位記憶管理員"):
            return '["使用者叫小明", "使用者喜歡用表格整理重點"]'
        return f"（第 {len(self.calls)} 次回覆）"


EXTRACT_PROMPT = """你是一位記憶管理員。請從使用者的訊息中擷取「值得長期記住的事實」，
例如姓名、學習目標、程度、偏好的學習方式。
只輸出 JSON 字串陣列，例如 ["使用者叫小華", "使用者喜歡看例句"]。
如果沒有值得記住的事實，請輸出 []。"""


def extract_facts(llm, user_text):
    raw = llm.chat(
        [{"role": "system", "content": EXTRACT_PROMPT},
         {"role": "user", "content": user_text}],
        temperature=0, max_new_tokens=128,
    )
    try:
        facts = parse_json(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, list):
        return []
    return [f for f in facts if isinstance(f, str) and f.strip()]


class ReplyLLM:
    def __init__(self, reply):
        self.reply = reply
    def chat(self, messages, **kwargs):
        return self.reply


TUTOR_PROMPT = "你是一位親切的英文學習助理，請用繁體中文回答，並依照使用者的程度與喜好調整說明方式。"


class StudyAssistant(SummarySession):
    def __init__(self, llm, tokenizer, memory_path, max_tokens=1500):
        super().__init__(llm, TUTOR_PROMPT, tokenizer, max_tokens=max_tokens)
        self.memory = LongTermMemory(memory_path)

    def build_messages(self):
        messages = super().build_messages()
        if self.memory.facts:
            messages[0]["content"] += "\n\n【關於使用者的長期記憶】\n" + self.memory.as_text()
        return messages

    def ask(self, user_text):
        reply = super().ask(user_text)
        new_facts = extract_facts(self.llm, user_text)
        if new_facts:
            self.memory.add(new_facts)
            print(f"  （記住了：{new_facts}）")
        return reply
