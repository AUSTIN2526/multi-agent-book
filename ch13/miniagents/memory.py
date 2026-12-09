# -*- coding: utf-8 -*-
"""miniagents.memory：對話記憶與長期記憶。"""
import json
import os
from .utils import parse_json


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
