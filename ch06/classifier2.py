# -*- coding: utf-8 -*-
"""第 2 章：提示設計與結構化輸出

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from classifier2 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json
from qwen_llm import *


MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"


CLASSIFY_PROMPT = """你是一位電商客服主管，負責將顧客訊息分類。
請閱讀顧客訊息，並只輸出 JSON，不要輸出任何其他文字。

JSON 格式如下：
{"category": "退貨" 或 "物流" 或 "付款" 或 "其他",
 "urgency": "高" 或 "中" 或 "低",
 "reason": "一句話說明判斷理由"}

範例：
顧客訊息：我的包裹已經五天了還沒到
輸出：{"category": "物流", "urgency": "中", "reason": "顧客詢問包裹配送進度"}
"""


VALID_CATEGORIES = {"退貨", "物流", "付款", "其他"}


VALID_URGENCY = {"高", "中", "低"}


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    return json.loads(text)
