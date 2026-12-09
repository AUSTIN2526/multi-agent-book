# -*- coding: utf-8 -*-
"""miniagents.utils：小工具：從模型回覆中解析 JSON。"""
import json


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    return json.loads(text)
