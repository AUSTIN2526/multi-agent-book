# -*- coding: utf-8 -*-
"""第 4 章：工具呼叫

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from tools4 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import ast, operator
import inspect, json
import re
from assistant3 import *


INVENTORY = {
    "無線滑鼠": {"price": 590, "stock": 12},
    "機械鍵盤": {"price": 2490, "stock": 0},
    "USB-C 充電線": {"price": 290, "stock": 35},
}


def check_stock(product: str):
    """查詢商品的價格與庫存數量
    product: 商品名稱，例如 無線滑鼠
    """
    if product not in INVENTORY:
        return {"error": f"找不到商品「{product}」", "available": list(INVENTORY)}
    return {"product": product, **INVENTORY[product]}


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def safe_eval(node):
    if isinstance(node, ast.Expression):
        return safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("只允許數字與 + - * / ** 運算")


def calculator(expression: str):
    """計算數學算式，支援 + - * / ** 與括號
    expression: 要計算的算式，例如 (120 + 80) * 0.9
    """
    tree = ast.parse(expression, mode="eval")
    return safe_eval(tree)


TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}


def function_to_schema(func):
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""
    lines = doc.splitlines()
    description = lines[0] if lines else ""
    param_docs = {}
    for line in lines[1:]:
        if ":" in line:
            name, text = line.split(":", 1)
            param_docs[name.strip()] = text.strip()
    properties, required = {}, []
    for name, param in sig.parameters.items():
        properties[name] = {
            "type": TYPE_MAP.get(param.annotation, "string"),
            "description": param_docs.get(name, ""),
        }
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "name": func.__name__,
        "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required},
    }


def build_tool_prompt(base_prompt, tools):
    tool_text = "\n".join(
        json.dumps(function_to_schema(t), ensure_ascii=False) for t in tools
    )
    return f"""{base_prompt}

# 工具
你可以呼叫以下工具來協助回答，每個工具的說明都寫在 <tools></tools> 之中：
<tools>
{tool_text}
</tools>

如果需要使用工具，請只輸出下列格式，可以一次呼叫多個工具：
<tool_call>
{{"name": "工具名稱", "arguments": {{"參數名稱": "參數值"}}}}
</tool_call>
拿到工具結果後，再用繁體中文回答使用者。如果不需要工具，就直接回答。"""


TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_tool_calls(text):
    calls, errors = [], []
    for raw in TOOL_CALL_PATTERN.findall(text):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            errors.append(f"無法解析的工具呼叫：{raw}")
            continue
        if not isinstance(data, dict) or "name" not in data:
            errors.append(f"缺少 name 欄位：{raw}")
            continue
        args = data.get("arguments", {})
        if not isinstance(args, dict):
            errors.append(f"arguments 必須是物件：{raw}")
            continue
        calls.append({"name": data["name"], "arguments": args})
    return calls, errors


def execute_tool(registry, call):
    func = registry.get(call["name"])
    if func is None:
        return {"error": f"沒有名為 {call['name']} 的工具，可用工具：{list(registry)}"}
    try:
        return {"result": func(**call["arguments"])}
    except TypeError as e:
        return {"error": f"參數錯誤：{e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def format_tool_response(call, output):
    payload = {"name": call["name"], **output}
    return "<tool_response>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_response>"


class ToolAssistant:
    def __init__(self, llm, tools, base_prompt="你是一位生活小幫手。", max_rounds=5):
        self.llm = llm
        self.registry = {t.__name__: t for t in tools}
        self.system_prompt = build_tool_prompt(base_prompt, tools)
        self.max_rounds = max_rounds

    def run(self, user_text, verbose=True):
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_text}]
        for round_id in range(1, self.max_rounds + 1):
            reply = self.llm.chat(messages, temperature=0, max_new_tokens=512)
            calls, errors = parse_tool_calls(reply)
            if not calls and not errors:
                return reply
            messages.append({"role": "assistant", "content": reply})
            responses = []
            for call in calls:
                output = execute_tool(self.registry, call)
                if verbose:
                    print(f"[第 {round_id} 輪] 呼叫 {call['name']}({call['arguments']}) → {output}")
                responses.append(format_tool_response(call, output))
            for err in errors:
                if verbose:
                    print(f"[第 {round_id} 輪] 格式錯誤：{err}")
                responses.append("<tool_response>\n"
                                 + json.dumps({"error": err}, ensure_ascii=False)
                                 + "\n</tool_response>")
            messages.append({"role": "user", "content": "\n".join(responses)})
        return "抱歉，這個問題需要的步驟太多，我暫時無法完成。"


class ScriptLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)
