# -*- coding: utf-8 -*-
"""miniagents.tools：工具描述、工具呼叫的解析與執行。"""
import ast
import inspect
import json
import operator
import re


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
