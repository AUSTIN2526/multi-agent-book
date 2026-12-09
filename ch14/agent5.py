# -*- coding: utf-8 -*-
"""第 5 章：ReAct 與 Agent 類別

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from agent5 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
from tools4 import *


REACT_RULES = """# 工作方式
你必須一步一步完成任務。每次回覆都要先寫一行「思考：」，說明你目前知道什麼、下一步要做什麼。
接著只能二選一：
1. 需要資料或計算時：輸出一個或多個 <tool_call>，然後停止，等待工具結果。
2. 已經可以回答時：輸出「最終答案：」，後面接給使用者的完整回答。
不要自己編造工具結果，所有數字都必須來自工具。"""


def build_react_prompt(role_prompt, tools):
    tool_text = "\n".join(
        json.dumps(function_to_schema(t), ensure_ascii=False) for t in tools
    )
    return f"""{role_prompt}

# 工具
<tools>
{tool_text}
</tools>
呼叫工具的格式：
<tool_call>
{{"name": "工具名稱", "arguments": {{"參數名稱": "參數值"}}}}
</tool_call>

{REACT_RULES}"""


THOUGHT_PATTERN = re.compile(r"思考[:：]\s*(.*?)(?=<tool_call>|最終答案[:：]|$)", re.DOTALL)


FINAL_PATTERN = re.compile(r"最終答案[:：]\s*(.*)", re.DOTALL)


def parse_step(text):
    thought_match = THOUGHT_PATTERN.search(text)
    final_match = FINAL_PATTERN.search(text)
    calls, errors = parse_tool_calls(text)
    return {
        "thought": thought_match.group(1).strip() if thought_match else "",
        "calls": calls,
        "errors": errors,
        "final": final_match.group(1).strip() if final_match else None,
    }


class Trace:
    def __init__(self, agent_name, task):
        self.agent_name = agent_name
        self.task = task
        self.steps = []

    def add(self, **record):
        record["step"] = len(self.steps) + 1
        self.steps.append(record)

    def show(self):
        print(f"===== {self.agent_name} 的執行紀錄 =====")
        print(f"任務：{self.task}")
        for s in self.steps:
            print(f"--- 第 {s['step']} 步（{s['seconds']:.1f} 秒）---")
            if s.get("thought"):
                print(f"思考：{s['thought']}")
            for call, obs in zip(s.get("calls", []), s.get("observations", [])):
                print(f"行動：{call['name']}({call['arguments']})")
                print(f"觀察：{obs}")
            if s.get("note"):
                print(f"備註：{s['note']}")
            if s.get("final"):
                print(f"最終答案：{s['final']}")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"agent": self.agent_name, "task": self.task,
                       "steps": self.steps}, f, ensure_ascii=False, indent=2)


POLICY = {
    "住宿": "每晚上限新台幣 2,500 元，超過部分自付",
    "餐費": "每日上限新台幣 600 元",
    "交通": "高鐵、捷運與計程車可實報實銷，需附收據",
}


RATES = {"JPY": 0.21, "USD": 32.0, "EUR": 35.0}


def lookup_policy(item: str):
    """查詢公司的差旅報帳規定
    item: 費用類別，只能是 住宿、餐費、交通 其中之一
    """
    if item not in POLICY:
        return {"error": f"沒有「{item}」的規定", "available": list(POLICY)}
    return {"item": item, "rule": POLICY[item]}


def convert_currency(amount: float, currency: str):
    """把外幣換算成新台幣（使用本書的範例匯率）
    amount: 外幣金額
    currency: 幣別代碼，例如 JPY、USD、EUR
    """
    currency = currency.upper()
    if currency not in RATES:
        return {"error": f"不支援的幣別 {currency}", "available": list(RATES)}
    return {"twd": round(amount * RATES[currency], 2), "rate": RATES[currency]}


FORMAT_REMINDER = "請依照格式回覆：先寫「思考：」，再輸出 <tool_call> 或「最終答案：」。"


class Agent:
    def __init__(self, name, llm, tools, role_prompt, max_steps=6, max_repeat=2):
        self.name = name
        self.llm = llm
        self.registry = {t.__name__: t for t in tools}
        self.system_prompt = build_react_prompt(role_prompt, tools)
        self.max_steps = max_steps
        self.max_repeat = max_repeat

    def run(self, task):
        trace = Trace(self.name, task)
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task}]
        seen = {}
        for _ in range(self.max_steps):
            start = time.perf_counter()
            reply = self.llm.chat(messages, temperature=0, max_new_tokens=512)
            step = parse_step(reply)
            messages.append({"role": "assistant", "content": reply})

            # 停止條件一：得到最終答案
            if step["final"] is not None and not step["calls"]:
                trace.add(thought=step["thought"], final=step["final"],
                          seconds=time.perf_counter() - start)
                return {"status": "finished", "answer": step["final"], "trace": trace}

            # 格式錯誤：提醒後進入下一步
            if not step["calls"]:
                note = "格式錯誤：" + ("；".join(step["errors"])
                                     or "沒有工具呼叫也沒有最終答案")
                messages.append({"role": "user", "content": FORMAT_REMINDER})
                trace.add(thought=step["thought"], note=note,
                          seconds=time.perf_counter() - start)
                continue

            # 停止條件三：重複相同的行動
            key = json.dumps(step["calls"], ensure_ascii=False, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > self.max_repeat:
                trace.add(thought=step["thought"], calls=step["calls"], observations=[],
                          note="重複相同的行動，強制停止",
                          seconds=time.perf_counter() - start)
                return {"status": "repeated", "answer": None, "trace": trace}

            observations, responses = [], []
            for call in step["calls"]:
                output = execute_tool(self.registry, call)
                observations.append(output)
                responses.append(format_tool_response(call, output))
            messages.append({"role": "user", "content": "\n".join(responses)})
            trace.add(thought=step["thought"], calls=step["calls"],
                      observations=observations, seconds=time.perf_counter() - start)

        # 停止條件二：達到最大步數
        return {"status": "max_steps", "answer": None, "trace": trace}


ROLE = "你是一位公司的出差費用助理，負責幫同事計算可以報帳的金額。"


TOOLS = [calculator, convert_currency, lookup_policy]
