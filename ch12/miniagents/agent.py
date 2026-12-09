# -*- coding: utf-8 -*-
"""miniagents.agent：Agent、Trace、RoleSpec 與 LLMWorker。"""
import json
import re
import time
from dataclasses import dataclass
from dataclasses import field
from .tools import execute_tool, format_tool_response, function_to_schema, parse_tool_calls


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


@dataclass
class RoleSpec:
    name: str
    goal: str
    inputs: str
    output_format: str
    rules: list = field(default_factory=list)


def render_role(spec):
    rules = "\n".join(f"- {r}" for r in spec.rules)
    return (f"你是團隊中的「{spec.name}」。\n"
            f"# 你的目標\n{spec.goal}\n"
            f"# 你會收到\n{spec.inputs}\n"
            f"# 輸出格式\n{spec.output_format}\n"
            f"# 規則\n{rules}")


class LLMWorker:
    def __init__(self, llm, spec, temperature=0.3, max_new_tokens=800):
        self.name = spec.name
        self.llm = llm
        self.system_prompt = render_role(spec)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def run(self, task):
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task}]
        reply = self.llm.chat(messages, temperature=self.temperature,
                              max_new_tokens=self.max_new_tokens)
        return {"status": "finished", "answer": reply, "trace": None}
