# -*- coding: utf-8 -*-
"""第 8 章：多 Agent 架構與流水線

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from team8 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json
from dataclasses import dataclass, field
import time
from rag7 import *


ROUTER_PROMPT = """你是客服總機，負責把問題轉給最適合的同事。
可選的同事如下：
{options}
只輸出 JSON：{{"route": "同事名稱", "reason": "一句話理由"}}"""


def route(llm, question, routes, default):
    options = "\n".join(f"- {name}：{desc}" for name, desc in routes.items())
    raw = llm.chat([{"role": "system", "content": ROUTER_PROMPT.format(options=options)},
                    {"role": "user", "content": question}],
                   temperature=0, max_new_tokens=100)
    try:
        choice = json.loads(raw.strip().strip("`").removeprefix("json").strip())
    except json.JSONDecodeError:
        return default, "無法解析，交給預設同事"
    if not isinstance(choice, dict) or choice.get("route") not in routes:
        return default, "選擇不在名單中，交給預設同事"
    return choice["route"], choice.get("reason", "")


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


RESEARCHER = RoleSpec(
    name="研究者",
    goal="根據主題，用 search_handbook 工具查出員工手冊中所有相關規定，整理成重點事實清單。",
    inputs="一個文章主題。",
    output_format="最終答案為條列式的事實清單，每一點後面用【章節名稱】標註出處。",
    rules=["只能寫手冊中查得到的內容，不要加入自己的意見",
           "至少查詢兩次，涵蓋主題的不同面向"],
)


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


WRITER = RoleSpec(
    name="撰稿者",
    goal="把研究筆記改寫成一篇給新進員工看的短文。",
    inputs="文章主題與研究者整理的事實清單。",
    output_format="一篇約 200 字的短文，使用親切的語氣，最後保留出處標註。",
    rules=["只能使用研究筆記中的事實，不可以新增任何數字或規定",
           "不要使用條列，寫成兩到三段文字"],
)


EDITOR = RoleSpec(
    name="編輯",
    goal="逐句比對短文與研究筆記，找出與筆記不符或筆記中沒有的內容。",
    inputs="研究筆記與撰稿者的短文。",
    output_format='只輸出 JSON：{"verdict": "通過" 或 "需修改", "issues": ["問題描述"], '
                  '"final": "修正後的完整短文"}',
    rules=["數字與天數必須和研究筆記完全一致",
           "沒有問題時 issues 為空串列，final 直接放原文"],
)


class Pipeline:
    def __init__(self, stages):
        self.stages = stages

    def run(self, task, verbose=True):
        outputs = {"task": task}
        log = []
        for member, template in self.stages:
            stage_input = template.format(**outputs)
            start = time.perf_counter()
            result = member.run(stage_input)
            seconds = time.perf_counter() - start
            log.append({"member": member.name, "input": stage_input,
                        "status": result["status"], "output": result["answer"],
                        "seconds": round(seconds, 2)})
            if verbose:
                print(f"[{member.name}] {result['status']}，{seconds:.1f} 秒，"
                      f"輸出 {len(result['answer'] or '')} 字")
            if result["status"] != "finished":
                return {"status": f"stopped_at:{member.name}", "outputs": outputs, "log": log}
            outputs[member.name] = result["answer"]
        return {"status": "finished", "outputs": outputs, "log": log}


class FailingMember:
    name = "研究者"
    def run(self, task):
        return {"status": "max_steps", "answer": None, "trace": None}
