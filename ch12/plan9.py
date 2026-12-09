# -*- coding: utf-8 -*-
"""第 9 章：任務拆解與主管 Agent

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from plan9 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
from team8 import *


PLANNER_PROMPT = """你是團隊主管，負責把使用者的任務拆成幾個小任務，並分派給合適的成員。
# 團隊成員
{roster}
# 輸出格式
只輸出 JSON：
{{"tasks": [{{"id": "t1", "member": "成員名稱", "instruction": "具體的工作說明", "depends_on": []}}]}}
# 規則
- 每個小任務只交給一位成員，instruction 要寫清楚該做什麼、要交出什麼
- depends_on 列出必須先完成的任務 id，沒有就寫 []
- 小任務數量不超過 {max_tasks} 個"""


def validate_plan(plan, members, max_tasks=6):
    errors = []
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list) or not plan["tasks"]:
        return ["計畫必須是包含非空 tasks 串列的物件"]
    tasks = plan["tasks"]
    if len(tasks) > max_tasks:
        errors.append(f"小任務共 {len(tasks)} 個，超過上限 {max_tasks} 個")
    ids = [t.get("id") for t in tasks]
    if len(ids) != len(set(ids)):
        errors.append("任務 id 有重複")
    for t in tasks:
        if t.get("member") not in members:
            errors.append(f"{t.get('id')} 指派給不存在的成員「{t.get('member')}」，"
                          f"可用成員：{list(members)}")
        if not t.get("instruction"):
            errors.append(f"{t.get('id')} 缺少 instruction")
        for dep in t.get("depends_on", []):
            if dep not in ids:
                errors.append(f"{t.get('id')} 依賴不存在的任務 {dep}")
    if not errors and topo_levels(tasks) is None:
        errors.append("任務之間有循環依賴")
    return errors


def topo_levels(tasks):
    remaining = {t["id"]: set(t.get("depends_on", [])) for t in tasks}
    levels = []
    while remaining:
        ready = sorted(tid for tid, deps in remaining.items() if not deps)
        if not ready:
            return None
        levels.append(ready)
        for tid in ready:
            del remaining[tid]
        for deps in remaining.values():
            deps.difference_update(ready)
    return levels


REPLAN_NOTE = """原本的計畫執行到一半出了問題。
# 已完成的任務與結果
{done}
# 失敗的任務
{failed}
請只為「尚未完成的部分」重新規劃，可以換成員或改寫工作說明，新任務的 id 請從 r1 開始編號，
depends_on 只能引用新計畫中的 id（已完成任務的結果會自動提供給所有新任務）。"""


SUMMARY_PROMPT = "你是團隊主管。請根據各成員的工作成果，直接寫出要交給使用者的最終回覆，不要提到團隊內部的分工。"


class Supervisor:
    def __init__(self, llm, members, max_tasks=6, max_plan_retries=2, max_replans=1):
        self.llm = llm
        self.members = {m.name: m for m in members}
        self.member_info = {m.name: getattr(m, "description", "") for m in members}
        self.max_tasks = max_tasks
        self.max_plan_retries = max_plan_retries
        self.max_replans = max_replans

    def _system(self):
        roster = "\n".join(f"- {n}：{d}" for n, d in self.member_info.items())
        return PLANNER_PROMPT.format(roster=roster, max_tasks=self.max_tasks)

    def make_plan(self, request):
        messages = [{"role": "system", "content": self._system()},
                    {"role": "user", "content": request}]
        for attempt in range(1, self.max_plan_retries + 1):
            raw = self.llm.chat(messages, temperature=0, max_new_tokens=800)
            try:
                plan = parse_json(raw)
            except json.JSONDecodeError:
                errors = ["輸出不是合法的 JSON"]
            else:
                errors = validate_plan(plan, self.members, self.max_tasks)
                if not errors:
                    return plan
            print(f"[主管] 第 {attempt} 次規劃不合格：{errors}")
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "計畫有以下問題，請修正後重新輸出完整 JSON：\n"
                                                     + "\n".join(errors)}]
        return None

    def execute(self, plan, results, verbose=True):
        tasks = {t["id"]: t for t in plan["tasks"]}
        for level in topo_levels(plan["tasks"]):
            for tid in level:
                task = tasks[tid]
                context = "\n\n".join(f"【{k} 的結果】\n{v['output']}" for k, v in results.items()
                                      if k in task.get("depends_on", []) or k.startswith("prev:"))
                member_input = task["instruction"] + (f"\n\n參考資料：\n{context}" if context else "")
                result = self.members[task["member"]].run(member_input)
                if verbose:
                    print(f"[{tid}] {task['member']} → {result['status']}")
                if result["status"] != "finished":
                    return {"id": tid, "member": task["member"],
                            "instruction": task["instruction"], "status": result["status"]}
                results[tid] = {"member": task["member"], "output": result["answer"]}
        return None

    def run(self, request, verbose=True):
        plan = self.make_plan(request)
        if plan is None:
            return {"status": "plan_failed", "answer": None, "results": {}}
        if verbose:
            print("[主管] 計畫：", [(t["id"], t["member"], t.get("depends_on", [])) for t in plan["tasks"]])
        results = {}
        failed = self.execute(plan, results, verbose)
        replans = 0
        while failed and replans < self.max_replans:
            replans += 1
            done = "\n".join(f"- {k}（{v['member']}）：{v['output']}" for k, v in results.items())
            note = REPLAN_NOTE.format(
                done=done or "（無）",
                failed=f"{failed['id']}（{failed['member']}）：{failed['instruction']}，狀態 {failed['status']}")
            plan = self.make_plan(request + "\n\n" + note)
            if plan is None:
                break
            if verbose:
                print("[主管] 新計畫：", [(t["id"], t["member"], t.get("depends_on", []))
                                    for t in plan["tasks"]])
            results = {f"prev:{k}": v for k, v in results.items()}
            failed = self.execute(plan, results, verbose)
        if failed:
            return {"status": "failed", "answer": None, "results": results}
        report = "\n\n".join(f"【{v['member']}】\n{v['output']}" for v in results.values())
        answer = self.llm.chat([{"role": "system", "content": SUMMARY_PROMPT},
                                {"role": "user", "content": f"使用者的任務：{request}\n\n{report}"}],
                               temperature=0.3, max_new_tokens=600)
        return {"status": "finished", "answer": answer, "results": results}


class ScriptMember:
    def __init__(self, name, description, replies):
        self.name = name
        self.description = description
        self.replies = list(replies)
        self.inputs = []

    def run(self, task):
        self.inputs.append(task)
        reply = self.replies.pop(0)
        if reply is None:
            return {"status": "max_steps", "answer": None, "trace": None}
        return {"status": "finished", "answer": reply, "trace": None}


RULES_NOTE = ("- 到職滿一年給予特休七天【請假規定】\n"
              "- 平日加班前兩小時以一點三四倍計算，之後以一點六七倍計算【加班與補休】")


REQUEST = ("新人小美問：我到職滿一年後有幾天特休？如果平日加班三小時、時薪 200 元，"
           "加班費多少？請寫成一則 LINE 訊息回覆她。")
