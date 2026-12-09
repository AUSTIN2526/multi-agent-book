# -*- coding: utf-8 -*-
"""miniagents.team：流水線、主管、黑板與平行執行。"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from .utils import parse_json


SUMMARY_PROMPT = "你是團隊主管。請根據各成員的工作成果，直接寫出要交給使用者的最終回覆，不要提到團隊內部的分工。"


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


class Blackboard:
    def __init__(self):
        self.notes = []
        self.facts = {}
        self.lock = threading.Lock()

    def post(self, author, topic, content):
        with self.lock:
            note = {"id": len(self.notes) + 1, "author": author, "topic": topic, "content": content}
            self.notes.append(note)
            return note["id"]

    def read(self, topic=None, author=None):
        with self.lock:
            return [dict(n) for n in self.notes
                    if (topic is None or n["topic"] == topic)
                    and (author is None or n["author"] == author)]

    def render(self, topic=None):
        notes = self.read(topic)
        if not notes:
            return "（黑板上還沒有內容）"
        return "\n".join(f"#{n['id']} [{n['topic']}] {n['author']}：{n['content']}" for n in notes)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"notes": self.notes, "facts": self.facts}, f, ensure_ascii=False, indent=2)

    def post_fact(self, author, key, value, source):
        with self.lock:
            self.facts.setdefault(key, []).append({"value": value, "author": author, "source": source})

    def conflicts(self):
        with self.lock:
            return {k: v for k, v in self.facts.items() if len({str(x["value"]) for x in v}) > 1}

    def render_conflicts(self):
        lines = []
        for key, claims in self.conflicts().items():
            detail = "；".join(f"{c['author']}依據「{c['source']}」認為是 {c['value']}" for c in claims)
            lines.append(f"- {key}：{detail}")
        return "\n".join(lines)


def make_board_tools(board, author):
    def read_board(topic: str = ""):
        """讀取團隊黑板上的筆記
        topic: 只看某個主題的筆記，空字串代表全部
        """
        return board.render(topic or None)

    def post_note(topic: str, content: str):
        """把自己的發現寫到團隊黑板上
        topic: 筆記的主題，例如 評論、銷售、競品
        content: 筆記內容，請寫成一兩句完整的句子
        """
        return {"note_id": board.post(author, topic, content)}

    def post_fact(key: str, value: str, source: str):
        """把一項關鍵數據登記到黑板上，方便團隊比對
        key: 數據名稱，例如 我方售價
        value: 數據的值
        source: 數據的出處
        """
        board.post_fact(author, key, value, source)
        return {"ok": True}
    return [read_board, post_note, post_fact]


def run_parallel(jobs, max_workers=4):
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {name: pool.submit(fn) for name, fn in jobs.items()}
        for name, fut in futures.items():
            try:
                results[name] = fut.result()
            except Exception as e:
                results[name] = {"status": "error", "answer": None, "error": str(e)}
    return results


class ParallelSupervisor(Supervisor):
    def __init__(self, llm, members, board, max_workers=4, **kwargs):
        super().__init__(llm, members, **kwargs)
        self.board = board
        self.max_workers = max_workers

    def _member_input(self, task, results):
        context = "\n\n".join(f"【{k} 的結果】\n{v['output']}" for k, v in results.items()
                              if k in task.get("depends_on", []) or k.startswith("prev:"))
        text = task["instruction"] + (f"\n\n參考資料：\n{context}" if context else "")
        if task.get("depends_on") and self.board.conflicts():
            text += "\n\n注意，以下數據在團隊中有不同說法，請說明差異的原因：\n" + self.board.render_conflicts()
        return text

    def execute(self, plan, results, verbose=True):
        tasks = {t["id"]: t for t in plan["tasks"]}
        for level in topo_levels(plan["tasks"]):
            start = time.time()
            jobs = {}
            for tid in level:
                member = self.members[tasks[tid]["member"]]
                jobs[tid] = (lambda m=member, x=self._member_input(tasks[tid], results): m.run(x))
            outcomes = run_parallel(jobs, self.max_workers)
            if verbose:
                print(f"[主管] 同時執行 {level}，耗時 {time.time() - start:.1f} 秒")
            for tid in level:
                task, result = tasks[tid], outcomes[tid]
                if verbose:
                    print(f"  [{tid}] {task['member']} → {result['status']}")
                if result["status"] != "finished":
                    return {"id": tid, "member": task["member"],
                            "instruction": task["instruction"], "status": result["status"]}
                results[tid] = {"member": task["member"], "output": result["answer"]}
                self.board.post(task["member"], "成果", result["answer"])
        return None
