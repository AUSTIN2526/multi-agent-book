# -*- coding: utf-8 -*-
# 第 9 章　任務拆解：Planner Agent 與任務分派
# 本檔與 ch09.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 9 章　任務拆解：Planner Agent 與任務分派
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`team8.py` 收錄了到第 8 章為止的定義。

# %%
from team8 import *

store = VectorStore(CharEmbedder())
for title, text in HANDBOOK.items():
    chunks = chunk_text(text, chunk_size=60)
    store.add(chunks, [{"source": title} for _ in chunks])

def search_handbook(query: str):
    """搜尋員工手冊，回傳相關段落與章節名稱
    query: 要搜尋的內容，例如 病假 天數
    """
    return [{"source": r["source"], "text": r["text"]} for r in store.search(query, top_k=2)]

print(search_handbook("加班費 計算"))

# %% [markdown]
# ## 9.1 把一個大問題拆成小任務
#
# ## 9.2 任務計畫的資料結構：依賴關係與執行順序
#
# 主管的計畫要交給程式執行，所以必須是結構化的 JSON。每個小任務有四個欄位：id 是任務編號、member 是負責的成員、instruction 是工作說明、depends_on 是必須先完成的任務編號。我們把這個格式寫進主管的提示中：

# %%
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

# %% [markdown]
# 就像不能完全相信模型輸出的 JSON，我們也不能完全相信主管的計畫。主管可能把任務派給不存在的成員、依賴不存在的任務、一次排了太多任務，或是讓任務之間互相等待，也就是循環依賴。循環依賴最危險，因為它會讓程式永遠等不到可以開始的任務。

# %%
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

# %% [markdown]
# 有了依賴關係之後，要如何決定執行順序呢？這在資料結構中稱為拓撲排序（Topological Sort）。我們使用最直覺的做法：先找出所有沒有在等任何人的任務，它們就是第一批；接著把這一批從其他任務的等待名單中劃掉，再重複同樣的步驟，直到所有任務都被安排。如果某一輪找不到任何可以開始的任務，就代表有循環依賴。

# %%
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

# %% [markdown]
# remaining 是一個任務 → 還在等的任務集合的字典。每一輪把等待集合為空的任務放進 ready，再用 difference_update() 把它們從其他任務的等待集合中移除。回傳的 levels 是一個分批的結果，同一批的任務彼此不依賴，理論上可以同時進行。我們用四份計畫來測試：

# %%
members = {"研究者": 1, "計算員": 1, "撰稿者": 1}
good = {"tasks": [
    {"id": "t1", "member": "研究者", "instruction": "查出特休與平日加班費的規定", "depends_on": []},
    {"id": "t2", "member": "計算員", "instruction": "依規定計算加班費", "depends_on": ["t1"]},
    {"id": "t3", "member": "撰稿者", "instruction": "寫成 LINE 訊息", "depends_on": ["t1", "t2"]}]}
bad = {"tasks": [
    {"id": "t1", "member": "研究者", "instruction": "x", "depends_on": ["t3"]},
    {"id": "t2", "member": "會計師", "instruction": "y", "depends_on": ["t9"]},
    {"id": "t3", "member": "撰稿者", "instruction": "z", "depends_on": ["t1"]}]}
cycle = {"tasks": [
    {"id": "a", "member": "研究者", "instruction": "x", "depends_on": ["b"]},
    {"id": "b", "member": "撰稿者", "instruction": "y", "depends_on": ["a"]}]}
parallel = [{"id": "t1", "depends_on": []}, {"id": "t2", "depends_on": []},
            {"id": "t3", "depends_on": ["t1", "t2"]}]

print(validate_plan(good, members), topo_levels(good["tasks"]))
print(validate_plan(bad, members))
print(validate_plan(cycle, members), topo_levels(cycle["tasks"]))
print(topo_levels(parallel))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [] [['t1'], ['t2'], ['t3']]
# ["t2 指派給不存在的成員「會計師」，可用成員：['研究者', '計算員', '撰稿者']", 't2 依賴不存在的任務 t9']
# ['任務之間有循環依賴'] None
# [['t1', 't2'], ['t3']]
# ```
#
# ## 9.3 動態重新規劃：當計畫趕不上變化
#
# 圖9.2

# %%
REPLAN_NOTE = """原本的計畫執行到一半出了問題。
# 已完成的任務與結果
{done}
# 失敗的任務
{failed}
請只為「尚未完成的部分」重新規劃，可以換成員或改寫工作說明，新任務的 id 請從 r1 開始編號，
depends_on 只能引用新計畫中的 id（已完成任務的結果會自動提供給所有新任務）。"""

# %% [markdown]
# ## 9.4 程式碼實作與解析
#
# ### STEP 1：建立 Supervisor 類別
#
# STEP 1：建立 Supervisor 類別

# %%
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

# %% [markdown]
# ### STEP 2：用假的成員測試
#
# 主管的程式邏輯只關心成員有沒有完成、交出了什麼，所以我們可以用一個假的成員類別來測試它。ScriptMember 每次被呼叫就交出劇本中的下一份成果，如果劇本寫的是 None，就模擬失敗；同時它會把收到的工作說明記錄在 inputs 中。

# %%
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
researcher = ScriptMember("研究者", "會用 search_handbook 查員工手冊", [RULES_NOTE])
calc = ScriptMember("計算員", "會用 calculator 做數學計算",
                    ["加班費為 2×200×1.34 + 1×200×1.67 = 870 元"])
writer = ScriptMember("撰稿者", "擅長把資料寫成親切的訊息",
                      ["小美你好！滿一年後你會有七天特休喔～平日加班三小時、時薪 200 元的話，加班費是 870 元，辛苦了！"])

plan_bad = '{"tasks": [{"id": "t1", "member": "會計師", "instruction": "算加班費", "depends_on": []}]}'
plan_ok = json.dumps(good, ensure_ascii=False)          # 9.2 節的合格計畫
summary = "小美你好！到職滿一年後，你會有七天特休。平日加班三小時、時薪 200 元，加班費共 870 元。"

boss = Supervisor(ScriptLLM([plan_bad, plan_ok, summary]), [researcher, calc, writer])
REQUEST = ("新人小美問：我到職滿一年後有幾天特休？如果平日加班三小時、時薪 200 元，"
           "加班費多少？請寫成一則 LINE 訊息回覆她。")
result = boss.run(REQUEST)
print(result["status"])
print(result["answer"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [主管] 第 1 次規劃不合格：["t1 指派給不存在的成員「會計師」，可用成員：['研究者', '計算員', '撰稿者']"]
# [主管] 計畫： [('t1', '研究者', []), ('t2', '計算員', ['t1']), ('t3', '撰稿者', ['t1', 't2'])]
# [t1] 研究者 → finished
# [t2] 計算員 → finished
# [t3] 撰稿者 → finished
# finished
# 小美你好！到職滿一年後，你會有七天特休。平日加班三小時、時薪 200 元，加班費共 870 元。
# ```
#
# ### STEP 3：檢查交接內容
#
# 我們來看兩個關鍵的交接：計算員收到了什麼？主管第二次規劃前又看到了什麼？

# %%
print(calc.inputs[0])
print("-----")
print(boss.llm.calls[1][-1]["content"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 依規定計算加班費
#
# 參考資料：
# 【t1 的結果】
# - 到職滿一年給予特休七天【請假規定】
# - 平日加班前兩小時以一點三四倍計算，之後以一點六七倍計算【加班與補休】
# -----
# 計畫有以下問題，請修正後重新輸出完整 JSON：
# t1 指派給不存在的成員「會計師」，可用成員：['研究者', '計算員', '撰稿者']
# ```
#
# ### STEP 4：測試重新規劃
#
# 這次我們讓計算員在第一次被呼叫時失敗，主管則在重新規劃時，把計算的工作說明寫得更具體：

# %%
researcher = ScriptMember("研究者", "會用 search_handbook 查員工手冊", [RULES_NOTE])
calc = ScriptMember("計算員", "會用 calculator 做數學計算",
                    [None, "加班費為 2×200×1.34 + 1×200×1.67 = 870 元"])
writer = ScriptMember("撰稿者", "擅長把資料寫成親切的訊息",
                      ["小美你好！滿一年後有七天特休，加班費 870 元～"])
replan = json.dumps({"tasks": [
    {"id": "r1", "member": "計算員",
     "instruction": "用 calculator 計算 2*200*1.34 + 1*200*1.67，只回報算式與結果", "depends_on": []},
    {"id": "r2", "member": "撰稿者",
     "instruction": "根據已完成的規定與計算結果寫成 LINE 訊息", "depends_on": ["r1"]}]},
    ensure_ascii=False)

boss = Supervisor(ScriptLLM([plan_ok, replan, "小美你好！滿一年後有七天特休，加班費 870 元。"]),
                  [researcher, calc, writer])
result = boss.run(REQUEST)
print(result["status"], list(result["results"].keys()))
print(writer.inputs[0])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [主管] 計畫： [('t1', '研究者', []), ('t2', '計算員', ['t1']), ('t3', '撰稿者', ['t1', 't2'])]
# [t1] 研究者 → finished
# [t2] 計算員 → max_steps
# [主管] 新計畫： [('r1', '計算員', []), ('r2', '撰稿者', ['r1'])]
# [r1] 計算員 → finished
# [r2] 撰稿者 → finished
# finished ['prev:t1', 'r1', 'r2']
# 根據已完成的規定與計算結果寫成 LINE 訊息
#
# 參考資料：
# 【prev:t1 的結果】
# - 到職滿一年給予特休七天【請假規定】
# - 平日加班前兩小時以一點三四倍計算，之後以一點六七倍計算【加班與補休】
#
# 【r1 的結果】
# 加班費為 2×200×1.34 + 1×200×1.67 = 870 元
# ```
#
# ### STEP 5：換上真正的成員與 Qwen
#
# 最後，把假的成員換成真正的 Agent 與 LLMWorker。研究者使用 search_handbook，計算員使用 calculator。因為 Agent 沒有 description 屬性，我們在建立之後自己補上，供主管在分派工作時參考：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")

researcher = Agent("研究者", llm, [search_handbook], render_role(RESEARCHER))
researcher.description = "會用 search_handbook 查員工手冊，交出帶出處的事實清單"
calc = Agent("計算員", llm, [calculator], "你是團隊中的計算員，所有數字都必須用 calculator 計算。")
calc.description = "會用 calculator 做數學計算，交出算式與結果"
writer = LLMWorker(llm, WRITER, temperature=0.7)
writer.description = "擅長把資料寫成親切的短文或訊息"

boss = Supervisor(llm, [researcher, calc, writer])
result = boss.run(REQUEST)
print(result["status"])
print(result["answer"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [主管] 計畫： [('t1', '研究者', []), ('t2', '計算員', ['t1']), ('t3', '撰稿者', ['t1', 't2'])]
# [t1] 研究者 → finished
# [t2] 計算員 → finished
# [t3] 撰稿者 → finished
# finished
# 小美你好～你到職滿一年後會有 7 天特休喔！另外，如果平日加班 3 小時、時薪 200 元，前 2 小時以 1.34 倍、第 3 小時以 1.67 倍計算，加班費共 870 元。有其他問題隨時問我喔！
# ```
