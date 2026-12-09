# -*- coding: utf-8 -*-
# 第 12 章　打造屬於自己的多 Agent 框架
# 本檔與 ch12.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 12 章　打造屬於自己的多 Agent 框架
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章把前面的程式整理成 `miniagents` 套件（已附在本資料夾）。12.4 節沿用第 11 章寫程式團隊的測試資料與 `ScriptMember`。

# %%
import json
from review11 import CASES, TASK, CODE_RUBRIC, buggy, v2, v3, j2, j3
from plan9 import ScriptMember

# %% [markdown]
# ## 12.1 把重複的程式整理成函式庫：模型、工具、記憶與 Agent 類別
#
# 在 Python 中，一個內含 __init__.py 的資料夾就是一個套件（Package）。我們把前面寫過的核心程式依照功能分成幾個模組（Module），放進一個名叫 miniagents 的資料夾：
#
# ```text
# my_project/
# ├── miniagents/
# │   ├── __init__.py      # 對外公開的名稱
# │   ├── utils.py         # parse_json 等小工具
# │   ├── llm.py           # QwenLLM、LockedLLM、chat_batch
# │   ├── memory.py        # 對話記憶與長期記憶
# │   ├── tools.py         # 工具描述、解析與執行
# │   ├── agent.py         # Agent、Trace、RoleSpec、LLMWorker
# │   ├── rag.py           # 向量、切塊、混合搜尋與重新排序
# │   ├── team.py          # 流水線、主管、黑板與平行執行
# │   ├── review.py        # 審查員、程式檢查、測試與反思迴圈
# │   └── workflow.py      # 本章新增的工作流引擎
# └── my_app.py
# ```
#
# 搬進套件之後，模組之間的匯入要改成相對匯入（Relative Import）。例如 agent.py 的開頭：
#
# ```python
# import json, re, time
# from dataclasses import dataclass, field
# from .tools import function_to_schema, parse_tool_calls, execute_tool, format_tool_response
# ```
#
# __init__.py 會在第一次 import miniagents 時執行。我們在這裡把最常用的類別與函式匯入進來，使用者就不必記得每個名稱放在哪個模組：
#
# > 以下程式碼位於 **`miniagents/__init__.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# from .utils import parse_json
# from .llm import QwenLLM, LockedLLM, chat_batch
# from .memory import ChatSession, WindowSession, SummarySession, LongTermMemory, extract_facts
# from .tools import function_to_schema, calculator, parse_tool_calls, execute_tool
# from .agent import Agent, Trace, RoleSpec, render_role, LLMWorker
# from .team import Pipeline, route, Supervisor, ParallelSupervisor, Blackboard, make_board_tools, run_parallel
# from .review import Judge, reflect_loop, review_all, ProgramChecker, TestRunner, run_tests, extract_code
# from .review import check_numbers, make_keyword_check, make_length_check
# from .rag import QwenEmbedder, MiniRAG, VectorStore, BM25, HybridRetriever, QwenReranker, rerank, make_search_tool
# from .workflow import Workflow, END, save_checkpoint, load_checkpoint
#
# __version__ = "0.1.0"
# ```

# %% [markdown]
# 現在，任何與 miniagents 資料夾放在一起的程式，都可以用一行 import 拿到前面寫過的所有元件。我們來驗證一下：

# %%
import miniagents
from miniagents import Agent, calculator

class ScriptLLM:
    def __init__(self, replies): self.replies = list(replies)
    def chat(self, messages, **kwargs): return self.replies.pop(0)

llm = ScriptLLM(['思考：用計算機算。\n<tool_call>\n{"name": "calculator", "arguments": {"expression": "79 * 3"}}\n</tool_call>',
                 "思考：算好了。\n最終答案：三瓶共 237 元。"])
result = Agent("店員", llm, [calculator], "你是飲料店店員。").run("燕麥奶一瓶 79 元，買三瓶多少錢？")
print(miniagents.__version__, result["status"], result["answer"])
result["trace"].show()

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 0.1.0 finished 三瓶共 237 元。
# ===== 店員 的執行紀錄 =====
# 任務：燕麥奶一瓶 79 元，買三瓶多少錢？
# --- 第 1 步（0.0 秒）---
# 思考：用計算機算。
# 行動：calculator({'expression': '79 * 3'})
# 觀察：{'result': 237}
# --- 第 2 步（0.0 秒）---
# 思考：算好了。
# 最終答案：三瓶共 237 元。
# ```
#
# ## 12.2 State、Node 與 Edge：用圖來描述流程
#
# 請建立 miniagents/workflow.py。我們先寫建立流程圖的部分：
#
# > 以下程式碼位於 **`miniagents/workflow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# import copy, json, time
#
# END = "__end__"
#
# class Workflow:
#     def __init__(self, name="workflow"):
#         self.name = name
#         self.nodes = {}
#         self.edges = {}
#         self.routers = {}
#         self.start = None
#         self.interrupt_before = set()
#
#     def add_node(self, name, fn):
#         if name in self.nodes or name == END:
#             raise ValueError(f"節點名稱「{name}」重複或不可使用")
#         self.nodes[name] = fn
#         if self.start is None:
#             self.start = name
#         return self
#
#     def add_edge(self, src, dst):
#         self.edges[src] = dst
#         return self
#
#     def add_conditional_edge(self, src, router, mapping):
#         self.routers[src] = (router, mapping)
#         return self
#
#     def add_interrupt_before(self, name):
#         self.interrupt_before.add(name)
#         return self
#
#     def set_start(self, name):
#         self.start = name
#         return self
# ```

# %%
# 匯入 miniagents/workflow.py 用到的套件與其中的定義
import copy, json, time
from miniagents.workflow import END, Workflow

# %% [markdown]
# 接著是引擎的核心：run()。它從起點開始，重複執行節點、更新狀態、找下一個節點，直到走到 END。請把以下方法加入 Workflow 類別：
#
# > 以下程式碼位於 **`miniagents/workflow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
#     def next_node(self, node, state):
#         if node in self.routers:
#             router, mapping = self.routers[node]
#             key = router(state)
#             if key not in mapping:
#                 raise ValueError(f"「{node}」的路由回傳了未定義的分支「{key}」")
#             return mapping[key]
#         return self.edges[node]
#
#     def run(self, state, max_steps=30, verbose=True, start_at=None, skip_interrupt=False):
#         errors = self.validate()
#         if errors:
#             raise ValueError("流程圖有問題：" + "；".join(errors))
#         state = copy.deepcopy(state)
#         state.setdefault("_trace", [])
#         node = start_at or self.start
#         for _ in range(max_steps):
#             if node == END:
#                 return {"status": "finished", "state": state}
#             if node in self.interrupt_before and not skip_interrupt:
#                 if verbose:
#                     print(f"[暫停] 執行「{node}」之前需要人工確認")
#                 return {"status": "interrupted", "state": state, "next": node}
#             skip_interrupt = False
#             start = time.time()
#             updates = self.nodes[node](state) or {}
#             state.update(updates)
#             nxt = self.next_node(node, state)
#             state["_trace"].append({"node": node, "updated": sorted(updates), "next": nxt,
#                                     "seconds": round(time.time() - start, 2)})
#             if verbose:
#                 print(f"[{node}] 更新 {sorted(updates)} → {nxt.replace(END, 'END')}")
#             node = nxt
#         return {"status": "max_steps", "state": state, "next": node}
# ```

# %% [markdown]
# 我們先用一個完全不需要模型的例子來熟悉工作流引擎：客人下單後先查庫存，有貨就計算價格，缺貨就道歉。

# %%
from miniagents.workflow import Workflow, END

INVENTORY = {"燕麥奶": 12, "豆漿": 0}
PRICES = {"燕麥奶": 79, "豆漿": 45}

def check_stock(state):
    return {"in_stock": INVENTORY.get(state["product"], 0) >= state["qty"]}

def calc_price(state):
    total = PRICES[state["product"]] * state["qty"]
    return {"total": total, "reply": f"{state['product']} {state['qty']} 瓶，共 {total} 元。"}

def apologize(state):
    return {"reply": f"抱歉，{state['product']}目前庫存不足。"}

flow = Workflow("訂單處理")
flow.add_node("check_stock", check_stock)
flow.add_node("calc_price", calc_price)
flow.add_node("apologize", apologize)
flow.add_conditional_edge("check_stock", lambda s: "有貨" if s["in_stock"] else "缺貨",
                          {"有貨": "calc_price", "缺貨": "apologize"})
flow.add_edge("calc_price", END)
flow.add_edge("apologize", END)

result = flow.run({"product": "燕麥奶", "qty": 3})
print(result["status"], result["state"]["reply"])
result = flow.run({"product": "豆漿", "qty": 1})
print(result["status"], result["state"]["reply"])
print(result["state"]["_trace"][0])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [check_stock] 更新 ['in_stock'] → calc_price
# [calc_price] 更新 ['reply', 'total'] → END
# finished 燕麥奶 3 瓶，共 237 元。
# [check_stock] 更新 ['in_stock'] → apologize
# [apologize] 更新 ['reply'] → END
# finished 抱歉，豆漿目前庫存不足。
# {'node': 'check_stock', 'updated': ['in_stock'], 'next': 'apologize', 'seconds': 0.0}
# ```
#
# 流程圖越大，越容易出現箭頭指向不存在的節點或某個節點沒有出口這類錯誤。就像檢查主管的計畫一樣，我們也在執行前檢查流程圖：
#
# > 以下程式碼位於 **`miniagents/workflow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
#     def validate(self):
#         errors = []
#         names = set(self.nodes)
#         if self.start not in names:
#             errors.append(f"起點「{self.start}」不存在")
#         for src, dst in self.edges.items():
#             if src not in names:
#                 errors.append(f"邊的起點「{src}」不存在")
#             if dst != END and dst not in names:
#                 errors.append(f"「{src}」連到不存在的節點「{dst}」")
#         for src, (_, mapping) in self.routers.items():
#             if src not in names:
#                 errors.append(f"條件邊的起點「{src}」不存在")
#             for key, dst in mapping.items():
#                 if dst != END and dst not in names:
#                     errors.append(f"「{src}」的分支「{key}」連到不存在的節點「{dst}」")
#         for name in self.interrupt_before - names:
#             errors.append(f"要暫停的節點「{name}」不存在")
#         for name in names:
#             if name in self.edges and name in self.routers:
#                 errors.append(f"「{name}」同時有一般邊與條件邊")
#             if name not in self.edges and name not in self.routers:
#                 errors.append(f"「{name}」沒有出口，流程會停在這裡")
#         reached, todo = set(), [self.start]
#         while todo:
#             node = todo.pop()
#             if node in reached or node not in names:
#                 continue
#             reached.add(node)
#             todo.append(self.edges.get(node))
#             todo += list(self.routers.get(node, (None, {}))[1].values())
#         for name in sorted(names - reached):
#             errors.append(f"「{name}」從起點永遠走不到")
#         return errors
# ```

# %% [markdown]
# 前半部檢查每條箭頭的兩端是否存在以及每個節點是否剛好有一種出口。後半部則從起點出發，沿著所有箭頭走遍整張圖，沒有被走到的節點就是永遠不會被執行的節點，通常代表漏接了箭頭。這種從一個點出發，把能到的地方都走一遍的方法，叫做圖的遍歷（Graph Traversal）。

# %%
bad = Workflow("有問題的流程")
bad.add_node("a", lambda s: {}).add_node("b", lambda s: {}).add_node("c", lambda s: {})
bad.add_edge("a", "x")
bad.add_conditional_edge("b", lambda s: "ok", {"ok": END})
print(bad.validate())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ['「a」連到不存在的節點「x」', '「c」沒有出口，流程會停在這裡', '「b」從起點永遠走不到', '「c」從起點永遠走不到']
# ```
#
# 用圖描述流程還有一個好處：可以自動畫成流程圖。Mermaid 是一種用文字描述圖表的語法，許多筆記軟體與網站都能直接顯示。我們把節點與邊轉成 Mermaid 語法：
#
# > 以下程式碼位於 **`miniagents/workflow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
#     def to_mermaid(self):
#         lines = ["flowchart TD"]
#         for src in self.nodes:
#             if src in self.edges:
#                 lines.append(f"    {src} --> {self.edges[src]}")
#             for key, dst in self.routers.get(src, (None, {}))[1].items():
#                 lines.append(f"    {src} -- {key} --> {dst}")
#         return "\n".join(lines).replace(END, "END")
# ```

# %%
print(flow.to_mermaid())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# flowchart TD
#     check_stock -- 有貨 --> calc_price
#     check_stock -- 缺貨 --> apologize
#     calc_price --> END
#     apologize --> END
# ```
#
# ## 12.3 條件分支、迴圈與人工介入
#
# 在工作流引擎中，迴圈不需要任何特別的語法，只要讓條件邊的某個分支指回前面的節點就好。以下這個小例子每次把數值加 3，直到大於等於 10 為止：

# %%
def guess(state):
    n = state.get("tries", 0) + 1
    return {"tries": n, "value": n * 3}

loop = Workflow("迴圈")
loop.add_node("guess", guess)
loop.add_conditional_edge("guess", lambda s: "夠大" if s["value"] >= 10 else "再試",
                          {"夠大": END, "再試": "guess"})
result = loop.run({})
print(result["status"], result["state"]["tries"], result["state"]["value"])

forever = Workflow("無窮迴圈")
forever.add_node("spin", lambda s: {"n": s.get("n", 0) + 1})
forever.add_edge("spin", "spin")
result = forever.run({}, max_steps=5, verbose=False)
print(result["status"], result["state"]["n"], result["next"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [guess] 更新 ['tries', 'value'] → guess
# [guess] 更新 ['tries', 'value'] → guess
# [guess] 更新 ['tries', 'value'] → guess
# [guess] 更新 ['tries', 'value'] → END
# finished 4 12
# max_steps 5 spin
# ```
#
# 我們在 run() 中已經預留了這個功能：只要節點在 interrupt_before 中，執行到它之前就會回傳 interrupted 狀態，並附上目前的狀態與下一個要執行的節點。這份資料就是一個檢查點（Checkpoint）。接下來只要提供從檢查點繼續的方法，以及把檢查點存成檔案的函式：
#
# > 以下程式碼位於 **`miniagents/workflow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
#     def resume(self, checkpoint, human_input=None, verbose=True, **kwargs):
#         state = copy.deepcopy(checkpoint["state"])
#         state.update(human_input or {})
#         return self.run(state, start_at=checkpoint["next"], skip_interrupt=True, verbose=verbose, **kwargs)
#
# def save_checkpoint(result, path):
#     with open(path, "w", encoding="utf-8") as f:
#         json.dump({"state": result["state"], "next": result["next"]}, f, ensure_ascii=False, indent=2)
#
# def load_checkpoint(path):
#     with open(path, encoding="utf-8") as f:
#         return json.load(f)
# ```

# %%
# 匯入 miniagents/workflow.py 用到的套件與其中的定義
from miniagents.workflow import save_checkpoint, load_checkpoint

# %% [markdown]
# 我們來設計一個退款流程：金額 1,000 元以下自動退款；超過 1,000 元則要先經過主管審核，核准才退款、駁回就通知客人。

# %%
def draft_refund(state):
    return {"note": f"退款 {state['amount']} 元給 {state['customer']}"}

def manager_review(state):
    return {"decision": "核准" if state.get("approved") else "駁回"}

def do_refund(state):
    return {"result": f"已完成：{state['note']}（核准人：{state.get('approver', '系統自動核准')}）"}

def reject(state):
    return {"result": f"主管駁回：{state['note']}，原因：{state.get('reason', '未說明')}"}

refund = Workflow("退款")
refund.add_node("draft_refund", draft_refund)
refund.add_node("manager_review", manager_review)
refund.add_node("do_refund", do_refund)
refund.add_node("reject", reject)
refund.add_conditional_edge("draft_refund", lambda s: "大額" if s["amount"] > 1000 else "小額",
                            {"大額": "manager_review", "小額": "do_refund"})
refund.add_conditional_edge("manager_review", lambda s: s["decision"],
                            {"核准": "do_refund", "駁回": "reject"})
refund.add_edge("do_refund", END)
refund.add_edge("reject", END)
refund.add_interrupt_before("manager_review")

# %% [markdown]
# manager_review 這個節點本身非常簡單：它只是把人填入的 approved 轉成核准或駁回。真正的決定是在暫停期間由人做的。我們先試一筆小額退款，再試一筆大額退款：

# %%
result = refund.run({"customer": "林小華", "amount": 500})
print(result["status"], result["state"]["result"])

result = refund.run({"customer": "王小明", "amount": 3000})
print(result["status"], result["next"])
save_checkpoint(result, "refund_checkpoint.json")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [draft_refund] 更新 ['note'] → do_refund
# [do_refund] 更新 ['result'] → END
# finished 已完成：退款 500 元給 林小華（核准人：系統自動核准）
# [draft_refund] 更新 ['note'] → manager_review
# [暫停] 執行「manager_review」之前需要人工確認
# interrupted manager_review
# ```
#
# 小額退款一路走到底；大額退款則停在 manager_review 之前。打開 refund_checkpoint.json，可以看到流程目前的所有資訊：
#
# ```json
# {
#   "state": {
#     "customer": "王小明",
#     "amount": 3000,
#     "_trace": [
#       {
#         "node": "draft_refund",
#         "updated": [
#           "note"
#         ],
#         "next": "manager_review",
#         "seconds": 0.0
#       }
#     ],
#     "note": "退款 3000 元給 王小明"
#   },
#   "next": "manager_review"
# }
# ```
#
# 假設主管隔天才看到這筆申請。我們從檔案讀回檢查點，分別試試核准與駁回兩種決定：

# %%
checkpoint = load_checkpoint("refund_checkpoint.json")
result = refund.resume(checkpoint, {"approved": True, "approver": "陳經理"})
print(result["status"], result["state"]["result"])
print([t["node"] for t in result["state"]["_trace"]])

result = refund.resume(checkpoint, {"approved": False, "reason": "超過退貨期限"}, verbose=False)
print(result["state"]["result"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [manager_review] 更新 ['decision'] → do_refund
# [do_refund] 更新 ['result'] → END
# finished 已完成：退款 3000 元給 王小明（核准人：陳經理）
# ['draft_refund', 'manager_review', 'do_refund']
# 主管駁回：退款 3000 元給 王小明，原因：超過退貨期限
# ```
#
# ## 12.4 程式碼實作與解析
#
# ### STEP 1：把每個角色寫成節點
#
# 我們寫一個函式 build_coding_flow()，傳入工程師、測試員與審查員，回傳一個建立好的 Workflow。每個節點都是一個小函式，透過閉包使用外層傳進來的成員：
#
# > 以下程式碼位於 **`coding_flow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# from miniagents import Workflow, END, extract_code
# from miniagents.review import REVISE_TEMPLATE
#
# def build_coding_flow(coder, tester, judge, max_rounds=3):
#     def write(state):
#         if state.get("feedback"):
#             task = REVISE_TEMPLATE.format(task=state["task"], reference="（無）",
#                                           draft=state["draft"], feedback=state["feedback"])
#         else:
#             task = state["task"]
#         draft = coder.run(task)["answer"]
#         return {"draft": draft, "round": state.get("round", 0) + 1, "feedback": ""}
#
#     def test(state):
#         result = tester.review(state["task"], state["draft"])
#         return {"test_passed": result["passed"], "feedback": "\n".join(f"- {i}" for i in result["issues"])}
#
#     def review(state):
#         result = judge.review(state["task"], extract_code(state["draft"]))
#         return {"review_passed": result["passed"], "score": result["score"],
#                 "feedback": "\n".join(f"- {i}" for i in result["issues"])}
#
#     def approve(state):
#         if state.get("approved"):
#             return {"decision": "核准", "code": extract_code(state["draft"])}
#         return {"decision": "退回", "approved": None,
#                 "feedback": f"- 主管意見：{state.get('comment', '請再改進')}"}
#
#     def give_up(state):
#         return {"code": None, "message": f"嘗試 {state['round']} 次仍未通過，請人工處理"}
# ```

# %%
# 匯入 coding_flow.py 用到的套件與其中的定義
from miniagents import Workflow, END, extract_code
from miniagents.review import REVISE_TEMPLATE
from coding_flow import build_coding_flow

# %% [markdown]
# ### STEP 2：用邊把節點串起來
#
# 測試與審查之後的路由規則幾乎一樣：通過就往下走，沒通過就看次數決定重寫或放棄。我們寫一個小函式產生這兩條條件邊，接著把整張圖組起來：
#
# > 以下程式碼位於 **`coding_flow.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
#     def after_check(passed_key, next_node):
#         def router(state):
#             if state[passed_key]:
#                 return "通過"
#             return "重寫" if state["round"] < max_rounds else "放棄"
#         return router, {"通過": next_node, "重寫": "write", "放棄": "give_up"}
#
#     flow = Workflow("寫程式團隊")
#     flow.add_node("write", write)
#     flow.add_node("test", test)
#     flow.add_node("review", review)
#     flow.add_node("approve", approve)
#     flow.add_node("give_up", give_up)
#     flow.add_edge("write", "test")
#     flow.add_conditional_edge("test", *after_check("test_passed", "review"))
#     flow.add_conditional_edge("review", *after_check("review_passed", "approve"))
#     flow.add_conditional_edge("approve", lambda s: s["decision"], {"核准": END, "退回": "write"})
#     flow.add_edge("give_up", END)
#     flow.add_interrupt_before("approve")
#     return flow
# ```

# %% [markdown]
# ### STEP 3：檢查並畫出流程圖
#
# 我們沿用寫程式團隊測試用的資料：CASES、TASK、CODE_RUBRIC、三版程式 buggy、v2、v3，以及審查員的劇本 j2、j3。另外準備第四版 v4（多了時薪必須大於 0 的檢查）與審查員的第三份劇本 j4：

# %%
from miniagents import Judge, TestRunner, save_checkpoint, load_checkpoint
from coding_flow import build_coding_flow

v4 = v3.replace('''        raise ValueError(f"平日加班時數必須介於 0 到 {MAX_HOURS} 小時，收到 {hours}")
''', '''        raise ValueError(f"平日加班時數必須介於 0 到 {MAX_HOURS} 小時，收到 {hours}")
    if wage <= 0:
        raise ValueError(f"時薪必須大於 0，收到 {wage}")
''')
j4 = json.dumps({"issues": [], "scores": {"correctness": 5, "readability": 5, "robustness": 5}},
                ensure_ascii=False)

coder = ScriptMember("工程師", "撰寫 Python 程式", [buggy, v2, v3, v4])
flow = build_coding_flow(coder, TestRunner(CASES), Judge(ScriptLLM([j2, j3, j4]), CODE_RUBRIC))
print(flow.validate())
print(flow.to_mermaid())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# []
# flowchart TD
#     write --> test
#     test -- 通過 --> review
#     test -- 重寫 --> write
#     test -- 放棄 --> give_up
#     review -- 通過 --> approve
#     review -- 重寫 --> write
#     review -- 放棄 --> give_up
#     approve -- 核准 --> END
#     approve -- 退回 --> write
#     give_up --> END
# ```
#
# ### STEP 4：執行到主管核准前
#
# STEP 4：執行到主管核准前

# %%
result = flow.run({"task": TASK})
print(result["status"], result["next"], result["state"]["round"], result["state"]["score"])
save_checkpoint(result, "coding_checkpoint.json")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [write] 更新 ['draft', 'feedback', 'round'] → test
# [test] 更新 ['feedback', 'test_passed'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → test
# [test] 更新 ['feedback', 'test_passed'] → review
# [review] 更新 ['feedback', 'review_passed', 'score'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → test
# [test] 更新 ['feedback', 'test_passed'] → review
# [review] 更新 ['feedback', 'review_passed', 'score'] → approve
# [暫停] 執行「approve」之前需要人工確認
# interrupted approve 3 4.8
# ```
#
# ### STEP 5：主管退回，再核准
#
# 主管看了程式之後，覺得還少了時薪必須大於 0的檢查，於是退回並附上意見。工程師修改後，程式會再跑一次測試與審查，然後再次停在主管面前：

# %%
checkpoint = load_checkpoint("coding_checkpoint.json")
result = flow.resume(checkpoint, {"approved": False, "comment": "請加上 wage 必須大於 0 的檢查"})
print(result["status"], result["next"], result["state"]["round"])
print(coder.inputs[-1].split("# 審查意見")[1])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [approve] 更新 ['approved', 'decision', 'feedback'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → test
# [test] 更新 ['feedback', 'test_passed'] → review
# [review] 更新 ['feedback', 'review_passed', 'score'] → approve
# [暫停] 執行「approve」之前需要人工確認
# interrupted approve 4
#
# - 主管意見：請加上 wage 必須大於 0 的檢查
#
# 請依照審查意見修改，只輸出完整的新版本。
# ```
#
# 主管的意見透過 feedback 欄位傳給了工程師，格式和測試失敗、審查意見完全一樣。這次主管滿意了，我們把 resume() 的回傳值直接當成檢查點，再恢復一次：

# %%
result = flow.resume(result, {"approved": True})
print(result["status"])
print(result["state"]["code"])
print([t["node"] for t in result["state"]["_trace"]])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [approve] 更新 ['code', 'decision'] → END
# finished
# FIRST_RATE = 1.34   # 前 2 小時的倍率
# SECOND_RATE = 1.67  # 第 3、4 小時的倍率
# MAX_HOURS = 4
#
# def overtime_pay(hours, wage):
#     """計算平日加班費，回傳四捨五入後的整數金額"""
#     if not 0 <= hours <= MAX_HOURS:
#         raise ValueError(f"平日加班時數必須介於 0 到 {MAX_HOURS} 小時，收到 {hours}")
#     if wage <= 0:
#         raise ValueError(f"時薪必須大於 0，收到 {wage}")
#     first = min(hours, 2) * wage * FIRST_RATE
#     second = max(hours - 2, 0) * wage * SECOND_RATE
#     return round(first + second)
# ['write', 'test', 'write', 'test', 'review', 'write', 'test', 'review', 'approve', 'write', 'test', 'review', 'approve']
# ```
#
# ### STEP 6：測試放棄的路線
#
# 最後確認一下，如果工程師一直寫不出正確的程式，流程會不會乖乖停下來。這次三版都交出有錯誤的 buggy，審查員一次都不會被呼叫，所以給它一個空的劇本：

# %%
coder = ScriptMember("工程師", "撰寫 Python 程式", [buggy, buggy, buggy])
flow = build_coding_flow(coder, TestRunner(CASES), Judge(ScriptLLM([]), CODE_RUBRIC), max_rounds=3)
result = flow.run({"task": TASK}, verbose=False)
print(result["status"], result["state"]["message"])
print([t["node"] for t in result["state"]["_trace"]])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# finished 嘗試 3 次仍未通過，請人工處理
# ['write', 'test', 'write', 'test', 'write', 'test', 'give_up']
# ```
