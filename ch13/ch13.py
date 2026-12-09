# -*- coding: utf-8 -*-
# 第 13 章　綜合專題：打造 AI 研究報告團隊
# 本檔與 ch13.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 13 章　綜合專題：打造 AI 研究報告團隊
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用第 12 章的 `miniagents` 套件（已附在本資料夾），測試時使用可以預測結果的假模型 `ScriptLLM` 與 `ScriptMember`。

# %%
from tools4 import ScriptLLM
from plan9 import ScriptMember

# %% [markdown]
# ## 13.1 專題需求與系統架構
#
# 本章節的程式分成兩個檔案，加上 miniagents 套件：
#
# ```text
# research_project/
# ├── miniagents/          # 第 12 章的套件
# ├── knowledge.py         # 研究資料與檢索器
# ├── research_team.py     # 四個角色與工作流
# └── run_research.py      # 執行與測試
# ```
#
# ## 13.2 Planner、Researcher（RAG）、Writer、Reviewer 實作
#
# ### STEP 1：建立研究資料庫
#
# 請建立 knowledge.py。DOCS 存放四份文件，build_retriever() 則把它們切塊、建立混合檢索器。每個區塊都記錄來源名稱（source）與區塊編號（chunk），稍後會組成【交通局年報-2】這樣的出處編號。
#
# > 以下程式碼位於 **`knowledge.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# from miniagents.rag import VectorStore, HybridRetriever, chunk_text
#
# DOCS = {
#     "交通局年報": (
#         "晨曦市公共自行車「晨騎」於 2023 年上線，目前共有 320 座站點、4,800 輛自行車。"
#         "2025 年全年騎乘量為 612 萬人次，較 2024 年成長 18%。"
#         "每趟平均騎乘時間為 14 分鐘，八成以上的旅次在 30 分鐘內完成。"
#         "上午 7 點至 9 點與下午 5 點至 7 點兩個尖峰時段，合計占全日騎乘量的 46%。"
#         "位於捷運站 300 公尺內的站點雖然只占站點總數的三成，卻貢獻了 58% 的騎乘量。"
#     ),
#     "使用者問卷": (
#         "交通局於 2025 年 10 月針對晨騎使用者進行問卷調查，共回收有效問卷 1,200 份。"
#         "整體滿意度為 72%。"
#         "最常見的抱怨依序為：尖峰時段捷運站無車可借（38%）、目的地站點無位可還（27%）、"
#         "車輛故障未修復（19%）以及 App 操作不穩定（11%）。"
#         "對於未來希望增加的服務，有 41% 的受訪者希望引進電動輔助自行車，"
#         "33% 希望增加住宅區的站點。"
#     ),
#     "營運商報告": (
#         "晨騎由晨光運輸公司負責營運。每輛車平均每日週轉 3.5 次。"
#         "目前配置 12 輛調度車，主要在夜間把車輛從滿站載往空站，白天尖峰時段的調度能量明顯不足。"
#         "車輛故障報修後，平均需要 2.6 天才能修復上線。"
#         "2025 年營收為 1.9 億元，扣除成本後虧損 2,300 萬元。"
#         "營運商計畫於 2026 年導入 600 輛電動輔助自行車，並把報修處理時間縮短到 1 天以內。"
#     ),
#     "議會紀錄": (
#         "在 2025 年 11 月的市議會交通委員會中，多位議員質詢晨騎尖峰時段調度不足的問題。"
#         "議員建議參考其他城市的做法，提供「還車獎勵」：使用者把車還到缺車站點時，每次折抵 5 元。"
#         "交通局回應，將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵，"
#         "並要求營運商在尖峰時段增加白天調度班次。"
#     ),
# }
#
# SEARCH_INSTRUCTION = "Given a research question, retrieve passages that help answer it"
#
# def build_retriever(embedder, chunk_size=80):
#     store = VectorStore(embedder, instruction=SEARCH_INSTRUCTION)
#     for source, text in DOCS.items():
#         chunks = chunk_text(text, chunk_size=chunk_size, overlap_sentences=0)
#         store.add(chunks, [{"source": source, "chunk": i} for i in range(len(chunks))])
#     return HybridRetriever(store)
# ```

# %%
# 匯入 knowledge.py 用到的套件與其中的定義
from miniagents.rag import VectorStore, HybridRetriever, chunk_text
from knowledge import DOCS, SEARCH_INSTRUCTION, build_retriever

# %% [markdown]
# ### STEP 2：建立研究員的搜尋工具
#
# make_search_tool() 是為校規設計的，函式名稱與說明都和校規有關。我們仿照它寫一個通用的版本，請建立 research_team.py：
#
# > 以下程式碼位於 **`research_team.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# import json, re
# from miniagents import (Agent, LLMWorker, RoleSpec, Judge, ProgramChecker, Workflow, END,
#                         check_numbers, make_keyword_check, review_all, run_parallel, parse_json)
# from miniagents.rag import rerank
# from miniagents.review import REVISE_TEMPLATE
#
# DOC_INSTRUCTION = "Given a research question, judge whether the document passage helps answer it"
#
# def make_doc_search_tool(retriever, reranker, top_n=3, min_score=0.1):
#     def search_docs(query: str):
#         """搜尋研究資料庫，回傳最相關的段落與出處編號
#         query: 要搜尋的內容，例如 尖峰時段 騎乘量
#         """
#         hits = retriever.search(query, top_k=8)
#         best = rerank(reranker, query, hits, DOC_INSTRUCTION, top_n=top_n, min_score=min_score)
#         if not best:
#             return {"message": "資料庫中找不到相關內容"}
#         return [{"ref": f"{h['source']}-{h['chunk'] + 1}", "text": h["text"]} for h in best]
#     return search_docs
# ```

# %%
# 匯入 research_team.py 用到的套件與其中的定義
import json, re
from miniagents import (Agent, LLMWorker, RoleSpec, Judge, ProgramChecker, Workflow, END,
                        check_numbers, make_keyword_check, review_all, run_parallel, parse_json)
from miniagents.rag import rerank
from miniagents.review import REVISE_TEMPLATE
from research_team import DOC_INSTRUCTION, make_doc_search_tool

# %% [markdown]
# 我們先用第 6、7 章的假模型 CharEmbedder 與 OverlapReranker 測試一下搜尋結果：

# %%
from knowledge import build_retriever
from miniagents.rag import CharEmbedder, OverlapReranker

search_docs = make_doc_search_tool(build_retriever(CharEmbedder()), OverlapReranker())
print(search_docs("還車獎勵"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [{'ref': '議會紀錄-2', 'text': '議員建議參考其他城市的做法，提供「還車獎勵」：使用者把車還到缺車站點時，每次折抵 5 元。'}, {'ref': '議會紀錄-3', 'text': '交通局回應，將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵，並要求營運商在尖峰時段增加白天調度班次。'}]
# ```
#
# ### STEP 3：實作規劃者
#
# 規劃者的工作很單純：把研究題目拆成 2～4 個子問題，並為每個子問題取一個章節名稱。章節名稱非常重要，因為它會成為報告的骨架，審查員也會檢查報告中是否每個章節都有出現。

# %%
PLANNER_PROMPT = """你是研究團隊的規劃者，負責把研究題目拆成 2～{max_q} 個子問題，交給研究員分頭查資料。
# 規則
- 每個子問題只問一件事，而且要能從資料中查到答案
- 子問題之間不要重疊，合起來要能完整回答研究題目
- section 是這個子問題在報告中的章節名稱，4～8 個字
# 輸出格式
只輸出 JSON：
{{"sub_questions": [{{"id": "q1", "question": "子問題", "section": "章節名稱"}}]}}"""

def validate_subquestions(plan, max_q=4):
    if not isinstance(plan, dict) or not isinstance(plan.get("sub_questions"), list):
        return ["必須是包含 sub_questions 串列的物件"]
    items = plan["sub_questions"]
    errors = []
    if not 2 <= len(items) <= max_q:
        errors.append(f"子問題必須有 2～{max_q} 個，目前有 {len(items)} 個")
    ids = [q.get("id") for q in items if isinstance(q, dict)]
    if len(ids) != len(set(ids)):
        errors.append("子問題的 id 有重複")
    for q in items:
        if not isinstance(q, dict) or not q.get("question") or not q.get("section"):
            errors.append(f"子問題格式錯誤：{q}")
    return errors

def make_plan(llm, question, max_q=4, retries=2):
    messages = [{"role": "system", "content": PLANNER_PROMPT.format(max_q=max_q)},
                {"role": "user", "content": f"研究題目：{question}"}]
    for _ in range(retries):
        raw = llm.chat(messages, temperature=0, max_new_tokens=500)
        try:
            plan = parse_json(raw)
        except json.JSONDecodeError:
            errors = ["輸出不是合法的 JSON"]
        else:
            errors = validate_subquestions(plan, max_q)
            if not errors:
                return plan["sub_questions"]
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": "有以下問題，請修正後重新輸出：\n" + "\n".join(errors)}]
    return [{"id": "q1", "question": question, "section": "研究結果"}]

# %% [markdown]
# 我們用 ScriptLLM 測試，第一次故意只給一個籠統的子問題：

# %%
QUESTION = "晨曦市公共自行車「晨騎」的使用現況、主要問題與改善方向"
plan_bad = '{"sub_questions": [{"id": "q1", "question": "晨騎好不好？", "section": "整體評估"}]}'
plan_ok = json.dumps({"sub_questions": [
    {"id": "q1", "question": "晨騎目前的使用量與使用特性為何？", "section": "使用現況"},
    {"id": "q2", "question": "使用者與營運上遇到哪些主要問題？", "section": "主要問題"},
    {"id": "q3", "question": "目前有哪些改善計畫或建議？", "section": "改善方向"}]}, ensure_ascii=False)
print(make_plan(ScriptLLM([plan_bad, plan_ok]), QUESTION))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [{'id': 'q1', 'question': '晨騎目前的使用量與使用特性為何？', 'section': '使用現況'}, {'id': 'q2', 'question': '使用者與營運上遇到哪些主要問題？', 'section': '主要問題'}, {'id': 'q3', 'question': '目前有哪些改善計畫或建議？', 'section': '改善方向'}]
# ```
#
# ### STEP 4：實作研究員
#
# 研究員是一個 ReAct Agent，唯一的工具是 search_docs。它的角色提示結合了標註出處的要求，以及交接格式：

# %%
RESEARCHER_PROMPT = """你是研究團隊的研究員，負責用 search_docs 查資料，回答分配給你的子問題。
# 規則
- 所有數字與事實都必須來自 search_docs 的結果，不可以憑記憶回答
- 每一項事實後面都要用【出處編號】標註來源，例如【交通局年報-2】
- 換不同的關鍵字多查幾次，查不到的部分寫在「待確認」
# 交接格式
結論：一到三句話
依據：條列事實，每一條都要有【出處編號】
待確認：查不到或不確定的地方，沒有就寫「無」"""

def make_researcher(llm, search_tool, max_steps=6):
    return Agent("研究員", llm, [search_tool], RESEARCHER_PROMPT, max_steps=max_steps)

# %% [markdown]
# 我們讓一位研究員負責第二個子問題，用 ScriptLLM 扮演它的模型，看看它的工作過程：

# %%
def call(tool, **args):
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"

NOTE_Q2 = ("結論：主要問題是尖峰時段借還車困難與故障修復太慢，根源在於白天調度不足。\n依據：\n"
           "- 整體滿意度為 72%【使用者問卷-1】\n"
           "- 最常見的抱怨是尖峰時段捷運站無車可借（38%）與無位可還（27%）【使用者問卷-2】\n"
           "- 19% 抱怨車輛故障未修復，報修後平均 2.6 天才修復【使用者問卷-2】【營運商報告-2】\n"
           "- 調度車主要在夜間作業，白天尖峰時段調度能量明顯不足【營運商報告-1】\n"
           "待確認：App 操作不穩定（11%）的原因，資料中沒有說明")
script_q2 = ["思考：先查問卷中的抱怨。\n" + call("search_docs", query="問卷 抱怨"),
             "思考：再查故障與調度。\n" + call("search_docs", query="車輛故障 修復")
                 + "\n" + call("search_docs", query="調度 尖峰"),
             "思考：資料足夠了。\n最終答案：" + NOTE_Q2]
result = make_researcher(ScriptLLM(script_q2), search_docs).run("使用者與營運上遇到哪些主要問題？")
result["trace"].show()

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ===== 研究員 的執行紀錄 =====
# 任務：使用者與營運上遇到哪些主要問題？
# --- 第 1 步（0.0 秒）---
# 思考：先查問卷中的抱怨。
# 行動：search_docs({'query': '問卷 抱怨'})
# 觀察：{'result': [{'ref': '使用者問卷-1', 'text': '交通局於 2025 年 10 月針對晨騎使用者進行問卷調查，共回收有效問卷 1,200 份。整體滿意度為 72%。'}, {'ref': '使用者問卷-2', 'text': '最常見的抱怨依序為：尖峰時段捷運站無車可借（38%）、目的地站點無位可還（27%）、車輛故障未修復（19%）以及 App 操作不穩定（11%）。'}]}
# --- 第 2 步（0.0 秒）---
# 思考：再查故障與調度。
# 行動：search_docs({'query': '車輛故障 修復'})
# 觀察：{'result': [{'ref': '營運商報告-2', 'text': '車輛故障報修後，平均需要 2.6 天才能修復上線。2025 年營收為 1.9 億元，扣除成本後虧損 2,300 萬元。'}, {'ref': '使用者問卷-2', 'text': '最常見的抱怨依序為：尖峰時段捷運站無車可借（38%）、目的地站點無位可還（27%）、車輛故障未修復（19%）以及 App 操作不穩定（11%）。'}, {'ref': '營運商報告-1', 'text': '晨騎由晨光運輸公司負責營運。每輛車平均每日週轉 3.5 次。目前配置 12 輛調度車，主要在夜間把車輛從滿站載往空站，白天尖峰時段的調度能量明顯不足。'}]}
# 行動：search_docs({'query': '調度 尖峰'})
# 觀察：{'result': [{'ref': '營運商報告-1', 'text': '晨騎由晨光運輸公司負責營運。每輛車平均每日週轉 3.5 次。目前配置 12 輛調度車，主要在夜間把車輛從滿站載往空站，白天尖峰時段的調度能量明顯不足。'}, {'ref': '議會紀錄-1', 'text': '在 2025 年 11 月的市議會交通委員會中，多位議員質詢晨騎尖峰時段調度不足的問題。'}, {'ref': '議會紀錄-3', 'text': '交通局回應，將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵，並要求營運商在尖峰時段增加白天調度班次。'}]}
# --- 第 3 步（0.0 秒）---
# 思考：資料足夠了。
# 最終答案：結論：主要問題是尖峰時段借還車困難與故障修復太慢，根源在於白天調度不足。
# 依據：
# - 整體滿意度為 72%【使用者問卷-1】
# - 最常見的抱怨是尖峰時段捷運站無車可借（38%）與無位可還（27%）【使用者問卷-2】
# - 19% 抱怨車輛故障未修復，報修後平均 2.6 天才修復【使用者問卷-2】【營運商報告-2】
# - 調度車主要在夜間作業，白天尖峰時段調度能量明顯不足【營運商報告-1】
# 待確認：App 操作不穩定（11%）的原因，資料中沒有說明
# ```
#
# ### STEP 5：實作撰寫者
#
# 撰寫者使用 RoleSpec 與 LLMWorker。規則中最重要的兩條是只能使用筆記中的事實與保留出處編號，另外也要求它誠實說明待確認的內容：

# %%
WRITER = RoleSpec(
    name="報告撰寫者",
    goal="根據研究員的筆記，寫出一份結構清楚、每項事實都有出處的研究報告。",
    inputs="研究題目、章節清單，以及研究員的筆記。",
    output_format="以「# 題目」開頭，每個章節用「## 章節名稱」，最後加上「## 結論」。",
    rules=["只能使用筆記中的事實與數字，不可以自行推算或補充",
           "每一項事實後面都要保留筆記中的【出處編號】",
           "筆記中標示待確認的內容，要在報告中說明資料不足"])

def render_notes(plan, notes):
    blocks = []
    for q in plan:
        note = notes.get(q["id"], {})
        blocks.append(f"### {q['id']}｜{q['section']}\n子問題：{q['question']}\n"
                      f"{note.get('answer') or '（研究員沒有完成這個子問題）'}")
    return "\n\n".join(blocks)

# %% [markdown]
# ### STEP 6：實作審查員
#
# 審查員分成兩關。第一關是程式檢查，沿用 check_numbers() 與 make_keyword_check()，並新增一個出處檢查：報告中的每一個【出處編號】，都必須出現在研究筆記中。

# %%
REF_PATTERN = re.compile(r"【([^【】]+?-\d+)】")

def check_citations(draft, reference):
    cited = REF_PATTERN.findall(draft)
    if not cited:
        return ["報告中沒有任何【出處編號】"]
    known = set(REF_PATTERN.findall(reference))
    return [f"出處【{r}】不在研究筆記中" for r in sorted(set(cited) - known)]

REPORT_RUBRIC = [
    {"id": "faithfulness", "desc": "內容與研究筆記一致，沒有誇大、曲解或筆記中沒有的推論", "weight": 3},
    {"id": "coverage", "desc": "每個章節都回答了對應的子問題，結論有呼應研究題目", "weight": 2},
    {"id": "readability", "desc": "段落通順、條理清楚，讀者不需要看筆記也能理解", "weight": 1},
]

# %% [markdown]
# ## 13.3 串接與端到端測試
#
# ### STEP 7：用工作流串起整個團隊
#
# 請把以下程式加入 research_team.py。build_research_flow() 接收規劃者的模型、一個產生研究員的函式、撰寫者與審查員，回傳建立好的工作流：
#
# > 以下程式碼位於 **`research_team.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# def build_research_flow(planner_llm, researcher_factory, writer, judge, max_rounds=3,
#                         max_workers=3, human_review=False):
#     def plan(state):
#         return {"plan": make_plan(planner_llm, state["question"])}
#
#     def research(state):
#         jobs = {q["id"]: (lambda q=q: researcher_factory(q).run(q["question"])) for q in state["plan"]}
#         results = run_parallel(jobs, max_workers=max_workers)
#         notes = {qid: {"status": r["status"], "answer": r["answer"] if r["status"] == "finished" else None}
#                  for qid, r in results.items()}
#         return {"notes": notes, "notes_text": render_notes(state["plan"], notes)}
#
#     def write(state):
#         sections = "、".join(q["section"] for q in state["plan"])
#         task = f"研究題目：{state['question']}\n章節：{sections}、結論"
#         if state.get("feedback"):
#             prompt = REVISE_TEMPLATE.format(task=task, reference=state["notes_text"],
#                                             draft=state["draft"], feedback=state["feedback"])
#         else:
#             prompt = f"{task}\n\n# 研究筆記\n{state['notes_text']}"
#         return {"draft": writer.run(prompt)["answer"], "round": state.get("round", 0) + 1, "feedback": ""}
#
#     def review(state):
#         checker = ProgramChecker([check_numbers, check_citations,
#                                   make_keyword_check([q["section"] for q in state["plan"]] + ["結論"])])
#         result = review_all([checker, judge], state["question"], state["draft"], state["notes_text"])
#         history = state.get("reviews", []) + [{"round": state["round"], "passed": result["passed"],
#                                                "score": result["score"], "issues": result["issues"]}]
#         return {"passed": result["passed"], "score": result["score"], "reviews": history,
#                 "feedback": "\n".join(f"- {i}" for i in result["issues"])}
#
#     def route_review(state):
#         if state["passed"]:
#             return "通過"
#         return "重寫" if state["round"] < max_rounds else "放棄"
#
#     def finalize(state):
#         cited = sorted(set(REF_PATTERN.findall(state["draft"])))
#         warning = "" if state["passed"] else "> 注意：本報告未通過自動審查，請人工確認後再使用。\n\n"
#         refs = "\n".join(f"- 【{r}】" for r in cited)
#         return {"report": f"{warning}{state['draft']}\n\n## 參考出處\n{refs}"}
#
#     flow = Workflow("研究報告團隊")
#     flow.add_node("plan", plan)
#     flow.add_node("research", research)
#     flow.add_node("write", write)
#     flow.add_node("review", review)
#     flow.add_node("finalize", finalize)
#     flow.add_edge("plan", "research")
#     flow.add_edge("research", "write")
#     flow.add_edge("write", "review")
#     flow.add_conditional_edge("review", route_review, {"通過": "finalize", "重寫": "write", "放棄": "finalize"})
#     flow.add_edge("finalize", END)
#     if human_review:
#         flow.add_interrupt_before("research")
#     return flow
# ```

# %%
# 匯入 research_team.py 用到的套件與其中的定義
from research_team import build_research_flow

# %% [markdown]
# ### STEP 8：端到端測試
#
# 測試時，每個角色都用可以預測結果的假模型：規劃者與審查員用 ScriptLLM，研究員是真正的 Agent 與真正的搜尋工具、只有模型換成 ScriptLLM，撰寫者則依序交出三個版本。第一版有兩個錯誤（成長率 18% 寫成 81%，以及一個不存在的出處），第二版數字與出處都正確、但結論過度推論，第三版修正了結論。

# %%
NOTES = {
    "q1": ("結論：晨騎使用量持續成長，而且集中在尖峰時段與捷運站周邊。\n依據：\n"
           "- 2025 年全年騎乘量 612 萬人次，較 2024 年成長 18%【交通局年報-2】\n"
           "- 兩個尖峰時段合計占全日騎乘量的 46%【交通局年報-3】\n"
           "- 捷運站 300 公尺內的站點貢獻了 58% 的騎乘量【交通局年報-4】\n待確認：無"),
    "q2": NOTE_Q2,
    "q3": ("結論：改善方向包括還車獎勵、增加白天調度與導入電動輔助自行車。\n依據：\n"
           "- 議員建議還車獎勵，把車還到缺車站點每次折抵 5 元【議會紀錄-2】\n"
           "- 交通局將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵，並要求增加白天調度班次【議會紀錄-3】\n"
           "- 營運商計畫 2026 年導入 600 輛電動輔助自行車，並把報修處理縮短到 1 天以內【營運商報告-3】\n"
           "- 41% 的受訪者希望引進電動輔助自行車【使用者問卷-3】\n"
           "待確認：還車獎勵的預算與預期成效，資料中沒有說明"),
}
SCRIPTS = {
    "q1": ["思考：先查騎乘量與成長。\n" + call("search_docs", query="騎乘量 成長"),
           "思考：再查尖峰時段的使用情形。\n" + call("search_docs", query="尖峰時段 騎乘量"),
           "思考：資料足夠了。\n最終答案：" + NOTES["q1"]],
    "q2": script_q2,
    "q3": ["思考：查改善措施。\n" + call("search_docs", query="還車獎勵")
               + "\n" + call("search_docs", query="電動輔助自行車"),
           "思考：資料足夠了。\n最終答案：" + NOTES["q3"]],
}

def researcher_factory(q):
    return make_researcher(ScriptLLM(list(SCRIPTS[q["id"]])), search_docs)

v1 = """# 晨騎使用現況與改善方向研究報告
## 使用現況
2025 年騎乘量為 612 萬人次，較前一年成長 81%【交通局年報-2】。
## 主要問題
尖峰時段無車可借（38%）【使用者問卷-2】。
## 改善方向
交通局將試辦還車獎勵【交通局年報-5】。
## 結論
晨騎需要改善調度。"""
v2 = """# 晨騎使用現況與改善方向研究報告
## 使用現況
2025 年晨騎全年騎乘量為 612 萬人次，較 2024 年成長 18%【交通局年報-2】。使用高度集中：兩個尖峰時段占全日騎乘量的 46%【交通局年報-3】，捷運站 300 公尺內的站點貢獻了 58% 的騎乘量【交通局年報-4】。
## 主要問題
整體滿意度為 72%【使用者問卷-1】。最常見的抱怨是尖峰時段捷運站無車可借（38%）與無位可還（27%）【使用者問卷-2】，另有 19% 抱怨故障車未修復，報修後平均 2.6 天才修復【營運商報告-2】。根源在於調度車主要在夜間作業，白天尖峰調度不足【營運商報告-1】。
## 改善方向
交通局將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵【議會紀錄-3】，每次折抵 5 元【議會紀錄-2】；營運商也計畫導入 600 輛電動輔助自行車【營運商報告-3】。
## 結論
只要推行還車獎勵，就能完全解決尖峰缺車的問題。"""
v3 = v2.replace("只要推行還車獎勵，就能完全解決尖峰缺車的問題。",
                "晨騎的使用量持續成長，但需求集中在尖峰與捷運站周邊，造成借還車困難。"
                "還車獎勵與白天調度可望改善這個問題，但預算與成效目前資料不足，建議試辦後再評估。"
                "App 不穩定的原因也有待進一步調查。")
j2 = json.dumps({"issues": ["結論宣稱還車獎勵能「完全解決」缺車問題，筆記中沒有任何成效資料，屬於誇大",
                            "沒有提到筆記中待確認的項目：還車獎勵的預算與成效、App 不穩定的原因"],
                 "scores": {"faithfulness": 2, "coverage": 4, "readability": 4}}, ensure_ascii=False)
j3 = json.dumps({"issues": [], "scores": {"faithfulness": 5, "coverage": 5, "readability": 4}},
                ensure_ascii=False)

writer = ScriptMember("報告撰寫者", "撰寫研究報告", [v1, v2, v3])
judge = Judge(ScriptLLM([j2, j3]), REPORT_RUBRIC)
flow = build_research_flow(ScriptLLM([plan_ok]), researcher_factory, writer, judge)
print(flow.to_mermaid())
result = flow.run({"question": QUESTION})
for r in result["state"]["reviews"]:
    print(r["round"], r["passed"], r["score"], r["issues"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# flowchart TD
#     plan --> research
#     research --> write
#     write --> review
#     review -- 通過 --> finalize
#     review -- 重寫 --> write
#     review -- 放棄 --> finalize
#     finalize --> END
# [plan] 更新 ['plan'] → research
# [research] 更新 ['notes', 'notes_text'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → review
# [review] 更新 ['feedback', 'passed', 'reviews', 'score'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → review
# [review] 更新 ['feedback', 'passed', 'reviews', 'score'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → review
# [review] 更新 ['feedback', 'passed', 'reviews', 'score'] → finalize
# [finalize] 更新 ['report'] → END
# 1 False 0.0 ['數字 81 在參考資料中找不到', '出處【交通局年報-5】不在研究筆記中']
# 2 False 3.0 ['結論宣稱還車獎勵能「完全解決」缺車問題，筆記中沒有任何成效資料，屬於誇大', '沒有提到筆記中待確認的項目：還車獎勵的預算與成效、App 不穩定的原因']
# 3 True 4.83 []
# ```
#
# ### STEP 9：檢視最終報告
#
# STEP 9：檢視最終報告

# %%
print(result["state"]["report"])
with open("report.md", "w", encoding="utf-8") as f:
    f.write(result["state"]["report"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# # 晨騎使用現況與改善方向研究報告
# ## 使用現況
# 2025 年晨騎全年騎乘量為 612 萬人次，較 2024 年成長 18%【交通局年報-2】。使用高度集中：兩個尖峰時段占全日騎乘量的 46%【交通局年報-3】，捷運站 300 公尺內的站點貢獻了 58% 的騎乘量【交通局年報-4】。
# ## 主要問題
# 整體滿意度為 72%【使用者問卷-1】。最常見的抱怨是尖峰時段捷運站無車可借（38%）與無位可還（27%）【使用者問卷-2】，另有 19% 抱怨故障車未修復，報修後平均 2.6 天才修復【營運商報告-2】。根源在於調度車主要在夜間作業，白天尖峰調度不足【營運商報告-1】。
# ## 改善方向
# 交通局將於 2026 年在 30 個捷運站周邊站點試辦還車獎勵【議會紀錄-3】，每次折抵 5 元【議會紀錄-2】；營運商也計畫導入 600 輛電動輔助自行車【營運商報告-3】。
# ## 結論
# 晨騎的使用量持續成長，但需求集中在尖峰與捷運站周邊，造成借還車困難。還車獎勵與白天調度可望改善這個問題，但預算與成效目前資料不足，建議試辦後再評估。App 不穩定的原因也有待進一步調查。
#
# ## 參考出處
# - 【交通局年報-2】
# - 【交通局年報-3】
# - 【交通局年報-4】
# - 【使用者問卷-1】
# - 【使用者問卷-2】
# - 【營運商報告-1】
# - 【營運商報告-2】
# - 【營運商報告-3】
# - 【議會紀錄-2】
# - 【議會紀錄-3】
# ```
#
# ### STEP 10：加入人工確認
#
# 把 human_review 設為 True，流程會在研究員開始工作之前暫停。我們假設使用者看了子問題之後，希望第三個子問題特別注意調度與電動輔助自行車，於是修改後再繼續：

# %%
flow = build_research_flow(ScriptLLM([plan_ok]), researcher_factory,
                           ScriptMember("報告撰寫者", "撰寫研究報告", [v3]),
                           Judge(ScriptLLM([j3]), REPORT_RUBRIC), human_review=True)
result = flow.run({"question": QUESTION}, verbose=False)
print(result["status"], result["next"], [q["section"] for q in result["state"]["plan"]])

new_plan = result["state"]["plan"]
new_plan[2]["question"] = "目前有哪些改善計畫？請特別注意調度與電動輔助自行車。"
result = flow.resume(result, {"plan": new_plan}, verbose=False)
print(result["status"], result["state"]["plan"][2]["question"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# interrupted research ['使用現況', '主要問題', '改善方向']
# finished 目前有哪些改善計畫？請特別注意調度與電動輔助自行車。
# ```
#
# ### STEP 11：換上 Qwen
#
# 最後把所有角色換成真正的模型。規劃者、研究員、撰寫者與審查員共用同一個 Qwen；因為研究員會平行工作，所以用 LockedLLM 包起來。搜尋工具則換成第 6、7 章的 QwenEmbedder 與 QwenReranker：

# %%
from miniagents import QwenLLM, LockedLLM, LLMWorker, Judge
from miniagents.rag import QwenEmbedder, QwenReranker
from knowledge import build_retriever
from research_team import *

llm = LockedLLM(QwenLLM("Qwen/Qwen3-4B-Instruct-2507"))
search_docs = make_doc_search_tool(build_retriever(QwenEmbedder()), QwenReranker(), min_score=0.3)

flow = build_research_flow(
    planner_llm=llm,
    researcher_factory=lambda q: make_researcher(llm, search_docs),
    writer=LLMWorker(llm, WRITER, temperature=0.3, max_new_tokens=1200),
    judge=Judge(llm, REPORT_RUBRIC))
result = flow.run({"question": "晨曦市公共自行車「晨騎」的使用現況、主要問題與改善方向"})
print(result["state"]["report"])
for t in result["state"]["_trace"]:
    print(t["node"], t["seconds"], "秒")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [plan] 更新 ['plan'] → research
# [research] 更新 ['notes', 'notes_text'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → review
# [review] 更新 ['feedback', 'passed', 'reviews', 'score'] → write
# [write] 更新 ['draft', 'feedback', 'round'] → review
# [review] 更新 ['feedback', 'passed', 'reviews', 'score'] → finalize
# [finalize] 更新 ['report'] → END
# # 晨曦市公共自行車「晨騎」研究報告
# ## 使用概況
# 2025 年晨騎全年騎乘量達 612 萬人次，較 2024 年成長 18%【交通局年報-2】……
# （中略）
# ## 結論
# 晨騎的需求明顯成長，但尖峰時段的借還車問題影響使用體驗……
#
# ## 參考出處
# - 【交通局年報-2】
# - 【交通局年報-3】
# （中略）
# plan 6.8 秒
# research 52.3 秒
# write 21.4 秒
# review 0.0 秒
# write 19.7 秒
# review 12.6 秒
# finalize 0.0 秒
# ```
