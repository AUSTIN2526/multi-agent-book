import json, re
from miniagents import (Agent, LLMWorker, RoleSpec, Judge, ProgramChecker, Workflow, END,
                        check_numbers, make_keyword_check, review_all, run_parallel, parse_json)
from miniagents.rag import rerank
from miniagents.review import REVISE_TEMPLATE

DOC_INSTRUCTION = "Given a research question, judge whether the document passage helps answer it"

def make_doc_search_tool(retriever, reranker, top_n=3, min_score=0.1):
    def search_docs(query: str):
        """搜尋研究資料庫，回傳最相關的段落與出處編號
        query: 要搜尋的內容，例如 尖峰時段 騎乘量
        """
        hits = retriever.search(query, top_k=8)
        best = rerank(reranker, query, hits, DOC_INSTRUCTION, top_n=top_n, min_score=min_score)
        if not best:
            return {"message": "資料庫中找不到相關內容"}
        return [{"ref": f"{h['source']}-{h['chunk'] + 1}", "text": h["text"]} for h in best]
    return search_docs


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


QUESTION = "晨曦市公共自行車「晨騎」的使用現況、主要問題與改善方向"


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


def build_research_flow(planner_llm, researcher_factory, writer, judge, max_rounds=3,
                        max_workers=3, human_review=False):
    def plan(state):
        return {"plan": make_plan(planner_llm, state["question"])}

    def research(state):
        jobs = {q["id"]: (lambda q=q: researcher_factory(q).run(q["question"])) for q in state["plan"]}
        results = run_parallel(jobs, max_workers=max_workers)
        notes = {qid: {"status": r["status"], "answer": r["answer"] if r["status"] == "finished" else None}
                 for qid, r in results.items()}
        return {"notes": notes, "notes_text": render_notes(state["plan"], notes)}

    def write(state):
        sections = "、".join(q["section"] for q in state["plan"])
        task = f"研究題目：{state['question']}\n章節：{sections}、結論"
        if state.get("feedback"):
            prompt = REVISE_TEMPLATE.format(task=task, reference=state["notes_text"],
                                            draft=state["draft"], feedback=state["feedback"])
        else:
            prompt = f"{task}\n\n# 研究筆記\n{state['notes_text']}"
        return {"draft": writer.run(prompt)["answer"], "round": state.get("round", 0) + 1, "feedback": ""}

    def review(state):
        checker = ProgramChecker([check_numbers, check_citations,
                                  make_keyword_check([q["section"] for q in state["plan"]] + ["結論"])])
        result = review_all([checker, judge], state["question"], state["draft"], state["notes_text"])
        history = state.get("reviews", []) + [{"round": state["round"], "passed": result["passed"],
                                               "score": result["score"], "issues": result["issues"]}]
        return {"passed": result["passed"], "score": result["score"], "reviews": history,
                "feedback": "\n".join(f"- {i}" for i in result["issues"])}

    def route_review(state):
        if state["passed"]:
            return "通過"
        return "重寫" if state["round"] < max_rounds else "放棄"

    def finalize(state):
        cited = sorted(set(REF_PATTERN.findall(state["draft"])))
        warning = "" if state["passed"] else "> 注意：本報告未通過自動審查，請人工確認後再使用。\n\n"
        refs = "\n".join(f"- 【{r}】" for r in cited)
        return {"report": f"{warning}{state['draft']}\n\n## 參考出處\n{refs}"}

    flow = Workflow("研究報告團隊")
    flow.add_node("plan", plan)
    flow.add_node("research", research)
    flow.add_node("write", write)
    flow.add_node("review", review)
    flow.add_node("finalize", finalize)
    flow.add_edge("plan", "research")
    flow.add_edge("research", "write")
    flow.add_edge("write", "review")
    flow.add_conditional_edge("review", route_review, {"通過": "finalize", "重寫": "write", "放棄": "finalize"})
    flow.add_edge("finalize", END)
    if human_review:
        flow.add_interrupt_before("research")
    return flow
