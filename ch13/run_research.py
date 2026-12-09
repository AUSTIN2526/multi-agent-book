# run_research.py：用真正的 Qwen 模型執行研究報告團隊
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
