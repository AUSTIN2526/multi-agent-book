from miniagents import QwenLLM, LockedLLM, LLMWorker, Judge
from miniagents.rag import QwenEmbedder, QwenReranker
from knowledge import build_retriever
from research_team import *
from ops14 import serve, make_safe_search_tool, UNTRUSTED_RULE

llm = LockedLLM(QwenLLM("Qwen/Qwen3-4B-Instruct-2507"))
search_docs = make_safe_search_tool(
    make_doc_search_tool(build_retriever(QwenEmbedder()), QwenReranker(), min_score=0.3))
flow = build_research_flow(
    planner_llm=llm,
    researcher_factory=lambda q: Agent("研究員", llm, [search_docs],
                                       RESEARCHER_PROMPT + "\n" + UNTRUSTED_RULE, max_steps=6),
    writer=LLMWorker(llm, WRITER, temperature=0.3, max_new_tokens=1200),
    judge=Judge(llm, REPORT_RUBRIC))

def run_research(question):
    state = flow.run({"question": question}, verbose=False)["state"]
    return {"report": state["report"], "passed": state["passed"], "rounds": state["round"]}

if __name__ == "__main__":
    server = serve(run_research, port=8000)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
