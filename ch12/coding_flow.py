# coding_flow.py
from miniagents import Workflow, END, extract_code
from miniagents.review import REVISE_TEMPLATE

def build_coding_flow(coder, tester, judge, max_rounds=3):
    def write(state):
        if state.get("feedback"):
            task = REVISE_TEMPLATE.format(task=state["task"], reference="（無）",
                                          draft=state["draft"], feedback=state["feedback"])
        else:
            task = state["task"]
        draft = coder.run(task)["answer"]
        return {"draft": draft, "round": state.get("round", 0) + 1, "feedback": ""}

    def test(state):
        result = tester.review(state["task"], state["draft"])
        return {"test_passed": result["passed"], "feedback": "\n".join(f"- {i}" for i in result["issues"])}

    def review(state):
        result = judge.review(state["task"], extract_code(state["draft"]))
        return {"review_passed": result["passed"], "score": result["score"],
                "feedback": "\n".join(f"- {i}" for i in result["issues"])}

    def approve(state):
        if state.get("approved"):
            return {"decision": "核准", "code": extract_code(state["draft"])}
        return {"decision": "退回", "approved": None,
                "feedback": f"- 主管意見：{state.get('comment', '請再改進')}"}

    def give_up(state):
        return {"code": None, "message": f"嘗試 {state['round']} 次仍未通過，請人工處理"}

    def after_check(passed_key, next_node):
        def router(state):
            if state[passed_key]:
                return "通過"
            return "重寫" if state["round"] < max_rounds else "放棄"
        return router, {"通過": next_node, "重寫": "write", "放棄": "give_up"}

    flow = Workflow("寫程式團隊")
    flow.add_node("write", write)
    flow.add_node("test", test)
    flow.add_node("review", review)
    flow.add_node("approve", approve)
    flow.add_node("give_up", give_up)
    flow.add_edge("write", "test")
    flow.add_conditional_edge("test", *after_check("test_passed", "review"))
    flow.add_conditional_edge("review", *after_check("review_passed", "approve"))
    flow.add_conditional_edge("approve", lambda s: s["decision"], {"核准": END, "退回": "write"})
    flow.add_edge("give_up", END)
    flow.add_interrupt_before("approve")
    return flow
