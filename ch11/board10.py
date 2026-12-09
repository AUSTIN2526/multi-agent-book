# -*- coding: utf-8 -*-
"""第 10 章：共享狀態與平行執行

本章 Notebook 中寫過的類別、函式與常數。之後的章節用
    from board10 import *
就能直接使用這些元件，也會一併匯入前面章節的內容。
"""
import json, re, time, os
import json, threading
from concurrent.futures import ThreadPoolExecutor
import time
from market import search_reviews, sales_summary, lookup_product
from plan9 import *


HANDOFF_RULE = """# 交接格式
你的最終答案會交給團隊中的下一位成員，請依照以下格式撰寫：
結論：一到三句話，寫出你的發現
依據：條列支持結論的數字與出處
待確認：查不到或不確定的地方，沒有就寫「無」"""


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


class LockedLLM:
    def __init__(self, llm):
        self.llm = llm
        self.lock = threading.Lock()

    def chat(self, messages, **kwargs):
        with self.lock:
            return self.llm.chat(messages, **kwargs)


def chat_batch(llm, batch_messages, max_new_tokens=512):
    tok = llm.tokenizer
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for m in batch_messages]
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    inputs = tok(texts, return_tensors="pt", padding=True).to(llm.model.device)
    with torch.no_grad():
        output_ids = llm.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=tok.pad_token_id)
    prompt_len = inputs["input_ids"].shape[1]
    return [tok.decode(ids[prompt_len:], skip_special_tokens=True).strip() for ids in output_ids]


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


def call(tool, **args):
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


REPORT_WRITER = RoleSpec(
    name="報告撰寫員", goal="把各分析員的成果寫成一頁市場調查摘要。",
    inputs="工作說明、各分析員的交接摘要，以及可能存在的數據矛盾。",
    output_format="分為「顧客評價」、「銷售趨勢」、「競品比較」、「建議」四段。",
    rules=["只能使用參考資料中的數字", "數據有矛盾時，要寫出兩種說法與可能的原因"])
