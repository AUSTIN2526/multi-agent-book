# -*- coding: utf-8 -*-
"""miniagents.workflow：以 State、Node、Edge 描述流程的工作流引擎。"""
import copy, json, time

END = "__end__"

class Workflow:
    def __init__(self, name="workflow"):
        self.name = name
        self.nodes = {}
        self.edges = {}
        self.routers = {}
        self.start = None
        self.interrupt_before = set()

    def add_node(self, name, fn):
        if name in self.nodes or name == END:
            raise ValueError(f"節點名稱「{name}」重複或不可使用")
        self.nodes[name] = fn
        if self.start is None:
            self.start = name
        return self

    def add_edge(self, src, dst):
        self.edges[src] = dst
        return self

    def add_conditional_edge(self, src, router, mapping):
        self.routers[src] = (router, mapping)
        return self

    def add_interrupt_before(self, name):
        self.interrupt_before.add(name)
        return self

    def set_start(self, name):
        self.start = name
        return self

    def next_node(self, node, state):
        if node in self.routers:
            router, mapping = self.routers[node]
            key = router(state)
            if key not in mapping:
                raise ValueError(f"「{node}」的路由回傳了未定義的分支「{key}」")
            return mapping[key]
        return self.edges[node]

    def run(self, state, max_steps=30, verbose=True, start_at=None, skip_interrupt=False):
        errors = self.validate()
        if errors:
            raise ValueError("流程圖有問題：" + "；".join(errors))
        state = copy.deepcopy(state)
        state.setdefault("_trace", [])
        node = start_at or self.start
        for _ in range(max_steps):
            if node == END:
                return {"status": "finished", "state": state}
            if node in self.interrupt_before and not skip_interrupt:
                if verbose:
                    print(f"[暫停] 執行「{node}」之前需要人工確認")
                return {"status": "interrupted", "state": state, "next": node}
            skip_interrupt = False
            start = time.time()
            updates = self.nodes[node](state) or {}
            state.update(updates)
            nxt = self.next_node(node, state)
            state["_trace"].append({"node": node, "updated": sorted(updates), "next": nxt,
                                    "seconds": round(time.time() - start, 2)})
            if verbose:
                print(f"[{node}] 更新 {sorted(updates)} → {nxt.replace(END, 'END')}")
            node = nxt
        return {"status": "max_steps", "state": state, "next": node}

    def validate(self):
        errors = []
        names = set(self.nodes)
        if self.start not in names:
            errors.append(f"起點「{self.start}」不存在")
        for src, dst in self.edges.items():
            if src not in names:
                errors.append(f"邊的起點「{src}」不存在")
            if dst != END and dst not in names:
                errors.append(f"「{src}」連到不存在的節點「{dst}」")
        for src, (_, mapping) in self.routers.items():
            if src not in names:
                errors.append(f"條件邊的起點「{src}」不存在")
            for key, dst in mapping.items():
                if dst != END and dst not in names:
                    errors.append(f"「{src}」的分支「{key}」連到不存在的節點「{dst}」")
        for name in self.interrupt_before - names:
            errors.append(f"要暫停的節點「{name}」不存在")
        for name in names:
            if name in self.edges and name in self.routers:
                errors.append(f"「{name}」同時有一般邊與條件邊")
            if name not in self.edges and name not in self.routers:
                errors.append(f"「{name}」沒有出口，流程會停在這裡")
        reached, todo = set(), [self.start]
        while todo:
            node = todo.pop()
            if node in reached or node not in names:
                continue
            reached.add(node)
            todo.append(self.edges.get(node))
            todo += list(self.routers.get(node, (None, {}))[1].values())
        for name in sorted(names - reached):
            errors.append(f"「{name}」從起點永遠走不到")
        return errors

    def to_mermaid(self):
        lines = ["flowchart TD"]
        for src in self.nodes:
            if src in self.edges:
                lines.append(f"    {src} --> {self.edges[src]}")
            for key, dst in self.routers.get(src, (None, {}))[1].items():
                lines.append(f"    {src} -- {key} --> {dst}")
        return "\n".join(lines).replace(END, "END")

    def resume(self, checkpoint, human_input=None, verbose=True, **kwargs):
        state = copy.deepcopy(checkpoint["state"])
        state.update(human_input or {})
        return self.run(state, start_at=checkpoint["next"], skip_interrupt=True, verbose=verbose, **kwargs)

def save_checkpoint(result, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"state": result["state"], "next": result["next"]}, f, ensure_ascii=False, indent=2)

def load_checkpoint(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
