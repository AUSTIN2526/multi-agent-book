# -*- coding: utf-8 -*-
# 第 5 章　打造第一個自主 Agent：ReAct 迴圈
# 本檔與 ch05.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 5 章　打造第一個自主 Agent：ReAct 迴圈
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`tools4.py` 收錄了到第 4 章為止的定義。

# %%
from tools4 import *
import time

# %% [markdown]
# ## 5.1 ReAct：思考（Thought）、行動（Action）與觀察（Observation）
#
# 原始論文使用英文的 Thought、Action、Observation 作為標記。在本書中，我們用中文的思考：與最終答案：，而行動與觀察則沿用 Qwen 熟悉的 <tool_call> 與 <tool_response>，這樣原本寫好的解析器與執行器就能直接拿來用。

# %%
REACT_RULES = """# 工作方式
你必須一步一步完成任務。每次回覆都要先寫一行「思考：」，說明你目前知道什麼、下一步要做什麼。
接著只能二選一：
1. 需要資料或計算時：輸出一個或多個 <tool_call>，然後停止，等待工具結果。
2. 已經可以回答時：輸出「最終答案：」，後面接給使用者的完整回答。
不要自己編造工具結果，所有數字都必須來自工具。"""

def build_react_prompt(role_prompt, tools):
    tool_text = "\n".join(
        json.dumps(function_to_schema(t), ensure_ascii=False) for t in tools
    )
    return f"""{role_prompt}

# 工具
<tools>
{tool_text}
</tools>
呼叫工具的格式：
<tool_call>
{{"name": "工具名稱", "arguments": {{"參數名稱": "參數值"}}}}
</tool_call>

{REACT_RULES}"""

# %% [markdown]
# 有了格式之後，我們需要一個解析器，把模型的一次回覆拆成思考、行動、最終答案三個部分。行動的部分直接使用 parse_tool_calls()：

# %%
THOUGHT_PATTERN = re.compile(r"思考[:：]\s*(.*?)(?=<tool_call>|最終答案[:：]|$)", re.DOTALL)
FINAL_PATTERN = re.compile(r"最終答案[:：]\s*(.*)", re.DOTALL)

def parse_step(text):
    thought_match = THOUGHT_PATTERN.search(text)
    final_match = FINAL_PATTERN.search(text)
    calls, errors = parse_tool_calls(text)
    return {
        "thought": thought_match.group(1).strip() if thought_match else "",
        "calls": calls,
        "errors": errors,
        "final": final_match.group(1).strip() if final_match else None,
    }

# %% [markdown]
# THOUGHT_PATTERN 中的 (?=...) 稱為前瞻（Lookahead），意思是「匹配到後面出現 <tool_call>、最終答案或文字結尾為止」，但不把後面那一段算進來。[:：] 則同時接受半形與全形的冒號，因為模型兩種都可能寫。我們用三種不同的回覆來測試：

# %%
print(parse_step('思考：需要先把日圓換成台幣。\n<tool_call>\n'
                 '{"name": "convert_currency", "arguments": {"amount": 36000, "currency": "JPY"}}\n'
                 '</tool_call>'))
print(parse_step("思考：資料都齊了。\n最終答案：可以報 3,660 元。"))
print(parse_step("我覺得應該是 3000 元"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'thought': '需要先把日圓換成台幣。', 'calls': [{'name': 'convert_currency', 'arguments': {'amount': 36000, 'currency': 'JPY'}}], 'errors': [], 'final': None}
# {'thought': '資料都齊了。', 'calls': [], 'errors': [], 'final': '可以報 3,660 元。'}
# {'thought': '', 'calls': [], 'errors': [], 'final': None}
# ```
#
# ## 5.2 Agent 迴圈的三個停止條件
#
# 那麼要如何判斷兩次行動是一樣的呢？我們把一步中的所有工具呼叫轉成 JSON 字串，當成字典的鍵來計數：
#
# ```python
# key = json.dumps(step["calls"], ensure_ascii=False, sort_keys=True)
# seen[key] = seen.get(key, 0) + 1
# ```
#
# ## 5.3 讓 Agent 的每一步都看得見：日誌與追蹤
#
# 到目前為止，我們都是用 print() 印出每一輪的工具呼叫。但當 Agent 越來越複雜，甚至有好幾個 Agent 同時工作時，散落各處的 print() 就不夠用了。我們需要一份執行紀錄（Trace），把每一步的思考、行動、觀察與花費時間都存下來，等執行完畢後再一次檢視，或是存成檔案留待之後比較。

# %%
class Trace:
    def __init__(self, agent_name, task):
        self.agent_name = agent_name
        self.task = task
        self.steps = []

    def add(self, **record):
        record["step"] = len(self.steps) + 1
        self.steps.append(record)

    def show(self):
        print(f"===== {self.agent_name} 的執行紀錄 =====")
        print(f"任務：{self.task}")
        for s in self.steps:
            print(f"--- 第 {s['step']} 步（{s['seconds']:.1f} 秒）---")
            if s.get("thought"):
                print(f"思考：{s['thought']}")
            for call, obs in zip(s.get("calls", []), s.get("observations", [])):
                print(f"行動：{call['name']}({call['arguments']})")
                print(f"觀察：{obs}")
            if s.get("note"):
                print(f"備註：{s['note']}")
            if s.get("final"):
                print(f"最終答案：{s['final']}")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"agent": self.agent_name, "task": self.task,
                       "steps": self.steps}, f, ensure_ascii=False, indent=2)

# %% [markdown]
# ## 5.4 程式碼實作與解析
#
# ### STEP 1：準備出差工具
#
# 除了 calculator() 之外，我們再準備兩個新工具。lookup_policy() 用來查詢報帳規定，convert_currency() 則把外幣換算成台幣：

# %%
POLICY = {
    "住宿": "每晚上限新台幣 2,500 元，超過部分自付",
    "餐費": "每日上限新台幣 600 元",
    "交通": "高鐵、捷運與計程車可實報實銷，需附收據",
}
RATES = {"JPY": 0.21, "USD": 32.0, "EUR": 35.0}

def lookup_policy(item: str):
    """查詢公司的差旅報帳規定
    item: 費用類別，只能是 住宿、餐費、交通 其中之一
    """
    if item not in POLICY:
        return {"error": f"沒有「{item}」的規定", "available": list(POLICY)}
    return {"item": item, "rule": POLICY[item]}

def convert_currency(amount: float, currency: str):
    """把外幣換算成新台幣（使用本書的範例匯率）
    amount: 外幣金額
    currency: 幣別代碼，例如 JPY、USD、EUR
    """
    currency = currency.upper()
    if currency not in RATES:
        return {"error": f"不支援的幣別 {currency}", "available": list(RATES)}
    return {"twd": round(amount * RATES[currency], 2), "rate": RATES[currency]}

print(convert_currency(36000, "jpy"))
print(lookup_policy("機票"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'twd': 7560.0, 'rate': 0.21}
# {'error': '沒有「機票」的規定', 'available': ['住宿', '餐費', '交通']}
# ```
#
# ### STEP 2：建立 Agent 類別
#
# 現在我們把前面的元件全部組合起來。請留意程式中標示的三個停止條件：

# %%
FORMAT_REMINDER = "請依照格式回覆：先寫「思考：」，再輸出 <tool_call> 或「最終答案：」。"

class Agent:
    def __init__(self, name, llm, tools, role_prompt, max_steps=6, max_repeat=2):
        self.name = name
        self.llm = llm
        self.registry = {t.__name__: t for t in tools}
        self.system_prompt = build_react_prompt(role_prompt, tools)
        self.max_steps = max_steps
        self.max_repeat = max_repeat

    def run(self, task):
        trace = Trace(self.name, task)
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task}]
        seen = {}
        for _ in range(self.max_steps):
            start = time.perf_counter()
            reply = self.llm.chat(messages, temperature=0, max_new_tokens=512)
            step = parse_step(reply)
            messages.append({"role": "assistant", "content": reply})

            # 停止條件一：得到最終答案
            if step["final"] is not None and not step["calls"]:
                trace.add(thought=step["thought"], final=step["final"],
                          seconds=time.perf_counter() - start)
                return {"status": "finished", "answer": step["final"], "trace": trace}

            # 格式錯誤：提醒後進入下一步
            if not step["calls"]:
                note = "格式錯誤：" + ("；".join(step["errors"])
                                     or "沒有工具呼叫也沒有最終答案")
                messages.append({"role": "user", "content": FORMAT_REMINDER})
                trace.add(thought=step["thought"], note=note,
                          seconds=time.perf_counter() - start)
                continue

            # 停止條件三：重複相同的行動
            key = json.dumps(step["calls"], ensure_ascii=False, sort_keys=True)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > self.max_repeat:
                trace.add(thought=step["thought"], calls=step["calls"], observations=[],
                          note="重複相同的行動，強制停止",
                          seconds=time.perf_counter() - start)
                return {"status": "repeated", "answer": None, "trace": trace}

            observations, responses = [], []
            for call in step["calls"]:
                output = execute_tool(self.registry, call)
                observations.append(output)
                responses.append(format_tool_response(call, output))
            messages.append({"role": "user", "content": "\n".join(responses)})
            trace.add(thought=step["thought"], calls=step["calls"],
                      observations=observations, seconds=time.perf_counter() - start)

        # 停止條件二：達到最大步數
        return {"status": "max_steps", "answer": None, "trace": trace}

# %% [markdown]
# ### STEP 3：用劇本測試正常流程
#
# 我們使用 ScriptLLM，寫一份理想的三步劇本：第一步同時換算匯率與查詢規定，第二步計算可報金額，第三步給出最終答案：

# %%
script = [
    '思考：使用者的費用是日圓，我要先換算成台幣，同時查詢住宿與餐費的規定。\n'
    '<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 12000, "currency": "JPY"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "convert_currency", "arguments": {"amount": 3000, "currency": "JPY"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "lookup_policy", "arguments": {"item": "住宿"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "lookup_policy", "arguments": {"item": "餐費"}}\n</tool_call>',
    '思考：住宿每晚 2520 元超過上限 2500 元，只能報 2500 元；餐費每天 630 元超過上限 600 元，'
    '只能報 600 元。三天可報金額要用計算機算。\n'
    '<tool_call>\n{"name": "calculator", "arguments": {"expression": "(2500 + 600) * 3"}}\n</tool_call>',
    '思考：可報 9300 元，資料都齊了。\n最終答案：三天共可報新台幣 9,300 元。'
    '住宿每晚約 2,520 元、餐費每天約 630 元，皆略超過公司上限，超出部分共 150 元需自付。',
]
ROLE = "你是一位公司的出差費用助理，負責幫同事計算可以報帳的金額。"
TOOLS = [calculator, convert_currency, lookup_policy]

agent = Agent("出差費用助理", ScriptLLM(script), TOOLS, ROLE)
result = agent.run("我去日本出差 3 天，住宿每晚 12000 日圓，餐費每天 3000 日圓，總共可以報多少台幣？")
print(result["status"])
result["trace"].show()
result["trace"].save("trace_demo.json")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# finished
# ===== 出差費用助理 的執行紀錄 =====
# 任務：我去日本出差 3 天，住宿每晚 12000 日圓，餐費每天 3000 日圓，總共可以報多少台幣？
# --- 第 1 步（0.0 秒）---
# 思考：使用者的費用是日圓，我要先換算成台幣，同時查詢住宿與餐費的規定。
# 行動：convert_currency({'amount': 12000, 'currency': 'JPY'})
# 觀察：{'result': {'twd': 2520.0, 'rate': 0.21}}
# 行動：convert_currency({'amount': 3000, 'currency': 'JPY'})
# 觀察：{'result': {'twd': 630.0, 'rate': 0.21}}
# 行動：lookup_policy({'item': '住宿'})
# 觀察：{'result': {'item': '住宿', 'rule': '每晚上限新台幣 2,500 元，超過部分自付'}}
# 行動：lookup_policy({'item': '餐費'})
# 觀察：{'result': {'item': '餐費', 'rule': '每日上限新台幣 600 元'}}
# --- 第 2 步（0.0 秒）---
# 思考：住宿每晚 2520 元超過上限 2500 元，只能報 2500 元；餐費每天 630 元超過上限 600 元，只能報 600 元。三天可報金額要用計算機算。
# 行動：calculator({'expression': '(2500 + 600) * 3'})
# 觀察：{'result': 9300}
# --- 第 3 步（0.0 秒）---
# 思考：可報 9300 元，資料都齊了。
# 最終答案：三天共可報新台幣 9,300 元。住宿每晚約 2,520 元、餐費每天約 630 元，皆略超過公司上限，超出部分共 150 元需自付。
# ```
#
# ### STEP 4：測試三種異常情況
#
# 接下來用三份壞劇本，分別測試格式錯誤後的修正、重複行動，以及步數用光的情況：

# %%
# 第一步格式錯誤，第二步改正
bad_format = ScriptLLM(["我覺得大概三千元吧。",
                        "思考：我需要更多資訊。\n最終答案：請問你出差幾天？"])
r = Agent("測試", bad_format, TOOLS, ROLE).run("幫我算出差費")
print(r["status"], [s.get("note") or s.get("final") for s in r["trace"].steps])

# 不斷重複同一個行動
repeat = ScriptLLM(['思考：再算一次。\n<tool_call>{"name": "calculator", '
                    '"arguments": {"expression": "1+1"}}</tool_call>'] * 5)
r = Agent("測試", repeat, TOOLS, ROLE).run("測試")
print(r["status"], len(r["trace"].steps))

# 每一步都不一樣，但永遠不結束
endless = ScriptLLM([f'思考：第 {i} 步。\n<tool_call>{{"name": "calculator", '
                     f'"arguments": {{"expression": "{i}+1"}}}}</tool_call>' for i in range(10)])
r = Agent("測試", endless, TOOLS, ROLE, max_steps=3).run("測試")
print(r["status"], len(r["trace"].steps))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# finished ['格式錯誤：沒有工具呼叫也沒有最終答案', '請問你出差幾天？']
# repeated 3
# max_steps 3
# ```
#
# ### STEP 5：換上真正的 Qwen
#
# 最後，把劇本換成真正的模型：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
agent = Agent("出差費用助理", llm, TOOLS, ROLE)
result = agent.run("我去日本出差 3 天，住宿每晚 12000 日圓，餐費每天 3000 日圓，總共可以報多少台幣？")
print(result["status"])
result["trace"].show()

# %% [markdown]
# 書中的執行結果：
#
# ```text
# finished
# ===== 出差費用助理 的執行紀錄 =====
# 任務：我去日本出差 3 天，住宿每晚 12000 日圓，餐費每天 3000 日圓，總共可以報多少台幣？
# --- 第 1 步（3.8 秒）---
# 思考：費用是日圓，需要先換算成台幣，並確認住宿與餐費的報帳上限。
# 行動：convert_currency({'amount': 12000, 'currency': 'JPY'})
# 觀察：{'result': {'twd': 2520.0, 'rate': 0.21}}
# 行動：convert_currency({'amount': 3000, 'currency': 'JPY'})
# 觀察：{'result': {'twd': 630.0, 'rate': 0.21}}
# 行動：lookup_policy({'item': '住宿'})
# 觀察：{'result': {'item': '住宿', 'rule': '每晚上限新台幣 2,500 元，超過部分自付'}}
# 行動：lookup_policy({'item': '餐費'})
# 觀察：{'result': {'item': '餐費', 'rule': '每日上限新台幣 600 元'}}
# --- 第 2 步（2.6 秒）---
# 思考：住宿 2520 元超過上限，以 2500 元計算；餐費 630 元超過上限，以 600 元計算，再乘以 3 天。
# 行動：calculator({'expression': '(2500 + 600) * 3'})
# 觀察：{'result': 9300}
# --- 第 3 步（3.1 秒）---
# 思考：已經得到可報金額。
# 最終答案：這次出差 3 天可報帳新台幣 9,300 元。住宿與餐費都略高於公司上限，超出的部分需要自付。
# ```
