# -*- coding: utf-8 -*-
# 第 4 章　讓 Agent 能動手：工具呼叫（Function Calling）
# 本檔與 ch04.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 4 章　讓 Agent 能動手：工具呼叫（Function Calling）
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`assistant3.py` 收錄了到第 3 章為止的定義。

# %%
from assistant3 import *

# %% [markdown]
# ## 4.1 模型不會執行程式：工具呼叫其實是一段特定格式的文字
#
# ## 4.2 工具說明書：用 JSON Schema 描述一個函數
#
# 我們先準備兩個工具。第一個是查詢商品庫存的 check_stock()，為了方便練習，我們用一個字典來模擬商品資料庫：

# %%
INVENTORY = {
    "無線滑鼠": {"price": 590, "stock": 12},
    "機械鍵盤": {"price": 2490, "stock": 0},
    "USB-C 充電線": {"price": 290, "stock": 35},
}

def check_stock(product: str):
    """查詢商品的價格與庫存數量
    product: 商品名稱，例如 無線滑鼠
    """
    if product not in INVENTORY:
        return {"error": f"找不到商品「{product}」", "available": list(INVENTORY)}
    return {"product": product, **INVENTORY[product]}

# %% [markdown]
# 第二個工具是計算機 calculator()。你可能會想直接用 Python 的 eval() 來計算算式，但這非常危險，因為 eval() 可以執行任何程式碼，如果模型（或使用者）寫出一段刪除檔案的指令，它也會照做。因此我們用 Python 內建的 ast 模組，先把算式解析成一棵語法樹，再自己走訪這棵樹，只允許數字與四則運算：

# %%
import ast, operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

def safe_eval(node):
    if isinstance(node, ast.Expression):
        return safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.left), safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](safe_eval(node.operand))
    raise ValueError("只允許數字與 + - * / ** 運算")

def calculator(expression: str):
    """計算數學算式，支援 + - * / ** 與括號
    expression: 要計算的算式，例如 (120 + 80) * 0.9
    """
    tree = ast.parse(expression, mode="eval")
    return safe_eval(tree)

print(calculator("(590 + 290 * 2) * 0.9"))
print(calculator("__import__('os').system('ls')"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 1053.0
# ValueError: 只允許數字與 + - * / ** 運算
# ```
#
# 如果每寫一個工具都要手寫一份 JSON Schema，不僅麻煩，而且很容易和函數本身對不上。既然我們已經在函數中寫了型別提示與說明文件，就可以用 Python 內建的 inspect 模組把這些資訊讀出來，自動組成說明書：

# %%
import inspect, json

TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}

def function_to_schema(func):
    sig = inspect.signature(func)
    doc = inspect.getdoc(func) or ""
    lines = doc.splitlines()
    description = lines[0] if lines else ""
    param_docs = {}
    for line in lines[1:]:
        if ":" in line:
            name, text = line.split(":", 1)
            param_docs[name.strip()] = text.strip()
    properties, required = {}, []
    for name, param in sig.parameters.items():
        properties[name] = {
            "type": TYPE_MAP.get(param.annotation, "string"),
            "description": param_docs.get(name, ""),
        }
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {
        "name": func.__name__,
        "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required},
    }

print(json.dumps(function_to_schema(check_stock), ensure_ascii=False, indent=2))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {
#   "name": "check_stock",
#   "description": "查詢商品的價格與庫存數量",
#   "parameters": {
#     "type": "object",
#     "properties": {
#       "product": {
#         "type": "string",
#         "description": "商品名稱，例如 無線滑鼠"
#       }
#     },
#     "required": [
#       "product"
#     ]
#   }
# }
# ```
#
# 有了說明書之後，我們把它們放進 <tools> 標籤中，並說明呼叫的格式，組成完整的系統提示：

# %%
def build_tool_prompt(base_prompt, tools):
    tool_text = "\n".join(
        json.dumps(function_to_schema(t), ensure_ascii=False) for t in tools
    )
    return f"""{base_prompt}

# 工具
你可以呼叫以下工具來協助回答，每個工具的說明都寫在 <tools></tools> 之中：
<tools>
{tool_text}
</tools>

如果需要使用工具，請只輸出下列格式，可以一次呼叫多個工具：
<tool_call>
{{"name": "工具名稱", "arguments": {{"參數名稱": "參數值"}}}}
</tool_call>
拿到工具結果後，再用繁體中文回答使用者。如果不需要工具，就直接回答。"""

print(build_tool_prompt("你是一位生活小幫手。", [calculator, check_stock]))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 你是一位生活小幫手。
#
# # 工具
# 你可以呼叫以下工具來協助回答，每個工具的說明都寫在 <tools></tools> 之中：
# <tools>
# {"name": "calculator", "description": "計算數學算式，支援 + - * / ** 與括號", "parameters": {...}}
# {"name": "check_stock", "description": "查詢商品的價格與庫存數量", "parameters": {...}}
# </tools>
#
# 如果需要使用工具，請只輸出下列格式，可以一次呼叫多個工具：
# <tool_call>
# {"name": "工具名稱", "arguments": {"參數名稱": "參數值"}}
# </tool_call>
# 拿到工具結果後，再用繁體中文回答使用者。如果不需要工具，就直接回答。
# ```
#
# ## 4.3 自己寫解析器：從模型輸出中找出 <tool_call>，執行後送回結果
#
# 而當模型決定使用工具時，它的輸出可能長這樣：
#
# ```text
# 好的，我來查。
# <tool_call>
# {"name": "check_stock", "arguments": {"product": "無線滑鼠"}}
# </tool_call>
# <tool_call>
# {"name": "calculator", "arguments": {"expression": "590*2"}}
# </tool_call>
# ```
#
# 所以我們的解析器要先找出所有 <tool_call> 與 </tool_call> 之間的文字，把它們轉成 JSON，再檢查是否有 name 欄位、arguments 是不是一個字典。找出標籤之間的文字最適合用正規表示式（Regular Expression）來完成：

# %%
import re

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

def parse_tool_calls(text):
    calls, errors = [], []
    for raw in TOOL_CALL_PATTERN.findall(text):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            errors.append(f"無法解析的工具呼叫：{raw}")
            continue
        if not isinstance(data, dict) or "name" not in data:
            errors.append(f"缺少 name 欄位：{raw}")
            continue
        args = data.get("arguments", {})
        if not isinstance(args, dict):
            errors.append(f"arguments 必須是物件：{raw}")
            continue
        calls.append({"name": data["name"], "arguments": args})
    return calls, errors

# %% [markdown]
# 這個函數會回傳兩個串列：calls 是成功解析的呼叫，errors 則是格式有問題的部分。我們用一個正常的輸出與三個有問題的輸出來測試：

# %%
good = '''好的，我來查。
<tool_call>
{"name": "check_stock", "arguments": {"product": "無線滑鼠"}}
</tool_call>
<tool_call>
{"name": "calculator", "arguments": {"expression": "590*2"}}
</tool_call>'''
bad = ('<tool_call>{"name": oops}</tool_call>'
       '<tool_call>["x"]</tool_call>'
       '<tool_call>{"name": "a", "arguments": "x"}</tool_call>')
print(parse_tool_calls(good))
print(parse_tool_calls(bad))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ([{'name': 'check_stock', 'arguments': {'product': '無線滑鼠'}}, {'name': 'calculator', 'arguments': {'expression': '590*2'}}], [])
# ([], ['無法解析的工具呼叫：{"name": oops}', '缺少 name 欄位：["x"]', 'arguments 必須是物件：{"name": "a", "arguments": "x"}'])
# ```
#
# 解析完之後，我們用一個工具登記表（Registry），也就是一個工具名稱 → 函數的字典，來找到要執行的函數：

# %%
def execute_tool(registry, call):
    func = registry.get(call["name"])
    if func is None:
        return {"error": f"沒有名為 {call['name']} 的工具，可用工具：{list(registry)}"}
    try:
        return {"result": func(**call["arguments"])}
    except TypeError as e:
        return {"error": f"參數錯誤：{e}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

def format_tool_response(call, output):
    payload = {"name": call["name"], **output}
    return "<tool_response>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_response>"

# %% [markdown]
# ## 4.4 多工具與錯誤處理
#
# 格式錯誤交由 parse_tool_calls() 負責解析與檢查，其餘三類則由 execute_tool() 負責驗證與處理。接下來，我們透過實際測試，一次驗證這四種錯誤是否都能被正確捕捉。

# %%
registry = {f.__name__: f for f in [calculator, check_stock]}
test_calls = [
    {"name": "check_stock", "arguments": {"product": "無線滑鼠"}},
    {"name": "check_stock", "arguments": {"product": "平板"}},
    {"name": "search", "arguments": {}},
    {"name": "calculator", "arguments": {"expr": "1+1"}},
    {"name": "calculator", "arguments": {"expression": "1/0"}},
]
for call in test_calls:
    print(execute_tool(registry, call))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'result': {'product': '無線滑鼠', 'price': 590, 'stock': 12}}
# {'result': {'error': '找不到商品「平板」', 'available': ['無線滑鼠', '機械鍵盤', 'USB-C 充電線']}}
# {'error': "沒有名為 search 的工具，可用工具：['calculator', 'check_stock']"}
# {'error': "參數錯誤：calculator() got an unexpected keyword argument 'expr'"}
# {'error': 'ZeroDivisionError: division by zero'}
# ```
#
# ## 4.5 程式碼實作與解析
#
# ### STEP 1：建立 ToolAssistant 類別
#
# STEP 1：建立 ToolAssistant 類別

# %%
class ToolAssistant:
    def __init__(self, llm, tools, base_prompt="你是一位生活小幫手。", max_rounds=5):
        self.llm = llm
        self.registry = {t.__name__: t for t in tools}
        self.system_prompt = build_tool_prompt(base_prompt, tools)
        self.max_rounds = max_rounds

    def run(self, user_text, verbose=True):
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_text}]
        for round_id in range(1, self.max_rounds + 1):
            reply = self.llm.chat(messages, temperature=0, max_new_tokens=512)
            calls, errors = parse_tool_calls(reply)
            if not calls and not errors:
                return reply
            messages.append({"role": "assistant", "content": reply})
            responses = []
            for call in calls:
                output = execute_tool(self.registry, call)
                if verbose:
                    print(f"[第 {round_id} 輪] 呼叫 {call['name']}({call['arguments']}) → {output}")
                responses.append(format_tool_response(call, output))
            for err in errors:
                if verbose:
                    print(f"[第 {round_id} 輪] 格式錯誤：{err}")
                responses.append("<tool_response>\n"
                                 + json.dumps({"error": err}, ensure_ascii=False)
                                 + "\n</tool_response>")
            messages.append({"role": "user", "content": "\n".join(responses)})
        return "抱歉，這個問題需要的步驟太多，我暫時無法完成。"

# %% [markdown]
# ### STEP 2：用劇本式的假模型測試
#
# 這次我們同樣先不載入真正的語言模型，而是使用一個名為 ScriptLLM 的假模型來模擬模型的回應。它的運作方式很簡單：我們事先準備好一份回應劇本，每當程式呼叫 chat() 時，就依序回傳下一段預先設定好的內容。透過這種方式，我們可以精準控制模型的每一次回應，模擬它先查詢庫存、再計算價格，最後產生回答的完整過程。

# %%
class ScriptLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)

script = [
    '<tool_call>\n{"name": "check_stock", "arguments": {"product": "無線滑鼠"}}\n</tool_call>\n'
    '<tool_call>\n{"name": "check_stock", "arguments": {"product": "USB-C 充電線"}}\n</tool_call>',
    '<tool_call>\n{"name": "calculator", "arguments": {"expression": "(590 + 290 * 2) * 0.9"}}\n</tool_call>',
    '無線滑鼠一個加兩條充電線打九折後是 1053 元，兩樣都有現貨。',
]
fake = ScriptLLM(script)
bot = ToolAssistant(fake, [calculator, check_stock])
print(bot.run("我想買一個無線滑鼠和兩條 USB-C 充電線，打九折後多少錢？有現貨嗎？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [第 1 輪] 呼叫 check_stock({'product': '無線滑鼠'}) → {'result': {'product': '無線滑鼠', 'price': 590, 'stock': 12}}
# [第 1 輪] 呼叫 check_stock({'product': 'USB-C 充電線'}) → {'result': {'product': 'USB-C 充電線', 'price': 290, 'stock': 35}}
# [第 2 輪] 呼叫 calculator({'expression': '(590 + 290 * 2) * 0.9'}) → {'result': 1053.0}
# 無線滑鼠一個加兩條充電線打九折後是 1053 元，兩樣都有現貨。
# ```
#
# ### STEP 3：檢查模型看到的對話紀錄
#
# ScriptLLM 把每次收到的 messages 都存在 calls 中。我們印出最後一次收到的內容（略過系統提示），看看模型在寫最終答案之前，到底看到了什麼：

# %%
for m in fake.calls[-1][1:]:
    print(m["role"], "|", m["content"].replace("\n", " "))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# user | 我想買一個無線滑鼠和兩條 USB-C 充電線，打九折後多少錢？有現貨嗎？
# assistant | <tool_call> {"name": "check_stock", "arguments": {"product": "無線滑鼠"}} </tool_call> <tool_call> ...
# user | <tool_response> {"name": "check_stock", "result": {"product": "無線滑鼠", "price": 590, "stock": 12}} </tool_response> ...
# assistant | <tool_call> {"name": "calculator", "arguments": {"expression": "(590 + 290 * 2) * 0.9"}} </tool_call>
# user | <tool_response> {"name": "calculator", "result": 1053.0} </tool_response>
# ```
#
# ### STEP 4：測試無窮迴圈的保護
#
# 我們再寫一份無窮迴圈的壞腳本，讓假模型永遠都在呼叫工具，確認 max_rounds 真的能讓程式停下來：

# %%
loop_script = ['<tool_call>{"name": "calculator", "arguments": {"expression": "1+1"}}</tool_call>'] * 5
bot = ToolAssistant(ScriptLLM(loop_script), [calculator], max_rounds=3)
print(bot.run("測試", verbose=False))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 抱歉，這個問題需要的步驟太多，我暫時無法完成。
# ```
#
# ### STEP 5：換上真正的 Qwen
#
# 最後我們把 ScriptLLM 換成 QwenLLM，並用四個不同類型的問題測試：需要多個工具的問題、商品沒有庫存的問題、商品不存在的問題，以及完全不需要工具的問題：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
bot = ToolAssistant(llm, [calculator, check_stock])

questions = [
    "我想買一個無線滑鼠和兩條 USB-C 充電線，打九折後多少錢？有現貨嗎？",
    "機械鍵盤現在可以買嗎？",
    "你們有賣平板嗎？",
    "給我一個養成記帳習慣的小建議。",
]
for q in questions:
    print("問：", q)
    print("答：", bot.run(q), "\n")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 問： 我想買一個無線滑鼠和兩條 USB-C 充電線，打九折後多少錢？有現貨嗎？
# [第 1 輪] 呼叫 check_stock({'product': '無線滑鼠'}) → {'result': {'product': '無線滑鼠', 'price': 590, 'stock': 12}}
# [第 1 輪] 呼叫 check_stock({'product': 'USB-C 充電線'}) → {'result': {'product': 'USB-C 充電線', 'price': 290, 'stock': 35}}
# [第 2 輪] 呼叫 calculator({'expression': '(590 + 290 * 2) * 0.9'}) → {'result': 1053.0}
# 答： 兩樣商品都有現貨！無線滑鼠 590 元、USB-C 充電線每條 290 元，合計 1170 元，打九折後是 1053 元。
#
# 問： 機械鍵盤現在可以買嗎？
# [第 1 輪] 呼叫 check_stock({'product': '機械鍵盤'}) → {'result': {'product': '機械鍵盤', 'price': 2490, 'stock': 0}}
# 答： 機械鍵盤目前已經沒有庫存了，建議你稍後再關注補貨消息。
#
# 問： 你們有賣平板嗎？
# [第 1 輪] 呼叫 check_stock({'product': '平板'}) → {'result': {'error': '找不到商品「平板」', 'available': ['無線滑鼠', '機械鍵盤', 'USB-C 充電線']}}
# 答： 抱歉，我們目前沒有賣平板。現有的商品有無線滑鼠、機械鍵盤與 USB-C 充電線。
#
# 問： 給我一個養成記帳習慣的小建議。
# 答： 可以從「每天睡前花一分鐘記下今天最大的一筆支出」開始，先養成習慣，再慢慢記得更完整。
# ```
