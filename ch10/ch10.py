# -*- coding: utf-8 -*-
# 第 10 章　協作執行：訊息傳遞與共享狀態
# 本檔與 ch10.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 10 章　協作執行：訊息傳遞與共享狀態
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`plan9.py` 收錄了到第 9 章為止的定義。

# %%
from plan9 import *

# %% [markdown]
# ## 10.1 Agent 之間該傳什麼：全部對話還是重點摘要
#
# 不過只傳最終答案有一個風險：模型寫答案時，很容易只寫結論、省略出處，或是把查不到的部分惄惄地跳過。接手的人就會把不完整的資料當成完整的來用。因此，我們可以在每一位成員的角色提示後面，加上一段交接規則：

# %%
HANDOFF_RULE = """# 交接格式
你的最終答案會交給團隊中的下一位成員，請依照以下格式撰寫：
結論：一到三句話，寫出你的發現
依據：條列支持結論的數字與出處
待確認：查不到或不確定的地方，沒有就寫「無」"""

role_prompt = "你是市場調查團隊的評論分析員。\n" + HANDOFF_RULE

# %% [markdown]
# ## 10.2 共享狀態（Shared State）與黑板模式
#
# 我們的黑板只需要記住三件事：誰寫的（author）、屬於哪個主題（topic），以及寫了什麼（content）。每一則筆記都有一個編號，而且只能新增、不能修改，這樣事後就能完整追蹤團隊的工作過程。

# %%
import json, threading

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

# %% [markdown]
# read() 回傳的是每則筆記的複本（dict(n)），而不是原本的物件，這樣即使拿到的人不小心修改了內容，也不會影響黑板上的紀錄。render() 則把筆記轉成文字，方便放進提示中交給模型。我們來試試看：

# %%
board = Blackboard()
board.post("評論分析員", "評論", "顧客最常抱怨甜度太高。")
board.post("銷售分析員", "銷售", "網路商店四個月成長最快。")
board.post("評論分析員", "評論", "缺貨問題出現在超商。")
print(board.render())
print(board.read(topic="銷售"))
print(board.render("評論"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# #1 [評論] 評論分析員：顧客最常抱怨甜度太高。
# #2 [銷售] 銷售分析員：網路商店四個月成長最快。
# #3 [評論] 評論分析員：缺貨問題出現在超商。
# [{'id': 2, 'author': '銷售分析員', 'topic': '銷售', 'content': '網路商店四個月成長最快。'}]
# #1 [評論] 評論分析員：顧客最常抱怨甜度太高。
# #3 [評論] 評論分析員：缺貨問題出現在超商。
# ```
#
# 這和 make_search_tool() 使用同一個技巧：用一個外層函式把哪一塊黑板與誰在寫包進去，產生出只需要內容參數的工具函式。這樣每位成員拿到的工具都會自動署名，模型不需要（也沒辦法）冒用別人的名字。

# %%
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

# %% [markdown]
# 因為這三個函式一樣有型別提示與說明文字，所以 function_to_schema() 可以直接把它們轉成工具描述。特別的是 read_board() 的 topic 有預設值，所以它不會出現在 required 中，模型不帶參數呼叫也沒問題：

# %%
for tool in make_board_tools(board, "競品分析員")[:2]:
    print(json.dumps(function_to_schema(tool), ensure_ascii=False))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {"name": "read_board", "description": "讀取團隊黑板上的筆記", "parameters": {"type": "object", "properties": {"topic": {"type": "string", "description": "只看某個主題的筆記，空字串代表全部"}}, "required": []}}
# {"name": "post_note", "description": "把自己的發現寫到團隊黑板上", "parameters": {"type": "object", "properties": {"topic": {"type": "string", "description": "筆記的主題，例如 評論、銷售、競品"}, "content": {"type": "string", "description": "筆記內容，請寫成一兩句完整的句子"}}, "required": ["topic", "content"]}}
# ```
#
# 所以，我們讓成員把關鍵數據登記在黑板的 facts 中，同一個數據名稱可以有多筆登記。只要同一個名稱出現兩個以上不同的值，就代表團隊中有了矛盾。請在 Blackboard 類別中加入以下三個方法：

# %%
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

# 把上面的方法加進 Blackboard 類別
Blackboard.post_fact = post_fact
Blackboard.conflicts = conflicts
Blackboard.render_conflicts = render_conflicts

# %% [markdown]
# conflicts() 用集合來計算有幾種不同的值。我們先用 str() 把值轉成字串，因為模型有時候會傳數字 79、有時候傳字串 "79"，對我們來說它們是同一個值。

# %%
board = Blackboard()
board.post_fact("評論分析員", "我方售價", 89, "顧客評論")
board.post_fact("競品分析員", "我方售價", 79, "商品價目表")
board.post_fact("銷售分析員", "主要通路", "超商", "銷售報表")
print(board.conflicts())
print(board.render_conflicts())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'我方售價': [{'value': 89, 'author': '評論分析員', 'source': '顧客評論'}, {'value': 79, 'author': '競品分析員', 'source': '商品價目表'}]}
# - 我方售價：評論分析員依據「顧客評論」認為是 89；競品分析員依據「商品價目表」認為是 79
# ```
#
# ## 10.3 平行執行與結果彙整
#
# 有了黑板之後，接著來處理速度的問題。為了方便觀察，我們先準備本章節實作會用到的三個資料來源。它們是一款虛構商品晨光燕麥奶的顧客評論、各通路銷售數字與競品資料。為了模擬真實世界中查詢資料庫或網路服務需要等待的情況，每個工具都用 time.sleep(1) 等待一秒鐘。請建立 market.py：
#
# > 以下程式碼位於 **`market.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# import time
#
# REVIEWS = [
#     {"rating": 5, "text": "燕麥味很濃，加在咖啡裡很順口，89 元一瓶還算可以接受。"},
#     {"rating": 4, "text": "口感滑順，但甜度有點高，希望出無糖版本。"},
#     {"rating": 2, "text": "瓶蓋很難打開，而且超商常常缺貨。"},
#     {"rating": 5, "text": "全家人都愛喝，早餐配麥片剛剛好。"},
#     {"rating": 3, "text": "味道不錯，但甜度太高，喝多了會膩。"},
#     {"rating": 4, "text": "包裝好看，送禮也不錯，就是附近超商常缺貨。"},
# ]
#
# SALES = {
#     "超商": [1200, 1350, 1500, 1580],
#     "量販店": [800, 780, 820, 790],
#     "網路商店": [300, 420, 610, 850],
# }
# MONTHS = ["七月", "八月", "九月", "十月"]
#
# PRICES = {
#     "晨光燕麥奶": {"公司": "晨光食品", "售價": 79, "容量": "290ml", "特色": "原味、含糖"},
#     "綠野燕麥飲": {"公司": "綠野飲品", "售價": 75, "容量": "290ml", "特色": "原味、無糖兩種"},
#     "麥田燕麥拿鐵": {"公司": "麥田咖啡", "售價": 85, "容量": "300ml", "特色": "燕麥加咖啡"},
# }
#
# def search_reviews(keyword: str):
#     """搜尋顧客評論，回傳包含關鍵字的評論與星等
#     keyword: 要找的關鍵字，例如 甜、缺貨、價格，空字串代表全部
#     """
#     time.sleep(1)
#     hits = [r for r in REVIEWS if keyword in r["text"]]
#     avg = round(sum(r["rating"] for r in hits) / len(hits), 1) if hits else None
#     return {"count": len(hits), "average_rating": avg, "reviews": hits}
#
# def sales_summary(channel: str):
#     """查詢某個通路最近四個月的銷售瓶數與成長率
#     channel: 通路名稱，可用 超商、量販店、網路商店
#     """
#     time.sleep(1)
#     if channel not in SALES:
#         return {"error": f"沒有「{channel}」的資料，可用通路：{list(SALES)}"}
#     data = SALES[channel]
#     growth = round((data[-1] - data[0]) / data[0] * 100, 1)
#     return {"channel": channel, "monthly": dict(zip(MONTHS, data)), "growth_percent": growth}
#
# def lookup_product(name: str):
#     """查詢商品的公司、售價、容量與特色
#     name: 商品名稱，例如 晨光燕麥奶
#     """
#     time.sleep(1)
#     return PRICES.get(name, {"error": f"找不到「{name}」，可查詢：{list(PRICES)}"})
# ```

# %%
# 匯入 market.py 用到的套件與其中的定義
import time
from market import REVIEWS, SALES, MONTHS, PRICES, search_reviews, sales_summary, lookup_product

# %% [markdown]
# 如果依序呼叫三個工具，總共會等待三秒。但這三件事彼此完全無關，就像同時打三通電話請三個部門查資料，沒有理由等第一通講完才撥第二通。執行緒（Thread）就是讓程式同時進行好幾件事的方法，而 Python 內建的 concurrent.futures 模組提供了一個很方便的工具：執行緒池（ThreadPoolExecutor）。

# %%
from concurrent.futures import ThreadPoolExecutor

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

# %% [markdown]
# 請特別注意 try/except 的部分。如果某個工作發生錯誤，fut.result() 會把錯誤重新丟出來。我們把它接住並轉成一個 status 為 error 的結果，這樣一位成員出錯，不會讓其他已經做完的成員白忙一場。我們來比較依序執行與平行執行的時間：

# %%
import time
from market import search_reviews, sales_summary, lookup_product

start = time.time()
search_reviews("甜"); sales_summary("網路商店"); lookup_product("綠野燕麥飲")
print(f"依序執行：{time.time() - start:.1f} 秒")

start = time.time()
results = run_parallel({"評論": lambda: search_reviews("甜"),
                        "銷售": lambda: sales_summary("網路商店"),
                        "競品": lambda: lookup_product("綠野燕麥飲")})
print(f"平行執行：{time.time() - start:.1f} 秒")
for name, value in results.items():
    print(name, value)

def broken():
    raise ValueError("資料庫連線逾時")
print(run_parallel({"正常": lambda: "ok", "壞掉": broken}))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 依序執行：3.0 秒
# 平行執行：1.0 秒
# 評論 {'count': 2, 'average_rating': 3.5, 'reviews': [{'rating': 4, 'text': '口感滑順，但甜度有點高，希望出無糖版本。'}, {'rating': 3, 'text': '味道不錯，但甜度太高，喝多了會膩。'}]}
# 銷售 {'channel': '網路商店', 'monthly': {'七月': 300, '八月': 420, '九月': 610, '十月': 850}, 'growth_percent': 183.3}
# 競品 {'公司': '綠野飲品', '售價': 75, '容量': '290ml', '特色': '原味、無糖兩種'}
# {'正常': 'ok', '壞掉': {'status': 'error', 'answer': None, 'error': '資料庫連線逾時'}}
# ```
#
# 如果好幾個執行緒同時呼叫同一個模型的 generate()，輕則互相搶資源、沒有變快，重則在部分環境中發生記憶體不足或錯誤。所以比較穩健的做法是：讓工具平行，讓模型排隊。我們用和黑板一樣的鎖，寫一個很小的包裝類別：

# %%
class LockedLLM:
    def __init__(self, llm):
        self.llm = llm
        self.lock = threading.Lock()

    def chat(self, messages, **kwargs):
        with self.lock:
            return self.llm.chat(messages, **kwargs)

# %% [markdown]
# 如果遇到的是好幾個只需要問模型一次的獨立問題，例如請模型分別總結三段資料，還有另一個更有效率的方法：批次生成（Batch Generation）。顯示卡擅長同時處理一整批資料，把三個問題疊成一個批次一次送進模型，花的時間通常只比一個問題多一點。

# %%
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

# %% [markdown]
# 因為所有問題補齊後長度相同，所以每一筆輸出都從同一個 prompt_len 開始切開。我們來驗證批次生成與一次一個的結果是否一致：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
questions = ["請用一句話介紹燕麥奶。", "燕麥奶適合搭配什麼？", "燕麥奶要怎麼保存？"]
batch_messages = [[{"role": "user", "content": q}] for q in questions]

start = time.time()
answers = chat_batch(llm, batch_messages, max_new_tokens=100)
print(f"批次：{time.time() - start:.1f} 秒")
start = time.time()
singles = [llm.chat(m, temperature=0, max_new_tokens=100) for m in batch_messages]
print(f"一次一個：{time.time() - start:.1f} 秒")
print("結果相同：", [a == b for a, b in zip(answers, singles)])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 批次：3.4 秒
# 一次一個：8.9 秒
# 結果相同： [True, True, True]
# ```
#
# ## 10.4 程式碼實作與解析
#
# ### STEP 1：建立平行主管
#
# STEP 1：建立平行主管

# %%
import time
from plan9 import Supervisor, topo_levels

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

# %% [markdown]
# ### STEP 2：建立團隊成員
#
# 這次我們使用真正的 Agent 類別，讓它們真的呼叫 market.py 的工具與黑板工具，只是每位成員使用的模型先換成 ScriptLLM。為了讓劇本好寫一些，我們先準備一個產生工具呼叫字串的小函式：

# %%
from agent5 import Agent
from market import search_reviews, sales_summary, lookup_product

def call(tool, **args):
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"

board = Blackboard()
review_llm = ScriptLLM([
    "思考：先找和甜度、缺貨有關的評論。\n" + call("search_reviews", keyword="甜")
        + "\n" + call("search_reviews", keyword="缺貨"),
    "思考：再看看有沒有提到價格的評論。\n" + call("search_reviews", keyword="元"),
    "思考：有評論提到 89 元一瓶，把售價登記到黑板。\n"
        + call("post_fact", key="我方售價", value="89", source="顧客評論"),
    "思考：資料足夠了。\n最終答案：顧客最常提到兩個問題：甜度太高（2 則，平均 3.5 星）"
        "與超商缺貨（2 則）。另有評論提到售價 89 元。"])
sales_llm = ScriptLLM([
    "思考：三個通路都要查。\n" + call("sales_summary", channel="超商")
        + "\n" + call("sales_summary", channel="量販店") + "\n" + call("sales_summary", channel="網路商店"),
    "思考：登記成長最快的通路。\n"
        + call("post_fact", key="成長最快通路", value="網路商店", source="銷售報表"),
    "思考：資料足夠了。\n最終答案：超商銷量最高且成長 31.7%；網路商店成長最快，"
        "四個月成長 183.3%；量販店持平（-1.2%）。"])
comp_llm = ScriptLLM([
    "思考：查我方與兩個競品。\n" + call("lookup_product", name="晨光燕麥奶")
        + "\n" + call("lookup_product", name="綠野燕麥飲") + "\n" + call("lookup_product", name="麥田燕麥拿鐵"),
    "思考：登記我方售價。\n" + call("post_fact", key="我方售價", value="79", source="商品價目表"),
    "思考：資料足夠了。\n最終答案：我方售價 79 元，比綠野燕麥飲貴 4 元、比麥田燕麥拿鐵便宜 6 元；"
        "綠野有無糖版本，我方沒有。"])

reviewer = Agent("評論分析員", review_llm, [search_reviews] + make_board_tools(board, "評論分析員"),
                 "你是市場調查團隊的評論分析員。")
reviewer.description = "會用 search_reviews 分析顧客評論"
seller = Agent("銷售分析員", sales_llm, [sales_summary] + make_board_tools(board, "銷售分析員"),
               "你是市場調查團隊的銷售分析員。")
seller.description = "會用 sales_summary 分析各通路銷售"
comp = Agent("競品分析員", comp_llm, [lookup_product] + make_board_tools(board, "競品分析員"),
             "你是市場調查團隊的競品分析員。")
comp.description = "會用 lookup_product 比較競品"
writer = ScriptMember("報告撰寫員", "把分析結果寫成市場調查摘要",
                      ["【晨光燕麥奶市場調查摘要】……（略）"])

# %% [markdown]
# ### STEP 3：執行市場調查
#
# 主管的計畫同樣先用 ScriptLLM 提供：t1、t2、t3 沒有依賴，t4 則依賴前三個任務。

# %%
plan = {"tasks": [
    {"id": "t1", "member": "評論分析員", "instruction": "分析顧客評論中的優點與問題", "depends_on": []},
    {"id": "t2", "member": "銷售分析員", "instruction": "分析三個通路最近四個月的銷售趨勢", "depends_on": []},
    {"id": "t3", "member": "競品分析員", "instruction": "比較我方與競品的售價和特色", "depends_on": []},
    {"id": "t4", "member": "報告撰寫員", "instruction": "整合分析結果，寫成一頁市場調查摘要與三項建議",
     "depends_on": ["t1", "t2", "t3"]}]}

boss = ParallelSupervisor(ScriptLLM([json.dumps(plan, ensure_ascii=False), "（最終摘要）"]),
                          [reviewer, seller, comp, writer], board)
start = time.time()
result = boss.run("幫晨光燕麥奶做一份市場調查：顧客評價、銷售趨勢與競品比較，並提出改善建議。")
print(result["status"], f"總耗時 {time.time() - start:.1f} 秒")
print(board.render("成果"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [主管] 計畫： [('t1', '評論分析員', []), ('t2', '銷售分析員', []), ('t3', '競品分析員', []), ('t4', '報告撰寫員', ['t1', 't2', 't3'])]
# [主管] 同時執行 ['t1', 't2', 't3']，耗時 3.0 秒
#   [t1] 評論分析員 → finished
#   [t2] 銷售分析員 → finished
#   [t3] 競品分析員 → finished
# [主管] 同時執行 ['t4']，耗時 0.0 秒
#   [t4] 報告撰寫員 → finished
# finished 總耗時 3.0 秒
# #1 [成果] 評論分析員：顧客最常提到兩個問題：甜度太高（2 則，平均 3.5 星）與超商缺貨（2 則）。另有評論提到售價 89 元。
# #2 [成果] 銷售分析員：超商銷量最高且成長 31.7%；網路商店成長最快，四個月成長 183.3%；量販店持平（-1.2%）。
# #3 [成果] 競品分析員：我方售價 79 元，比綠野燕麥飲貴 4 元、比麥田燕麥拿鐵便宜 6 元；綠野有無糖版本，我方沒有。
# #4 [成果] 報告撰寫員：【晨光燕麥奶市場調查摘要】……（略）
# ```
#
# 三位分析員各自呼叫了三次資料工具，每次等待一秒。如果一個接一個做，第一批應該要九秒；但因為三位同時進行，只花了三秒。你可以重新建立所有成員，把 ParallelSupervisor 的 max_workers 設為 1 再執行一次，就會看到：
#
# ```text
# [主管] 同時執行 ['t1', 't2', 't3']，耗時 9.0 秒
# ```
#
# ### STEP 4：檢查報告撰寫員收到的內容
#
# STEP 4：檢查報告撰寫員收到的內容

# %%
print(writer.inputs[0])
board.save("board.json")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 整合分析結果，寫成一頁市場調查摘要與三項建議
#
# 參考資料：
# 【t1 的結果】
# 顧客最常提到兩個問題：甜度太高（2 則，平均 3.5 星）與超商缺貨（2 則）。另有評論提到售價 89 元。
#
# 【t2 的結果】
# 超商銷量最高且成長 31.7%；網路商店成長最快，四個月成長 183.3%；量販店持平（-1.2%）。
#
# 【t3 的結果】
# 我方售價 79 元，比綠野燕麥飲貴 4 元、比麥田燕麥拿鐵便宜 6 元；綠野有無糖版本，我方沒有。
#
# 注意，以下數據在團隊中有不同說法，請說明差異的原因：
# - 我方售價：評論分析員依據「顧客評論」認為是 89；競品分析員依據「商品價目表」認為是 79
# ```
#
# ### STEP 5：換上 Qwen
#
# 最後，把所有成員使用的模型換成同一個 Qwen。因為三位分析員會同時工作，所以必須用 LockedLLM 包起來；角色提示則加上交接規則 HANDOFF_RULE。報告撰寫員使用 LLMWorker：

# %%
llm = LockedLLM(QwenLLM("Qwen/Qwen3-4B-Instruct-2507"))
board = Blackboard()

def analyst(name, tool, description):
    role = f"你是市場調查團隊的{name}。重要的數字請用 post_fact 登記到黑板。\n" + HANDOFF_RULE
    agent = Agent(name, llm, [tool] + make_board_tools(board, name), role, max_steps=8)
    agent.description = description
    return agent

REPORT_WRITER = RoleSpec(
    name="報告撰寫員", goal="把各分析員的成果寫成一頁市場調查摘要。",
    inputs="工作說明、各分析員的交接摘要，以及可能存在的數據矛盾。",
    output_format="分為「顧客評價」、「銷售趨勢」、「競品比較」、「建議」四段。",
    rules=["只能使用參考資料中的數字", "數據有矛盾時，要寫出兩種說法與可能的原因"])
writer = LLMWorker(llm, REPORT_WRITER)
writer.description = "把分析結果寫成市場調查摘要"

team = [analyst("評論分析員", search_reviews, "會用 search_reviews 分析顧客評論"),
        analyst("銷售分析員", sales_summary, "會用 sales_summary 分析各通路銷售"),
        analyst("競品分析員", lookup_product, "會用 lookup_product 比較競品"),
        writer]
boss = ParallelSupervisor(llm, team, board)
result = boss.run("幫晨光燕麥奶做一份市場調查：顧客評價、銷售趨勢與競品比較，並提出改善建議。")
print(result["answer"])
print(board.render_conflicts())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [主管] 計畫： [('t1', '評論分析員', []), ('t2', '銷售分析員', []), ('t3', '競品分析員', []), ('t4', '報告撰寫員', ['t1', 't2', 't3'])]
# [主管] 同時執行 ['t1', 't2', 't3']，耗時 41.6 秒
#   [t1] 評論分析員 → finished
#   [t2] 銷售分析員 → finished
#   [t3] 競品分析員 → finished
# [主管] 同時執行 ['t4']，耗時 18.2 秒
#   [t4] 報告撰寫員 → finished
# 晨光燕麥奶的顧客整體評價不錯，最常被提到的問題是甜度偏高與超商缺貨。銷售方面，超商仍是最主要的通路，
# 網路商店四個月成長約 183%，是成長最快的通路。目前官方售價為 79 元，但有評論提到 89 元，可能是不同通路的價格
# 或調價前的資訊，建議再確認。競品綠野燕麥飲已推出無糖版本。建議：一、推出無糖或低糖版本；二、改善超商補貨；
# 三、加強網路商店的行銷資源。
# - 我方售價：評論分析員依據「顧客評論」認為是 89；競品分析員依據「商品價目表」認為是 79
# ```
