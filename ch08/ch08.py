# -*- coding: utf-8 -*-
# 第 8 章　多 Agent 架構設計
# 本檔與 ch08.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 8 章　多 Agent 架構設計
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用前面章節寫過的類別與函式，`rag7.py` 收錄了到第 7 章為止的定義。

# %%
from rag7 import *

# %% [markdown]
# ## 8.1 什麼時候該拆成多個 Agent
#
# ## 8.2 五種常見架構：流水線、路由、主管–工作者、辯論與黑板
#
# 路由其實就是客服分類器的延伸：只是分類的結果不再是退貨、物流這些標籤，而是要交給哪一位同事。

# %%
import json

ROUTER_PROMPT = """你是客服總機，負責把問題轉給最適合的同事。
可選的同事如下：
{options}
只輸出 JSON：{{"route": "同事名稱", "reason": "一句話理由"}}"""

def route(llm, question, routes, default):
    options = "\n".join(f"- {name}：{desc}" for name, desc in routes.items())
    raw = llm.chat([{"role": "system", "content": ROUTER_PROMPT.format(options=options)},
                    {"role": "user", "content": question}],
                   temperature=0, max_new_tokens=100)
    try:
        choice = json.loads(raw.strip().strip("`").removeprefix("json").strip())
    except json.JSONDecodeError:
        return default, "無法解析，交給預設同事"
    if not isinstance(choice, dict) or choice.get("route") not in routes:
        return default, "選擇不在名單中，交給預設同事"
    return choice["route"], choice.get("reason", "")

# %% [markdown]
# route() 的關鍵在最後兩個檢查。當模型的輸出不是 JSON，或是它選了一個名單中不存在的同事時，我們都把問題交給 default，而不是讓程式當掉或把問題丟掉。我們用三種不同的模型輸出來測試：

# %%
routes = {"帳務專員": "付款、扣款、發票、退款金額",
          "物流專員": "出貨、配送進度、包裹遺失",
          "一般客服": "其他所有問題"}
for reply in ['{"route": "帳務專員", "reason": "顧客詢問重複扣款"}',
              '{"route": "法務專員", "reason": "x"}',
              '好的，我轉給物流']:
    print(route(ScriptLLM([reply]), "信用卡被扣兩次", routes, default="一般客服"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# ('帳務專員', '顧客詢問重複扣款')
# ('一般客服', '選擇不在名單中，交給預設同事')
# ('一般客服', '無法解析，交給預設同事')
# ```
#
# ## 8.3 角色設計：用 System Prompt 定義職責
#
# 其中輸出格式特別重要，因為它就是交接的合約。研究者的輸出格式，就是撰稿者的輸入格式；如果研究者這次交出條列、下次交出一整段散文，撰稿者就很難穩定地工作。我們用 Python 的 dataclass 來定義這份說明書：

# %%
from dataclasses import dataclass, field

@dataclass
class RoleSpec:
    name: str
    goal: str
    inputs: str
    output_format: str
    rules: list = field(default_factory=list)

def render_role(spec):
    rules = "\n".join(f"- {r}" for r in spec.rules)
    return (f"你是團隊中的「{spec.name}」。\n"
            f"# 你的目標\n{spec.goal}\n"
            f"# 你會收到\n{spec.inputs}\n"
            f"# 輸出格式\n{spec.output_format}\n"
            f"# 規則\n{rules}")

# %% [markdown]
# @dataclass 會自動為類別產生 __init__()，讓我們只要列出欄位就能建立物件。rules 的預設值寫成 field(default_factory=list) 而不是 rules: list = []，是因為後者會讓所有物件共用同一個串列，這是 Python 中一個很常見的陷阱。我們為研究者寫一份說明書：

# %%
RESEARCHER = RoleSpec(
    name="研究者",
    goal="根據主題，用 search_handbook 工具查出員工手冊中所有相關規定，整理成重點事實清單。",
    inputs="一個文章主題。",
    output_format="最終答案為條列式的事實清單，每一點後面用【章節名稱】標註出處。",
    rules=["只能寫手冊中查得到的內容，不要加入自己的意見",
           "至少查詢兩次，涵蓋主題的不同面向"],
)
print(render_role(RESEARCHER))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 你是團隊中的「研究者」。
# # 你的目標
# 根據主題，用 search_handbook 工具查出員工手冊中所有相關規定，整理成重點事實清單。
# # 你會收到
# 一個文章主題。
# # 輸出格式
# 最終答案為條列式的事實清單，每一點後面用【章節名稱】標註出處。
# # 規則
# - 只能寫手冊中查得到的內容，不要加入自己的意見
# - 至少查詢兩次，涵蓋主題的不同面向
# ```
#
# 並不是每個成員都需要工具。研究者需要查資料，所以用 Agent；但撰稿者只需要把筆記改寫成文章，一次模型呼叫就夠了，不需要 ReAct 迴圈。為了讓這兩種成員可以放在同一個團隊裡，我們寫一個 LLMWorker，讓它和 Agent 擁有一模一樣的介面：都有 name 屬性，而且 run() 都回傳包含 status 與 answer 的字典。

# %%
class LLMWorker:
    def __init__(self, llm, spec, temperature=0.3, max_new_tokens=800):
        self.name = spec.name
        self.llm = llm
        self.system_prompt = render_role(spec)
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def run(self, task):
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task}]
        reply = self.llm.chat(messages, temperature=self.temperature,
                              max_new_tokens=self.max_new_tokens)
        return {"status": "finished", "answer": reply, "trace": None}

# %% [markdown]
# ## 8.4 程式碼實作與解析
#
# ### STEP 1：準備研究者的工具
#
# 我們用 VectorStore 載入員工手冊，再寫一個搜尋工具。為了讓重點放在團隊上，這裡先只用向量檢索，你也可以自己換成混合檢索與重新排序。

# %%
store = VectorStore(CharEmbedder())
for title, text in HANDBOOK.items():
    chunks = chunk_text(text, chunk_size=60)
    store.add(chunks, [{"source": title} for _ in chunks])

def search_handbook(query: str):
    """搜尋員工手冊，回傳相關段落與章節名稱
    query: 要搜尋的內容，例如 病假 天數
    """
    return [{"source": r["source"], "text": r["text"]} for r in store.search(query, top_k=2)]

print(search_handbook("加班費 計算"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [{'source': '加班與補休', 'text': '平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算。員工也可以選擇以補休代替加班費，補休需在六個月內使用完畢，逾期將折算為加班費。'}, {'source': '加班與補休', 'text': '加班需事先經主管同意並於系統中申請。平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算。'}]
# ```
#
# ### STEP 2：撰寫撰稿者與編輯的職務說明書
#
# 研究者的 RoleSpec 已經寫好了，現在補上另外兩位。請留意編輯的輸出格式是 JSON，因為它的結果需要被程式讀取；而撰稿者的輸出是給人看的短文，所以用一般文字。

# %%
WRITER = RoleSpec(
    name="撰稿者",
    goal="把研究筆記改寫成一篇給新進員工看的短文。",
    inputs="文章主題與研究者整理的事實清單。",
    output_format="一篇約 200 字的短文，使用親切的語氣，最後保留出處標註。",
    rules=["只能使用研究筆記中的事實，不可以新增任何數字或規定",
           "不要使用條列，寫成兩到三段文字"],
)
EDITOR = RoleSpec(
    name="編輯",
    goal="逐句比對短文與研究筆記，找出與筆記不符或筆記中沒有的內容。",
    inputs="研究筆記與撰稿者的短文。",
    output_format='只輸出 JSON：{"verdict": "通過" 或 "需修改", "issues": ["問題描述"], '
                  '"final": "修正後的完整短文"}',
    rules=["數字與天數必須和研究筆記完全一致",
           "沒有問題時 issues 為空串列，final 直接放原文"],
)

# %% [markdown]
# ### STEP 3：建立 Pipeline 類別
#
# 流水線的每一站都由負責這一站的成員與一個交接模板組成，交接模板說明這位成員要收到哪些資料。模板中的 {task} 代表原始任務，{研究者} 這種用成員名稱命名的欄位，則會被換成該成員的輸出。

# %%
import time

class Pipeline:
    def __init__(self, stages):
        self.stages = stages

    def run(self, task, verbose=True):
        outputs = {"task": task}
        log = []
        for member, template in self.stages:
            stage_input = template.format(**outputs)
            start = time.perf_counter()
            result = member.run(stage_input)
            seconds = time.perf_counter() - start
            log.append({"member": member.name, "input": stage_input,
                        "status": result["status"], "output": result["answer"],
                        "seconds": round(seconds, 2)})
            if verbose:
                print(f"[{member.name}] {result['status']}，{seconds:.1f} 秒，"
                      f"輸出 {len(result['answer'] or '')} 字")
            if result["status"] != "finished":
                return {"status": f"stopped_at:{member.name}", "outputs": outputs, "log": log}
            outputs[member.name] = result["answer"]
        return {"status": "finished", "outputs": outputs, "log": log}

# %% [markdown]
# ### STEP 4：用劇本測試整條流水線
#
# 這次我們要為三位成員各寫一份劇本。研究者查兩次後給出事實清單；而撰稿者的劇本中，我們故意把加班費的一點六七倍寫成一點五倍，看看編輯能不能抓到：

# %%
r_script = [
    '思考：主題包含請假和加班，先查請假規定。\n<tool_call>\n'
    '{"name": "search_handbook", "arguments": {"query": "病假 天數"}}\n</tool_call>',
    '思考：接著查加班費怎麼計算。\n<tool_call>\n'
    '{"name": "search_handbook", "arguments": {"query": "加班費 計算"}}\n</tool_call>',
    '思考：兩個面向都查到了。\n最終答案：\n'
    '- 病假一年以三十天為限，連續請病假超過三天需附醫院證明【請假規定】\n'
    '- 事假一年以十四天為限，事假期間不支薪【請假規定】\n'
    '- 平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算【加班與補休】\n'
    '- 可選擇以補休代替加班費，補休需在六個月內使用完畢【加班與補休】',
]
w_script = ['歡迎加入我們！生病的時候不用擔心，病假一年最多可以請三十天，'
            '只是連續請超過三天時，記得附上醫院證明喔。事假一年可以請十四天，'
            '不過事假期間不支薪【請假規定】。\n\n如果需要加班，平日的前兩小時以一點三四倍'
            '計算加班費，之後以一點五倍計算；你也可以選擇補休，補休需在六個月內用完【加班與補休】。']
e_script = ['{"verdict": "需修改", "issues": ["加班第三小時起應為一點六七倍，短文寫成一點五倍"], '
            '"final": "歡迎加入我們！生病的時候不用擔心，病假一年最多可以請三十天，'
            '只是連續請超過三天時，記得附上醫院證明喔。事假一年可以請十四天，'
            '不過事假期間不支薪【請假規定】。\\n\\n如果需要加班，平日的前兩小時以一點三四倍'
            '計算加班費，之後以一點六七倍計算；你也可以選擇補休，補休需在六個月內用完【加班與補休】。"}']

researcher = Agent("研究者", ScriptLLM(r_script), [search_handbook], render_role(RESEARCHER))
writer = LLMWorker(ScriptLLM(w_script), WRITER)
editor = LLMWorker(ScriptLLM(e_script), EDITOR, temperature=0)

pipeline = Pipeline([
    (researcher, "文章主題：{task}"),
    (writer, "文章主題：{task}\n\n研究筆記：\n{研究者}"),
    (editor, "研究筆記：\n{研究者}\n\n短文：\n{撰稿者}"),
])
result = pipeline.run("新進員工必讀：請假與加班規定")
print(result["status"])
review = parse_json(result["outputs"]["編輯"])
print(review["verdict"], review["issues"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [研究者] finished，0.0 秒，輸出 135 字
# [撰稿者] finished，0.0 秒，輸出 143 字
# [編輯] finished，0.0 秒，輸出 216 字
# finished
# 需修改 ['加班第三小時起應為一點六七倍，短文寫成一點五倍']
# ```
#
# 為了版面，這裡把編輯劇本中的 final 省略了，教材中的完整程式會放入修正後的全文（因此輸出字數為 216）。三位成員依序完成了工作，而且編輯成功發現了撰稿者把倍數寫錯的問題。請注意，編輯之所以能發現這個錯誤，是因為我們把研究筆記也交給了它。我們可以從 log 中確認每一站實際收到的內容，例如撰稿者收到的交接資料：

# %%
print(result["log"][1]["input"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 文章主題：新進員工必讀：請假與加班規定
#
# 研究筆記：
# - 病假一年以三十天為限，連續請病假超過三天需附醫院證明【請假規定】
# - 事假一年以十四天為限，事假期間不支薪【請假規定】
# - 平日加班前兩小時以一點三四倍計算加班費，之後以一點六七倍計算【加班與補休】
# - 可選擇以補休代替加班費，補休需在六個月內使用完畢【加班與補休】
# ```
#
# ### STEP 5：測試中途失敗
#
# 最後，我們模擬研究者沒有完成工作的情況，確認流水線會停在第一站：

# %%
class FailingMember:
    name = "研究者"
    def run(self, task):
        return {"status": "max_steps", "answer": None, "trace": None}

result = Pipeline([(FailingMember(), "{task}"), (writer, "{研究者}")]).run("測試")
print(result["status"], len(result["log"]))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [研究者] max_steps，0.0 秒，輸出 0 字
# stopped_at:研究者 1
# ```
#
# ### STEP 6：換上真正的 Qwen
#
# 三位成員可以共用同一個 QwenLLM，模型只需要載入一次：

# %%
llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
researcher = Agent("研究者", llm, [search_handbook], render_role(RESEARCHER))
writer = LLMWorker(llm, WRITER, temperature=0.7)
editor = LLMWorker(llm, EDITOR, temperature=0)
pipeline = Pipeline([
    (researcher, "文章主題：{task}"),
    (writer, "文章主題：{task}\n\n研究筆記：\n{研究者}"),
    (editor, "研究筆記：\n{研究者}\n\n短文：\n{撰稿者}"),
])
result = pipeline.run("新進員工必讀：請假與加班規定")
review = parse_json(result["outputs"]["編輯"])
print(review["verdict"], review["issues"])
print(review["final"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [研究者] finished，9.6 秒，輸出 142 字
# [撰稿者] finished，6.2 秒，輸出 198 字
# [編輯] finished，7.9 秒，輸出 251 字
# 通過 []
# 歡迎加入！生病時不用硬撐，病假一年最多三十天，連續請超過三天記得附上醫院證明；事假一年最多十四天，請假期間不支薪【請假規定】。
#
# 需要加班時，平日前兩小時的加班費是一點三四倍，之後是一點六七倍；如果想多休息，也可以選擇補休，只要在六個月內用完就好【加班與補休】。
# ```
