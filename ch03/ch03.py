# -*- coding: utf-8 -*-
# 第 3 章　讓 Agent 記住對話：記憶與上下文管理
# 本檔與 ch03.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 3 章　讓 Agent 記住對話：記憶與上下文管理
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用第 2 章的 `QwenLLM`、`parse_json()` 與 `call_llm()`。`classifier2.py` 收錄了第 2 章的定義。

# %%
from classifier2 import *

# %%
llm = QwenLLM(MODEL_NAME)

def call_llm(user_prompt, system_prompt="你是一位樂於助人的 AI 助理。",
             temperature=0.7, max_new_tokens=512):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return llm.chat(messages, temperature=temperature,
                    max_new_tokens=max_new_tokens)

# %% [markdown]
# ## 3.1 模型其實沒有記憶：每次 generate() 都是第一次見面
#
# 首先我們先用 call_llm() 做一個小實驗，在第一次告訴模型你的名字，第二次問它你叫什麼：

# %%
print(call_llm("你好，我叫小明。"))
print(call_llm("我叫什麼名字？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 你好，小明！很高興認識你，有什麼我可以幫忙的嗎？
# 抱歉，我無法得知你的名字。如果你願意告訴我，我很樂意這樣稱呼你！
# ```
#
# ## 3.2 短期記憶：對話紀錄與滑動視窗
#
# 最直覺的記憶處理方式，就是把每一輪的 user 與 assistant 訊息都存進一個串列，每次呼叫時整個送出去，讓我們先看看以下實作：

# %%
class ChatSession:
    def __init__(self, llm, system_prompt):
        self.llm = llm
        self.system = {"role": "system", "content": system_prompt}
        self.history = []

    def build_messages(self):
        return [self.system] + self.history

    def ask(self, user_text):
        self.history.append({"role": "user", "content": user_text})
        reply = self.llm.chat(self.build_messages())
        self.history.append({"role": "assistant", "content": reply})
        return reply

# %% [markdown]
# 可以看到這個類別把要送出哪些訊息獨立成 build_messages() 方法，這是一個很重要的設計，而接下來的滑動視窗、摘要記憶與長期記憶，都只需要繼承這個類別並改寫 build_messages()，這樣子ask() 的流程我們就可以完全不用更動了。

# %%
session = ChatSession(llm, "你是一位親切的英文家教。")
print(session.ask("你好，我叫小明。"))
print(session.ask("我叫什麼名字？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 你好，小明！今天想練習哪一方面的英文呢？
# 你叫小明！需要我幫你用英文自我介紹嗎？
# ```
#
# 當你這樣修改後，可以發現這次模型記得你的名字了，但這種做法的問題是，對話紀錄會無限地成長，為了觀察它成長得有多快，我們寫一個計算 Token 數量的函數，它的做法和 QwenLLM.chat() 一樣，先套用對話模板，再計算編碼後的長度，所以算出來的就是模型實際會讀到的 Token 數：

# %%
def count_tokens(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    return len(tokenizer.encode(text))

print(count_tokens(llm.tokenizer, session.build_messages()))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 78
# ```
#
# 圖3.2

# %%
class WindowSession(ChatSession):
    def __init__(self, llm, system_prompt, max_turns=3):
        super().__init__(llm, system_prompt)
        self.max_turns = max_turns

    def build_messages(self):
        recent = self.history[-(self.max_turns * 2 + 1):]
        return [self.system] + recent

# %% [markdown]
# ## 3.3 摘要記憶：用模型壓縮過去的對話
#
# 摘要記憶的流程是這樣的：每次回答後計算目前的 Token 數，一旦超過上限，就把最近幾輪以外的舊對話交給模型寫成摘要，再把摘要放進 system 訊息中，舊對話則從 history 移除。

# %%
SUMMARY_PROMPT = """你是一位對話記錄員。請把以下對話濃縮成一段摘要，
保留使用者的姓名、目標、偏好與尚未完成的事項，不超過 100 字。"""

class SummarySession(ChatSession):
    def __init__(self, llm, system_prompt, tokenizer,
                 max_tokens=1500, keep_turns=2):
        super().__init__(llm, system_prompt)
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.keep_turns = keep_turns
        self.summary = ""

    def build_messages(self):
        system_text = self.system["content"]
        if self.summary:
            system_text += f"\n\n【先前對話摘要】{self.summary}"
        return [{"role": "system", "content": system_text}] + self.history

    def compress(self):
        keep = self.keep_turns * 2
        old, self.history = self.history[:-keep], self.history[-keep:]
        dialog = "\n".join(f"{m['role']}：{m['content']}" for m in old)
        if self.summary:
            dialog = f"舊摘要：{self.summary}\n{dialog}"
        self.summary = self.llm.chat(
            [{"role": "system", "content": SUMMARY_PROMPT},
             {"role": "user", "content": dialog}],
            temperature=0, max_new_tokens=200,
        )

    def ask(self, user_text):
        reply = super().ask(user_text)
        too_long = count_tokens(self.tokenizer, self.build_messages()) > self.max_tokens
        if too_long and len(self.history) > self.keep_turns * 2:
            self.compress()
        return reply

# %% [markdown]
# ## 3.4 長期記憶：把重要事實存進檔案
#
# 而前面兩種記憶方式都有一個共同的弱點，它們都存在程式的變數裡，只要關掉 Notebook，所有記憶就消失了。而長期記憶要解決的，就是跨越對話的記憶。長期記憶和短期記憶有兩個不同。它存的不是對話本身，而是從對話中提煉出來的事實，例如使用者叫小明、使用者喜歡用表格整理重點；而且它存在硬碟的檔案中，程式重新啟動時可以再讀回來。

# %%
import json, os

class LongTermMemory:
    def __init__(self, path):
        self.path = path
        self.facts = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.facts = json.load(f)

    def add(self, new_facts):
        for fact in new_facts:
            if fact not in self.facts:
                self.facts.append(fact)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.facts, f, ensure_ascii=False, indent=2)

    def as_text(self):
        return "\n".join(f"- {fact}" for fact in self.facts)

# %% [markdown]
# ## 3.5 程式碼實作與解析
#
# ### STEP 1：建立假模型 FakeLLM
#
# 我們寫一個和 QwenLLM 一樣擁有 chat() 方法的類別，但它不會載入任何模型，而是根據系統提示回傳固定的內容，並把每次收到的 messages 記錄在 calls 中。

# %%
class FakeLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, temperature=0.7, max_new_tokens=512):
        self.calls.append(messages)
        system = messages[0]["content"]
        if system.startswith("你是一位對話記錄員"):
            return "使用者叫小明，正在準備多益考試。"
        if system.startswith("你是一位記憶管理員"):
            return '["使用者叫小明", "使用者喜歡用表格整理重點"]'
        return f"（第 {len(self.calls)} 次回覆）"

# %% [markdown]
# 接著我們用它來測試滑動視窗，問四個問題後，印出最後一次送進模型的 messages：

# %%
fake = FakeLLM()
session = WindowSession(fake, "你是一位英文家教。", max_turns=2)
for i in range(1, 5):
    session.ask(f"第 {i} 個問題")
for m in fake.calls[-1]:
    print(m["role"], ":", m["content"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# system : 你是一位英文家教。
# user : 第 2 個問題
# assistant : （第 2 次回覆）
# user : 第 3 個問題
# assistant : （第 3 次回覆）
# user : 第 4 個問題
# ```
#
# ### STEP 2：測試摘要是否正確觸發
#
# 接下來測試 SummarySession。為了讓壓縮快一點發生，我們故意把 max_tokens 設得很小。這裡只需要 Qwen 的分詞器來計算 Token，分詞器的檔案很小，載入幾乎不花時間。

# %%
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

fake = FakeLLM()
session = SummarySession(fake, "你是一位英文家教。", tokenizer,
                         max_tokens=150, keep_turns=1)
for i in range(1, 5):
    session.ask(f"第 {i} 個問題：我叫小明，我正在準備多益考試。")
    print(f"第 {i} 輪：history={len(session.history)} 則，"
          f"摘要={session.summary or '（無）'}")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 第 1 輪：history=2 則，摘要=（無）
# 第 2 輪：history=2 則，摘要=使用者叫小明，正在準備多益考試。
# 第 3 輪：history=2 則，摘要=使用者叫小明，正在準備多益考試。
# 第 4 輪：history=2 則，摘要=使用者叫小明，正在準備多益考試。
# ```
#
# ### STEP 3：從對話中擷取長期記憶
#
# 長期記憶需要事實，而事實要從使用者的話中提煉出來。這正好可以用結構化輸出 + 驗證：請模型輸出一個 JSON 字串陣列，再用程式檢查格式。

# %%
EXTRACT_PROMPT = """你是一位記憶管理員。請從使用者的訊息中擷取「值得長期記住的事實」，
例如姓名、學習目標、程度、偏好的學習方式。
只輸出 JSON 字串陣列，例如 ["使用者叫小華", "使用者喜歡看例句"]。
如果沒有值得記住的事實，請輸出 []。"""

def extract_facts(llm, user_text):
    raw = llm.chat(
        [{"role": "system", "content": EXTRACT_PROMPT},
         {"role": "user", "content": user_text}],
        temperature=0, max_new_tokens=128,
    )
    try:
        facts = parse_json(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(facts, list):
        return []
    return [f for f in facts if isinstance(f, str) and f.strip()]

# %% [markdown]
# 其中 parse_json() 就是前面寫好的函數，和分類器不同的是，擷取失敗時我們不重試，而是直接回傳空串列，因為少記一件事通常比記錯一件事安全。最後一行則過濾掉不是字串、或是只有空白的項目。我們用幾個不正常的模型輸出來測試：

# %%
class ReplyLLM:
    def __init__(self, reply):
        self.reply = reply
    def chat(self, messages, **kwargs):
        return self.reply

for raw in ['不是json', '{"a": 1}', '["好", 3, " "]', '```json\n["x"]\n```']:
    print(repr(raw), "→", extract_facts(ReplyLLM(raw), "測試"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# '不是json' → []
# '{"a": 1}' → []
# '["好", 3, " "]' → ['好']
# '```json\n["x"]\n```' → ['x']
# ```
#
# ### STEP 4：組合成學習助理
#
# 現在我們把摘要記憶與長期記憶組合起來。StudyAssistant 繼承 SummarySession，並加上一個 LongTermMemory：

# %%
TUTOR_PROMPT = "你是一位親切的英文學習助理，請用繁體中文回答，並依照使用者的程度與喜好調整說明方式。"

class StudyAssistant(SummarySession):
    def __init__(self, llm, tokenizer, memory_path, max_tokens=1500):
        super().__init__(llm, TUTOR_PROMPT, tokenizer, max_tokens=max_tokens)
        self.memory = LongTermMemory(memory_path)

    def build_messages(self):
        messages = super().build_messages()
        if self.memory.facts:
            messages[0]["content"] += "\n\n【關於使用者的長期記憶】\n" + self.memory.as_text()
        return messages

    def ask(self, user_text):
        reply = super().ask(user_text)
        new_facts = extract_facts(self.llm, user_text)
        if new_facts:
            self.memory.add(new_facts)
            print(f"  （記住了：{new_facts}）")
        return reply

# %% [markdown]
# 同樣地，我們先用假模型確認重開程式後還記得這件事：

# %%
bot = StudyAssistant(FakeLLM(), tokenizer, "student.json")
bot.ask("我叫小明，我喜歡用表格整理重點。")

# 模擬程式重新啟動：建立一個全新的助理
bot2 = StudyAssistant(FakeLLM(), tokenizer, "student.json")
print(bot2.build_messages()[0]["content"])

# %% [markdown]
# 書中的執行結果：
#
# ```text
#   （記住了：['使用者叫小明', '使用者喜歡用表格整理重點']）
# 你是一位親切的英文學習助理，請用繁體中文回答，並依照使用者的程度與喜好調整說明方式。
#
# 【關於使用者的長期記憶】
# - 使用者叫小明
# - 使用者喜歡用表格整理重點
# ```
#
# ### STEP 5：換上真正的 Qwen
#
# 我們把 FakeLLM 換成 QwenLLM，其他程式碼一行都不用改：

# %%
import os
if os.path.exists("student.json"):
    os.remove("student.json")          # 清掉假模型留下的記憶

llm = QwenLLM("Qwen/Qwen3-4B-Instruct-2507")
bot = StudyAssistant(llm, llm.tokenizer, "student.json")
print(bot.ask("嗨，我叫小明，我在準備多益，目標 800 分。我比較喜歡用表格整理重點。"))
print(bot.ask("可以幫我整理 affect 和 effect 的差別嗎？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
#   （記住了：['使用者叫小明', '使用者正在準備多益考試', '使用者的目標是 800 分', '使用者喜歡用表格整理重點']）
# 嗨，小明！目標 800 分很棒，我們可以從單字與文法開始幫你打好基礎。
#
# | 單字 | 詞性 | 意思 | 例句 |
# |---|---|---|---|
# | affect | 動詞 | 影響 | The weather affects my mood. |
# | effect | 名詞 | 效果、影響 | The new policy had a big effect. |
# ```
#
# ### STEP 6：重新啟動後測試
#
# 最後請你重新啟動 Notebook 的核心（Kernel），重新載入模型並建立一個新的助理，直接問它：

# %%
bot = StudyAssistant(llm, llm.tokenizer, "student.json")
print(bot.ask("你還記得我是誰、我的目標是什麼嗎？"))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 當然記得！你是小明，正在準備多益，目標是 800 分，而且喜歡用表格整理重點。今天想繼續練習哪個部分呢？
# ```
