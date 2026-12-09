# -*- coding: utf-8 -*-
# 第 2 章　與大型語言模型對話：對話模板、文字生成與提示設計
# 本檔與 ch02.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 2 章　與大型語言模型對話：對話模板、文字生成與提示設計
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ### 本章準備
#
# 本章使用第 1 章載入的模型與 Tokenizer。若是新開的 Notebook，請先執行下面的程式載入模型。

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# %%
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"   # 顯卡較小可改為 "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype="auto",
    device_map="auto",
)

# %% [markdown]
# ## 2.1 訊息的三種角色與對話模板（Chat Template）
#
# assistant 訊息是模型之前的回覆，你可能會覺得奇怪，為什麼我們要自己把模型說過的話放回去？這是因為模型本身沒有記憶，如果我們希望它知道剛剛聊過什麼，就必須把過去的 user 與 assistant 訊息依序放進 messages 中。

# %%
messages = [
    {"role": "system", "content": "你是一位只用繁體中文回答的數學家教。"},
    {"role": "user", "content": "1 + 1 等於多少？"},
    {"role": "assistant", "content": "1 + 1 等於 2。"},
    {"role": "user", "content": "那再加 3 呢？"},
]

# %% [markdown]
# 那麼這四則訊息送進模型之前，會變成什麼樣子呢？我們同樣可以用 apply_chat_template() 印出來看看：

# %%
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
print(text)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# <|im_start|>system
# 你是一位只用繁體中文回答的數學家教。<|im_end|>
# <|im_start|>user
# 1 + 1 等於多少？<|im_end|>
# <|im_start|>assistant
# 1 + 1 等於 2。<|im_end|>
# <|im_start|>user
# 那再加 3 呢？<|im_end|>
# <|im_start|>assistant
# ```
#
# ## 2.2 模型如何生成文字：Token、Temperature 與生成長度
#
# 而一個 Token 不一定代表一個中文字或一個英文單字，也可能是一個字元、一段文字，甚至是標點符號。不同模型使用的分詞器也可能有所差異，因此同一句話經過不同模型處理後，可能會得到不同的 Token 切分結果。接下來我們就透過一個實際例子，看看一句話經過分詞器處理後，究竟會被切分成哪些 Token。

# %%
ids = tokenizer.encode("我想要退貨")
print(ids)
print([tokenizer.decode([i]) for i in ids])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# [35946, 99172, 99657, 32948]
# ['我', '想要', '退', '貨']
# ```
#
# 為了真正理解這個過程，這次我們自己寫一個迴圈，每次都選分數最高的 Token：

# %%
messages = [{"role": "user", "content": "1 + 1 等於多少？"}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
input_ids = tokenizer([text], return_tensors="pt")["input_ids"].to(model.device)

with torch.no_grad():
    for step in range(5):
        logits = model(input_ids).logits
        next_logits = logits[0, -1, :]
        next_id = torch.argmax(next_logits).item()
        print(step, logits.shape, next_id, repr(tokenizer.decode([next_id])))
        if next_id == tokenizer.eos_token_id:
            break
        next_tensor = torch.tensor([[next_id]], device=model.device)
        input_ids = torch.cat([input_ids, next_tensor], dim=1)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 0 torch.Size([1, 21, 151936]) 16 '1'
# 1 torch.Size([1, 22, 151936]) 488 ' +'
# 2 torch.Size([1, 23, 151936]) 220 ' '
# 3 torch.Size([1, 24, 151936]) 16 '1'
# 4 torch.Size([1, 25, 151936]) 220 ' '
# ```
#
# 其中 z 是模型輸出的分數（logits），T 就是 temperature。我們用三個假設的分數來觀察 T 的影響：

# %%
logits = torch.tensor([2.0, 1.0, 0.5])
for t in [0.5, 1.0, 2.0]:
    probs = torch.softmax(logits / t, dim=-1)
    print(f"T={t}:", [round(p, 3) for p in probs.tolist()])

# %% [markdown]
# 書中的執行結果：
#
# ```text
# T=0.5: [0.844, 0.114, 0.042]
# T=1.0: [0.629, 0.231, 0.14]
# T=2.0: [0.481, 0.292, 0.227]
# ```
#
# 而在實際的generate() 中，我們會用 do_sample 決定要不要抽樣，並用 temperature 控制抽樣的隨機程度：

# %%
inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 貪婪解碼：每次都一樣
output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)

# 抽樣：每次都可能不同
output_ids = model.generate(**inputs, max_new_tokens=64,
                            do_sample=True, temperature=1.2, top_p=0.9)

# %% [markdown]
# ## 2.3 提示設計的四個要素：角色、任務、限制與範例
#
# ## 2.4 結構化輸出：讓模型回傳 JSON
#
# ## 2.5 程式碼實作與解析
#
# ### STEP 1：建立 QwenLLM 類別
#
# 在開發 Agent 的過程中，我們會呼叫模型上百次，如果每次都要重寫一次套用模板、轉 Token、生成、切片、解碼，程式碼會變得非常冗長。因此我們在教材資料夾中建立一個 qwen_llm.py 檔案，把這些步驟包裝成一個類別：
#
# > 以下程式碼位於 **`qwen_llm.py`**，本資料夾已附上完整檔案，不需要在 Notebook 中執行。
#
# ```python
# # qwen_llm.py
# import torch
# from transformers import AutoTokenizer, AutoModelForCausalLM
#
# class QwenLLM:
#     def __init__(self, model_name):
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self.model = AutoModelForCausalLM.from_pretrained(
#             model_name, dtype="auto", device_map="auto"
#         )
#         self.last_usage = {}
#
#     def chat(self, messages, temperature=0.7, max_new_tokens=512):
#         text = self.tokenizer.apply_chat_template(
#             messages, tokenize=False, add_generation_prompt=True,
#             enable_thinking=False,
#         )
#         inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
#         if temperature > 0:
#             gen_kwargs = {"do_sample": True, "temperature": temperature, "top_p": 0.9}
#         else:
#             gen_kwargs = {"do_sample": False}
#         with torch.no_grad():
#             output_ids = self.model.generate(
#                 **inputs, max_new_tokens=max_new_tokens, **gen_kwargs
#             )
#         prompt_len = inputs["input_ids"].shape[1]
#         new_ids = output_ids[0][prompt_len:]
#         self.last_usage = {
#             "prompt_tokens": prompt_len,
#             "completion_tokens": len(new_ids),
#             "finished": bool(len(new_ids) and
#                              new_ids[-1].item() == self.tokenizer.eos_token_id),
#         }
#         return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
# ```

# %%
# 匯入 qwen_llm.py 用到的套件與其中的定義
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from qwen_llm import QwenLLM

# %% [markdown]
# ### STEP 2：封裝 call_llm() 函數
#
# 再大部分的使用場警鐘，我們只需要一個系統提示 + 一個問題，因此為了讓呼叫更簡單，我們在 Notebook 中匯入 QwenLLM，再寫一個 call_llm() 函數：

# %%
import json
from qwen_llm import QwenLLM

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
llm = QwenLLM(MODEL_NAME)

def call_llm(user_prompt, system_prompt="你是一位樂於助人的 AI 助理。",
             temperature=0.7, max_new_tokens=512):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return llm.chat(messages, temperature=temperature,
                    max_new_tokens=max_new_tokens)

print(call_llm("什麼是 AI Agent？請用 50 字以內回答。"))
print(llm.last_usage)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# AI Agent 是以大型語言模型為核心，能自主規劃步驟、使用工具並完成任務的程式。
# {'prompt_tokens': 41, 'completion_tokens': 26, 'finished': True}
# ```
#
# ### STEP 3：設計分類提示
#
# 接下來，我們依照提示設計的四個要素來設計分類器的系統提示。請留意這段提示中的只輸出 JSON、允許的值與範例三個部分。

# %%
CLASSIFY_PROMPT = """你是一位電商客服主管，負責將顧客訊息分類。
請閱讀顧客訊息，並只輸出 JSON，不要輸出任何其他文字。

JSON 格式如下：
{"category": "退貨" 或 "物流" 或 "付款" 或 "其他",
 "urgency": "高" 或 "中" 或 "低",
 "reason": "一句話說明判斷理由"}

範例：
顧客訊息：我的包裹已經五天了還沒到
輸出：{"category": "物流", "urgency": "中", "reason": "顧客詢問包裹配送進度"}
"""

VALID_CATEGORIES = {"退貨", "物流", "付款", "其他"}
VALID_URGENCY = {"高", "中", "低"}

# %% [markdown]
# ### STEP 4：清理與解析 JSON
#
# 模型有時會用 Markdown 把 JSON 包起來，因此我們寫一個 parse_json() 函數，先去掉前後的 ``` 與 json 字樣，再交給 json.loads() 解析。

# %%
def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    return json.loads(text)

print(parse_json('```json\n{"a": 1}\n```'))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# {'a': 1}
# ```
#
# ### STEP 5：驗證與重試
#
# 現在我們把前面的元件組合起來，完成 classify_message() 函數。這個函數會最多嘗試 max_retries 次，每次都會檢查回覆是不是合法的 JSON、解析出來的是不是字典，以及欄位內容是不是在允許的值之中。

# %%
def classify_message(message, max_retries=3):
    for attempt in range(1, max_retries + 1):
        raw = call_llm(f"顧客訊息：{message}", system_prompt=CLASSIFY_PROMPT,
                       temperature=0, max_new_tokens=128)
        try:
            result = parse_json(raw)
        except json.JSONDecodeError:
            print(f"第 {attempt} 次：回傳的不是合法 JSON，重新嘗試")
            continue
        if (isinstance(result, dict)
                and result.get("category") in VALID_CATEGORIES
                and result.get("urgency") in VALID_URGENCY):
            return result
        print(f"第 {attempt} 次：欄位內容不符合規定，重新嘗試")
    return {"category": "其他", "urgency": "中",
            "reason": "模型無法正確分類，交由人工處理"}

# %% [markdown]
# ### STEP 6：測試分類器
#
# 現在讓我們用幾則顧客訊息來測試這個分類器：

# %%
test_messages = [
    "我收到的杯子破了，可以退貨嗎？",
    "信用卡被扣款兩次！！",
    "請問你們有實體店面嗎？",
]
for m in test_messages:
    print(m)
    print("  →", classify_message(m))

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 我收到的杯子破了，可以退貨嗎？
#   → {'category': '退貨', 'urgency': '高', 'reason': '顧客收到損壞商品並要求退貨'}
# 信用卡被扣款兩次！！
#   → {'category': '付款', 'urgency': '高', 'reason': '顧客反映重複扣款'}
# 請問你們有實體店面嗎？
#   → {'category': '其他', 'urgency': '低', 'reason': '一般詢問，與訂單無關'}
# ```
