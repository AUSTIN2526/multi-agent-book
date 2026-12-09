# -*- coding: utf-8 -*-
# 第 1 章　AI Agent 入門與開發環境建置
# 本檔與 ch01.ipynb 內容相同，以「# %%」分隔儲存格，可在 VS Code、Spyder 中逐格執行。


# %% [markdown]
# # 第 1 章　AI Agent 入門與開發環境建置
#
# 本 Notebook 收錄書中本章的所有程式碼，請依序執行。說明文字摘自書中，「書中的執行結果」是作者執行時的輸出，供你對照；使用大型語言模型的結果每次可能略有不同。
#
# ## 1.1 從聊天機器人到 AI 團隊：Agent 的發展歷程
#
# ## 1.2 拆解 Agent 的四大元件：模型、記憶、工具與規劃
#
# ## 1.3 為什麼需要多 Agent：單一 Agent 的三個限制
#
# ## 1.4 開發環境建置：Python、PyTorch 與 Qwen 模型
#
# 安裝完成後，打開命令提示字元（macOS 為終端機），輸入以下指令確認版本：
#
# 請在命令提示字元（macOS 為終端機）中執行：
#
# ```bash
# python --version
# ```
#
# 書中的執行結果：
#
# ```text
# Python 3.11.9
# ```
#
# 在 Python 中，安裝每一個函式庫都使用pip install 函式庫名稱的指令。本章節需要三個函式庫：jupyter 用來撰寫與執行程式，transformers 負責下載與載入 Qwen 模型，accelerate 則會自動把模型放到顯示卡上。
#
# 請在命令提示字元（macOS 為終端機）中執行：
#
# ```bash
# pip install jupyter transformers accelerate
# ```
#
# 安裝完成後，切換到本書教材的資料夾，輸入 jupyter notebook 即可開啟瀏覽器中的開發介面。
#
# 請在命令提示字元（macOS 為終端機）中執行：
#
# ```bash
# jupyter notebook
# ```
#
# ## 1.5 程式碼實作與解析
#
# ### STEP 1：確認 PyTorch 與顯示卡
#
# 在載入模型之前，我們先確認 PyTorch 是否安裝成功，以及它能不能使用顯示卡。

# %%
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print(torch.__version__)
print(torch.cuda.is_available())

# %% [markdown]
# 書中的執行結果：
#
# ```text
# 2.9.1+cu126
# True
# ```
#
# ### STEP 2：載入分詞器與模型
#
# 接著我們使用 AutoTokenizer，它是一個分詞器（Tokenizer）主要負責文字 ↔ Token的轉換，而與 AutoModelForCausalLM 則是用於載入 Qwen，讓模型則負責根據前面的 Token 預測下一個 Token。

# %%
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"   # 顯卡較小可改為 "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype="auto",
    device_map="auto",
)
print(model.device, model.dtype)
print(f"{model.num_parameters() / 1e9:.2f}B")

# %% [markdown]
# 書中的執行結果：
#
# ```text
# cuda:0 torch.bfloat16
# 4.02B
# ```
#
# ### STEP 3：準備對話並套用對話模板
#
# 而在一個聊天機器人中我們需要做的事情是將想問的問題放進一個 messages 串列中當成上下文，每一個串列中的每一則訊息都是一個字典，其中 role 代表誰說的，content 代表說了什麼，但由於每個模型的聊天格式不同，因此我們還需要接著使用 apply_chat_template() 把這些訊息轉成模型訓練時所使用的格式。

# %%
messages = [
    {"role": "user", "content": "你好，請用一句話介紹你自己。"}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
print(text)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# <|im_start|>user
# 你好，請用一句話介紹你自己。<|im_end|>
# <|im_start|>assistant
# ```
#
# ### STEP 4：把文字轉成 Token
#
# 模型看不懂文字，只看得懂數字，因此我們需要用分詞器把上一步的文字轉成 Token 編號，並且搬到與模型相同的裝置上。

# %%
inputs = tokenizer([text], return_tensors="pt").to(model.device)
print(inputs["input_ids"].shape)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# torch.Size([1, 18])
# ```
#
# ### STEP 5：生成回覆並解碼
#
# 最後我們使用 model.generate() 讓模型開始生成，其中最重要的參數是max_new_tokens ，它代表最多生成幾個新的 Token，避免模型無限地說下去。

# %%
output_ids = model.generate(**inputs, max_new_tokens=128)
print(output_ids.shape)

prompt_len = inputs["input_ids"].shape[1]
new_ids = output_ids[0][prompt_len:]
reply = tokenizer.decode(new_ids, skip_special_tokens=True)
print(reply)

# %% [markdown]
# 書中的執行結果：
#
# ```text
# torch.Size([1, 41])
# 你好！我是通義千問，一個由阿里巴巴開發的大型語言模型，很樂意為你提供幫助。
# ```
