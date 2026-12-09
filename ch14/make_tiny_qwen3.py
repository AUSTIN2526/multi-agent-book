# -*- coding: utf-8 -*-
"""建立第 14 章使用的測試用小模型 ./tiny-qwen3

書中 14.2 節用一個很小的 Qwen3 模型示範 KV Cache 與量化。它和 Qwen3 的架構相同、
沿用 Qwen 的 Tokenizer，但只有 2 層、權重是隨機初始化的，所以輸出的文字沒有意義，
只用來觀察速度、大小與量化前後輸出是否相同。

執行一次即可：
    python make_tiny_qwen3.py
"""
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

SOURCE = "Qwen/Qwen3-4B-Instruct-2507"     # 只下載 Tokenizer，不下載模型權重
OUTPUT = "./tiny-qwen3"

tokenizer = AutoTokenizer.from_pretrained(SOURCE)
config = Qwen3Config(
    vocab_size=len(tokenizer),
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,                    # 每層 7 個 Linear，共 14 個
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=4096,
    tie_word_embeddings=False,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
)
torch.manual_seed(0)
model = Qwen3ForCausalLM(config)
model.generation_config.eos_token_id = tokenizer.eos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id
model.save_pretrained(OUTPUT)
tokenizer.save_pretrained(OUTPUT)
print(f"已建立 {OUTPUT}，參數數量：{model.num_parameters():,}")
