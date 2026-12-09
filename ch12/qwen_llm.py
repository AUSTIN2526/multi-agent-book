# qwen_llm.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class QwenLLM:
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype="auto", device_map="auto"
        )
        self.last_usage = {}

    def chat(self, messages, temperature=0.7, max_new_tokens=512):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        if temperature > 0:
            gen_kwargs = {"do_sample": True, "temperature": temperature, "top_p": 0.9}
        else:
            gen_kwargs = {"do_sample": False}
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, **gen_kwargs
            )
        prompt_len = inputs["input_ids"].shape[1]
        new_ids = output_ids[0][prompt_len:]
        self.last_usage = {
            "prompt_tokens": prompt_len,
            "completion_tokens": len(new_ids),
            "finished": bool(len(new_ids) and
                             new_ids[-1].item() == self.tokenizer.eos_token_id),
        }
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
