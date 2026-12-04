"""学生策展器 LoRA SFT：Qwen2.5-VL-7B（纯文本模式），只对 target JSON 算损失"""
import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import Dataset
from transformers import (AutoProcessor, AutoModelForImageTextToText, Trainer,
                          TrainingArguments, set_seed)

MODEL = "/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"
RUNS = "/root/autodl-tmp/memory-curator-mm/runs/curator_sft"


class SFTDataset(Dataset):
    def __init__(self, path, processor, max_len=2048):
        self.data = json.load(open(path))
        self.proc = processor
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        ex = self.data[i]
        msgs = [{"role": "user", "content": ex["prompt"]}]
        # prompt 部分（transformers 5.x apply_chat_template 返回 BatchEncoding，取 input_ids）
        enc = self.proc.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        prompt_ids = enc["input_ids"][0] if hasattr(enc, "keys") else enc[0]
        # target 部分（含 eos）
        target_ids = self.proc.tokenizer(ex["target"] + self.proc.tokenizer.eos_token,
                                         return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        input_ids = torch.cat([prompt_ids, target_ids])
        labels = torch.cat([torch.full((len(prompt_ids),), -100), target_ids])
        if len(input_ids) > self.max_len:
            input_ids, labels = input_ids[-self.max_len:], labels[-self.max_len:]
        attn = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attn, "labels": labels}


class TailTrainer(Trainer):
    """只对非 -100 的尾部 token 计算 logits，避免全序列 logits 物化"""
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        n_keep = int((labels != -100).sum(dim=1).max().item())
        outputs = model(**inputs, logits_to_keep=n_keep + 1)
        logits = outputs.logits[:, :-1, :]
        tgt = labels[:, -n_keep:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                 tgt.reshape(-1), ignore_index=-100)
        return (loss, outputs) if return_outputs else loss


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad = torch.zeros((len(batch), maxlen), dtype=torch.long)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
    lab = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        pad[i, :n], mask[i, :n], lab[i, :n] = b["input_ids"], b["attention_mask"], b["labels"]
    return {"input_ids": pad, "attention_mask": mask, "labels": lab}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--out", default=f"{RUNS}/lora")
    args = ap.parse_args()
    set_seed(args.seed)
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    # 策展器只用文本：用 AutoTokenizer 绕过 VL 处理器的 torchvision 依赖
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    class TextProc:
        """最小化的 processor 替身：只提供 apply_chat_template 和 tokenizer"""
        def __init__(self, tok):
            self.tokenizer = tok
        def apply_chat_template(self, msgs, **kw):
            return self.tokenizer.apply_chat_template(msgs, **kw)
    proc = TextProc(tokenizer)
    from transformers import Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                               attn_implementation="sdpa", device_map="cuda")
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_ds = SFTDataset(f"{RUNS}/train.json", proc)
    eval_ds = SFTDataset(f"{RUNS}/test.json", proc)
    trainer = TailTrainer(model=model, args=TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs, learning_rate=1e-4, lr_scheduler_type="cosine",
        warmup_steps=10, bf16=True, logging_steps=10, save_strategy="epoch",
        eval_strategy="epoch", per_device_eval_batch_size=args.bs,
        remove_unused_columns=False, report_to=[], seed=args.seed),
        train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collate)
    t0 = time.time()
    trainer.train()
    model.save_pretrained(f"{args.out}/adapter")
    print(f"TRAIN_DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
