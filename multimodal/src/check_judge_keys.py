"""确认 MemLens 各题型的 question_subtype 值与 judge prompt key 的对应"""
import json
import sys
sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm/memlens_official")
from judge_prompts import information_extraction as ie, multi_session_reasoning as msr, \
    temporal_reasoning as tr, knowledge_update as ku

DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
qs = json.load(open(f"{DATA}/dataset_32k.json"))
pairs = {}
for q in qs:
    pairs.setdefault((q["question_type"], q["question_subtype"]), 0)
    pairs[(q["question_type"], q["question_subtype"])] += 1
print("题型/子类型 → 题数")
for k, v in sorted(pairs.items()):
    print(f"  {k}: {v}")
print("\nIE keys:", list(ie.CRITERIA))
print("MSR keys:", list(msr.CRITERIA))
print("TR keys:", list(tr.CRITERIA))
print("KU keys:", list(ku.CRITERIA))
