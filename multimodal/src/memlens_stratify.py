"""按题型分层抽样：每题等量抽取，保证五条件在全部题型上有数据"""
import json
import sys
from collections import Counter

DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
qs = json.load(open(f"{DATA}/dataset_32k.json"))
print("全集:", dict(Counter(q["question_type"] for q in qs)))
print("前60:", dict(Counter(q["question_type"] for q in qs[:60])))

# 分层抽样：每题型取前 N 题（跳过拒答题）
PER_TYPE = int(sys.argv[1]) if len(sys.argv) > 1 else 15
SKIP = {"answer_refusal"}
by_type = {}
for q in qs:
    if q["question_type"] in SKIP:
        continue
    by_type.setdefault(q["question_type"], []).append(q)

sample = []
for t, lst in sorted(by_type.items()):
    sample.extend(lst[:PER_TYPE])
print(f"\n分层抽样 {PER_TYPE}/题型 → 共 {len(sample)} 题:", dict(Counter(q["question_type"] for q in sample)))
json.dump([q["question_id"] for q in sample],
          open(f"{DATA}/stratified_ids.json", "w"))
print("STRATIFY_DONE")
