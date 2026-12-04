"""文本捷径复核：排除单字母选择题 / Yes-No 后，参考答案是否仍出现在证据轮文本中。

用法: python recheck_shortcut.py <dataset_32k.json>
"""
import collections
import json
import re
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))


def n(s):
    return " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "


res = collections.defaultdict(collections.Counter)
ex = collections.defaultdict(list)
for d in data:
    t = d["question_type"]
    if t == "answer_refusal":
        continue
    a = d["answer"].strip()
    if re.fullmatch(r"\(?[A-Fa-f][\.\)]?", a) or a.lower() in ("yes", "no"):
        res[t]["excluded_choice_or_yesno"] += 1
        continue
    ans_ids = set(d["answer_session_ids"])
    ev = [turn for sid, s in zip(d["haystack_session_ids"], d["haystack_sessions"]) if sid in ans_ids
          for turn in s if turn.get("has_answer")]
    hit = any(n(d["answer"]) in n(turn["content"]) for turn in ev)
    res[t]["text_hit" if hit else "text_miss"] += 1
    if not hit and len(ex[t]) < 2:
        ex[t].append((d["question_id"], d["answer"], [turn["content"][-160:] for turn in ev][:1]))

tot = collections.Counter()
print("题型                         自由作答题  答案在证据轮文本中")
for t in ["information_extraction", "multi_session_reasoning", "temporal_reasoning", "knowledge_update"]:
    c = res[t]
    n_free = c["text_hit"] + c["text_miss"]
    tot["hit"] += c["text_hit"]
    tot["free"] += n_free
    print(f"  {t:<26} {n_free:>4}       {c['text_hit']:>3} ({c['text_hit']/max(n_free,1):.0%})   [剔除选择/YesNo {c['excluded_choice_or_yesno']}]")
print(f"  合计自由作答题 {tot['free']}，答案文本直出 {tot['hit']} ({tot['hit']/tot['free']:.0%})")
for t, rows in ex.items():
    for qid, ans, snip in rows:
        print(f"  miss 样例 {t}: {qid} answer={ans!r} evidence_tail={snip[0][-120:]!r}")
