"""严格对比：教师 v3 在学生的 96 测试题上的 acc（同题配对）+ 学生按题型 + payload 统计。"""
import json

test_qids = set(r["qid"] for r in
                (json.loads(l) for l in open("memory-curator/runs/student_eval.jsonl",
                                             encoding="utf-8")))

sj = [r for r in (json.loads(l) for l in open("memory-curator/runs/student_eval_judged.jsonl", encoding="utf-8")) if r["judge"] >= 0]
tj = [r for r in (json.loads(l) for l in open("memory-curator/runs/teacher_v3_eval_judged.jsonl", encoding="utf-8")) if r["judge"] >= 0]

t_test = [r for r in tj if r["qid"] in test_qids]
s_test = [r for r in sj if r["qid"] in test_qids]

print(f"n: student={len(s_test)} teacher_on_same={len(t_test)}")
print(f"student acc: {sum(r['judge'] for r in s_test)/len(s_test):.3f}")
print(f"teacher v3 acc (same 96): {sum(r['judge'] for r in t_test)/len(t_test):.3f}")

# 配对差异
smap = {r["qid"]: r["judge"] for r in s_test}
pairs = [(smap[r["qid"]], r["judge"]) for r in t_test if r["qid"] in smap]
if pairs:
    diff = sum(a - b for a, b in pairs) / len(pairs)
    wins = sum(1 for a, b in pairs if a > b)
    losses = sum(1 for a, b in pairs if a < b)
    print(f"paired diff (student-teacher): {diff:+.3f}  wins={wins} losses={losses} ties={len(pairs)-wins-losses}")

# 按题型
print("\nstudent by qtype:")
import collections
types = collections.defaultdict(list)
for r in s_test:
    types[r["qtype"]].append(r["judge"])
for t, v in sorted(types.items()):
    print(f"  {t}: {sum(v)/len(v):.3f} (n={len(v)})")

# payload 统计
chars = [r["payload_chars"] for r in sj]
chars.sort()
print(f"\nstudent payload chars: med={chars[len(chars)//2]} p90={chars[int(len(chars)*0.9)]} max={chars[-1]}")
