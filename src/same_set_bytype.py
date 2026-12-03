"""同题同题型：student(96) vs oracleW(96切片) + teacher_v2(500) vs oracleW(500)。
验证"策展超完美选择"是否在学生端成立（写论文前必须钉死的链条）。"""
import json

import collections


def load(path):
    return [r for r in (json.loads(l) for l in open(path, encoding="utf-8"))
            if r["judge"] >= 0]


ow = {r["qid"]: r for r in load("memory-curator/runs/oracle_wrapped_eval_judged.jsonl")}
sj = {r["qid"]: r for r in load("memory-curator/runs/student_eval_judged.jsonl")}
tj = {r["qid"]: r for r in load("memory-curator/runs/teacher_v2_eval_judged.jsonl")}


def by_type_compare(a, b, aname, bname):
    types = collections.defaultdict(lambda: [0, 0, 0])   # [a_sum, b_sum, n]
    for qid, ra in a.items():
        rb = b.get(qid)
        if rb is None:
            continue
        t = ra["qtype"]
        types[t][0] += ra["judge"]
        types[t][1] += rb["judge"]
        types[t][2] += 1
    print(f"\n=== {aname} vs {bname}（同题配对） ===")
    print(f"{'qtype':26s} {aname:>10s} {bname:>10s} {'diff':>7s} {'n':>4s}")
    tot = [0, 0, 0]
    for t, (sa, sb, n) in sorted(types.items()):
        print(f"{t:26s} {sa/n:10.3f} {sb/n:10.3f} {(sa-sb)/n:+7.3f} {n:4d}")
        tot[0] += sa; tot[1] += sb; tot[2] += n
    if tot[2]:
        print(f"{'TOTAL':26s} {tot[0]/tot[2]:10.3f} {tot[1]/tot[2]:10.3f} "
              f"{(tot[0]-tot[1])/tot[2]:+7.3f} {tot[2]:4d}")


# 学生（96 测试集）vs oracleW 同题
by_type_compare(sj, ow, "student", "oracleW")
# 教师 v2（全 500）vs oracleW 同题
by_type_compare(tj, ow, "teacher_v2", "oracleW")
