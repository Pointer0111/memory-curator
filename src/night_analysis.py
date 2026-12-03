"""夜数据终析：
① 三种子同题对照：teacher_v3 / bm25_direct 在各种子自己的测试集上切片
② gold-only 判决：教师gold-only vs oracleW（同题全量）+ 按题型
③ M 迁移同题：student_m vs teacher_M / bm25_M 在 s7 测试集上切片
"""
import json
import collections


def load(path):
    return {r["qid"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8"))
            if r["judge"] >= 0}


t3 = load("memory-curator/runs/teacher_v3_eval_judged.jsonl")
bm = load("memory-curator/runs/bm25_direct_eval_judged.jsonl")
ow = load("memory-curator/runs/oracle_wrapped_eval_judged.jsonl")
go = load("memory-curator/runs/teacher_goldonly_eval_judged.jsonl")
tm = load("memory-curator/runs/teacher_m_eval_judged.jsonl")
bmm = load("memory-curator/runs/bm25_direct_m_eval_judged.jsonl")
st = {"s7": load("memory-curator/runs/student_eval_judged.jsonl"),
      "s8": load("memory-curator/runs/student_s8_eval_judged.jsonl"),
      "s9": load("memory-curator/runs/student_s9_eval_judged.jsonl")}
stm = load("memory-curator/runs/student_m_eval_judged.jsonl")

# ① 三种子：学生 vs 教师 vs bm25（各自的测试集，同题）
print("=== ① 三种子同题对照（各测自集） ===")
print(f"{'seed':5s} {'student':>8s} {'teacher':>8s} {'bm25':>8s} {'n':>4s}")
for seed, smap in st.items():
    qids = list(smap.keys())
    tacc = sum(t3[q]["judge"] for q in qids if q in t3) / len(qids)
    bacc = sum(bm[q]["judge"] for q in qids if q in bm) / len(qids)
    sacc = sum(r["judge"] for r in smap.values()) / len(smap)
    print(f"{seed:5s} {sacc:8.3f} {tacc:8.3f} {bacc:8.3f} {len(qids):4d}")

# ② gold-only 判决（500 同题）
print("\n=== ② gold-only教师 vs oracleW（同500题） ===")
qids = [q for q in go if q in ow]
print(f"gold-only teacher: {sum(go[q]['judge'] for q in qids)/len(qids):.3f}")
print(f"oracleW:           {sum(ow[q]['judge'] for q in qids)/len(qids):.3f}")
types = collections.defaultdict(lambda: [0, 0, 0])
for q in qids:
    t = ow[q]["qtype"]
    types[t][0] += go[q]["judge"]
    types[t][1] += ow[q]["judge"]
    types[t][2] += 1
for t, (g, o, n) in sorted(types.items()):
    print(f"  {t:26s} goldonly={g/n:.3f} oracleW={o/n:.3f} diff={(g-o)/n:+.3f} (n={n})")

# ③ M 迁移（s7 测试集同题）
print("\n=== ③ M 迁移同题（s7 的 96 题） ===")
qids = list(stm.keys())
print(f"student_m(s7零样本): {sum(stm[q]['judge'] for q in qids)/len(qids):.3f}")
print(f"teacher_M:           {sum(tm[q]['judge'] for q in qids if q in tm)/len(qids):.3f}")
print(f"bm25_direct_M:       {sum(bmm[q]['judge'] for q in qids if q in bmm)/len(qids):.3f}")
# S 上同题的对照
print(f"[S 同题对照] student={sum(st['s7'][q]['judge'] for q in qids)/len(qids):.3f}"
      f" teacher={sum(t3[q]['judge'] for q in qids if q in t3)/len(qids):.3f}"
      f" bm25={sum(bm[q]['judge'] for q in qids if q in bm)/len(qids):.3f}")
