"""全文数据审计：从判分文件重算所有正文表格中的数字，逐个核对"""
import json
import collections


def load(path, cond=None):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    if cond:
        recs = [r for r in recs if r.get("cond") == cond]
    return [r for r in recs if r.get("judge", r.get("qwen_judge", -1)) >= 0]


def acc(recs):
    if not recs:
        return None
    return sum(r["judge"] for r in recs) / len(recs)


print("=" * 60)
print("ch4 表格审计")
print("=" * 60)

# ---- 表：训练集 vs 独立测试集 ----
# 来源：memt_tf_check 输出（手录），无jsonl文件
# 训练集 CE: 0.005-0.013, argmax=1.000
# 独立测试集 CE: 1.42-1.68, argmax=0.75
print("\n[表4.1 训练集vs独立测试集] 手录数据，无jsonl——来源可信但需人工核对日志")

# ---- 表：理想参照阶梯 ----
# 来源：runs/e0_5/*.json (E0.5实验)
e05 = {}
for name in ["full", "nomem", "mem_base", "oracleB", "oracleA1", "oracleA1_g4",
             "oracleA2", "delta", "delta_null", "prefix"]:
    path = f"memory-curator/runs/e0_5/{name}.json"
    try:
        d = json.load(open(path, encoding="utf-8"))
        e05[name] = d["agg"]["hit"]
    except FileNotFoundError:
        e05[name] = None

print("\n[表4.2 理想参照阶梯] 论文中的数字 vs 实际数据：")
thesis_vals = {
    "无记忆": 0.090, "训练后读出": 0.110, "真实键替换": 0.070,
    "真实键+理想存储": 0.090, "门控放大4x": 0.040,
    "证据前缀直投": 1.000, "边际差注入": 0.760
}
data_map = {
    "无记忆": e05.get("nomem"),
    "训练后读出": e05.get("mem_base"),
    "真实键替换": e05.get("oracleB"),
    "真实键+理想存储": e05.get("oracleA1"),
    "门控放大4x": e05.get("oracleB_g4"),
    "证据前缀直投": e05.get("prefix"),
    "边际差注入": e05.get("delta"),
}
for label, tv in thesis_vals.items():
    dv = data_map.get(label)
    if dv is not None:
        match = "✅" if abs(tv - dv) < 0.005 else f"❌ thesis={tv:.3f} data={dv:.3f}"
        print(f"  {label:12s} {match}")
    else:
        print(f"  {label:12s} ⚠️ no data file")

# delta_null 应该是 0.060
dn = e05.get("delta_null")
if dn is not None:
    print(f"  delta_null    data={dn:.3f} (论文中提到0.060)")

print("\n" + "=" * 60)
print("ch5 表格审计")
print("=" * 60)

# ---- 表：容量阶梯 ----
print("\n[表5.1 容量阶梯] 来源：day1_preds_judged + oracle_wrapped_eval_judged")
full = load("memory-curator/runs/day1_preds_judged.jsonl", "full")
nomem = load("memory-curator/runs/day1_preds_judged.jsonl", "nomem")
oracle = load("memory-curator/runs/day1_preds_judged.jsonl", "oracle")
oracleW = load("memory-curator/runs/oracle_wrapped_eval_judged.jsonl")
noise2 = load("memory-curator/runs/day1_ext_judged.jsonl")  # 需要按cond过滤

# ext文件的cond字段
ext = [json.loads(l) for l in open("memory-curator/runs/day1_ext_judged.jsonl", encoding="utf-8")]
noise2 = [r for r in ext if r["cond"] == "oracle_noise2" and r["judge"] >= 0]
noise8 = [r for r in ext if r["cond"] == "oracle_noise8" and r["judge"] >= 0]

checks = {
    "无证据": (acc(nomem), 0.074),
    "全量历史": (acc(full), 0.486),
    "金标+2干扰": (acc(noise2) if noise2 else None, 0.644),
    "金标+8干扰": (acc(noise8) if noise8 else None, 0.606),
    "金标(消息格式)": (acc(oracle), 0.684),
    "金标(摘录块格式)": (acc(oracleW), 0.722),
}
for label, (dv, tv) in checks.items():
    if dv is not None:
        match = "✅" if abs(dv - tv) < 0.005 else f"❌ thesis={tv:.3f} data={dv:.3f}"
        print(f"  {label:16s} {match}")
    else:
        print(f"  {label:16s} ⚠️ no data")

# ---- 表：预算剂量响应 ----
print("\n[表5.2 预算剂量响应]")
for k in [2, 4, 8, 16]:
    recs = [r for r in ext if r["cond"] == f"oracle_last{k}" and r["judge"] >= 0]
    if recs:
        a = acc(recs)
        thesis = {2: 0.140, 4: 0.212, 8: 0.330, 16: 0.558}[k]
        match = "✅" if abs(a - thesis) < 0.005 else f"❌ thesis={thesis:.3f} data={a:.3f}"
        print(f"  保留{k}轮: {match}")
    else:
        print(f"  保留{k}轮: ⚠️ no data")

# ---- 表：归因分解 ----
print("\n[表5.3 归因分解] (96题配对，种子s7)")
# student s7
student = load("memory-curator/runs/student_eval_judged.jsonl")
teacher = load("memory-curator/runs/teacher_v3_eval_judged.jsonl")
bm25 = load("memory-curator/runs/bm25_direct_eval_judged.jsonl")

# 按s7的测试集切片
test_qids = set(r["qid"] for r in
                (json.loads(l) for l in open("memory-curator/runs/student_eval.jsonl", encoding="utf-8")))
student_96 = [r for r in student if r["qid"] in test_qids]
teacher_96 = [r for r in teacher if r["qid"] in test_qids]
bm25_96 = [r for r in bm25 if r["qid"] in test_qids]

# full 是500题的
print(f"  全量历史(500): data={acc(full):.3f} thesis=0.486")
print(f"  检索直投(96):  data={acc(bm25_96):.3f} thesis=0.719")
print(f"  策展器(96):     data={acc(student_96):.3f} thesis=0.750")

# ---- 表：种子保真 ----
print("\n[表5.4 跨种子蒸馏保真]")
for seed, (sfile, tfile) in {
    "s7": ("student_eval_judged", "teacher_v3_eval_judged"),
    "s8": ("student_s8_eval_judged", None),
    "s9": ("student_s9_eval_judged", None),
}.items():
    s_recs = load(f"memory-curator/runs/{sfile}.jsonl")
    s_qids = set(r["qid"] for r in s_recs)
    if tfile:
        t_recs = [r for r in load(f"memory-curator/runs/{tfile}.jsonl") if r["qid"] in s_qids]
    else:
        t_recs = [r for r in teacher if r["qid"] in s_qids]
    b_recs = [r for r in bm25 if r["qid"] in s_qids]
    print(f"  {seed}: student={acc(s_recs):.3f} teacher={acc(t_recs):.3f} "
          f"bm25={acc(b_recs):.3f} gap={acc(s_recs)-acc(t_recs):+.3f}")

# ---- 表：M迁移 ----
print("\n[表5.5 M迁移] (s7测试集96题)")
stm = load("memory-curator/runs/student_m_eval_judged.jsonl")
tm = load("memory-curator/runs/teacher_m_eval_judged.jsonl")
bmm = load("memory-curator/runs/bm25_direct_m_eval_judged.jsonl")
m_qids = set(r["qid"] for r in stm)
tm_96 = [r for r in tm if r["qid"] in m_qids]
bmm_96 = [r for r in bmm if r["qid"] in m_qids]
print(f"  策展器M: data={acc(stm):.3f} thesis=0.646")
print(f"  教师M:   data={acc(tm_96):.3f} thesis=0.656")
print(f"  检索M:   data={acc(bmm_96):.3f} thesis=0.667")
print(f"  [S对照] student={acc(student_96):.3f} teacher={acc(teacher_96):.3f} bm25={acc(bm25_96):.3f}")

print("\n" + "=" * 60)
print("附录表格审计")
print("=" * 60)

# A.2 分类型
SOURCES = {
    "全量历史": ("day1_preds_judged", "full"),
    "检索直投": ("bm25_direct_eval_judged", None),
    "学生策展器": ("student_eval_judged", None),
    "教师v3": ("teacher_v3_eval_judged", None),
    "金标直投": ("oracle_wrapped_eval_judged", None),
    "金标策展": ("teacher_goldonly_eval_judged", None),
}

print("\n[表A.2 分类型] 逐条件逐类型核对：")
for label, (fname, cond) in SOURCES.items():
    recs = load(f"memory-curator/runs/{fname}.jsonl", cond)
    types = collections.defaultdict(list)
    for r in recs:
        types[r["qtype"]].append(r["judge"])
    parts = []
    for t in ["multi-session", "temporal-reasoning", "knowledge-update",
              "single-session-user", "single-session-assistant", "single-session-preference"]:
        if t in types:
            parts.append(f"{t.split('-')[0][:5]}={sum(types[t])/len(types[t]):.3f}(n={len(types[t])})")
    print(f"  {label:12s} {' '.join(parts)}")
