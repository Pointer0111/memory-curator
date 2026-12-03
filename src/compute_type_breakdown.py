"""从判分文件计算各条件的分类型命中率，用于附录A.2表"""
import collections
import json


def load_judged(path):
    return [r for r in (json.loads(l) for l in open(path, encoding="utf-8"))
            if r["judge"] >= 0]


def by_type(recs):
    types = collections.defaultdict(list)
    for r in recs:
        types[r["qtype"]].append(r["judge"])
    return {t: sum(v) / len(v) for t, v in types.items()}, {t: len(v) for t, v in types.items()}


# 各条件（全部 n=500 或 n=96）
SOURCES = {
    "全量历史": ("day1_preds_judged", "full"),
    "检索直投": ("bm25_direct_eval_judged", None),
    "学生策展器": ("student_eval_judged", None),
    "教师v3": ("teacher_v3_eval_judged", None),
    "金标直投": ("oracle_wrapped_eval_judged", None),
    "金标策展": ("teacher_goldonly_eval_judged", None),
}

print(f"{'条件':12s} {'多会话':>7s} {'时序':>7s} {'知识更新':>7s} {'单用户':>7s} {'单助手':>7s} {'偏好':>7s} {'n':>5s}")
for label, (fname, cond_filter) in SOURCES.items():
    recs = load_judged(f"memory-curator/runs/{fname}.jsonl")
    if cond_filter:
        recs = [r for r in recs if r.get("cond") == cond_filter]
    accs, ns = by_type(recs)
    total_n = sum(ns.values())
    row = f"{label:12s}"
    for t in ["multi-session", "temporal-reasoning", "knowledge-update",
              "single-session-user", "single-session-assistant", "single-session-preference"]:
        if t in accs:
            row += f" {accs[t]:7.3f}"
        else:
            row += f"       ---"
    row += f" {total_n:5d}"
    print(row)
    if total_n < 500:
        # 列出各类型的 n
        detail = ", ".join(f"{t.split('-')[0]}={n}" for t, n in sorted(ns.items()))
        print(f"  (n: {detail})")
