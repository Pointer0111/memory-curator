"""MemLens 证据标注精度探针：answer_session_ids × has_answer × 图片目录 的交叉核对。

用法: python probe_evidence.py <dataset_32k.json>
"""
import collections
import json
import re
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
out = print

# ---------- 子类型分布 ----------
st = collections.Counter((d["question_type"], d["question_subtype"]) for d in data)
out("== question_type / question_subtype ==")
for (t, s), v in sorted(st.items(), key=lambda kv: (kv[0][0], -kv[1])):
    out(f"  {t:<26} {s:<24} {v:>4}  {v/len(data):.1%}")
nsub = collections.Counter(len({s for (t, s) in st if t == tt}) for tt in {t for t, _ in st})
out("  子类型总数:", len(st))

# ---------- 证据精确定义：answer_session_ids 内的 has_answer 轮 ----------
def evidence_turns(d):
    ans = set(d["answer_session_ids"])
    res = []
    for si, (sid, s) in enumerate(zip(d["haystack_session_ids"], d["haystack_sessions"])):
        if sid in ans:
            for ti, t in enumerate(s):
                if t.get("has_answer"):
                    res.append((si, ti, t))
    return res

agg = collections.defaultdict(collections.Counter)
for d in data:
    t = d["question_type"]
    ev = evidence_turns(d)
    imgs = [im["file"] for _, _, turn in ev for im in turn["images"]]
    n_in = len(ev)
    n_all = sum(1 for s in d["haystack_sessions"] for turn in s if turn.get("has_answer"))
    a = agg[t]
    a["n"] += 1
    a["n_ans_sess_not_in_haystack"] += sum(1 for x in d["answer_session_ids"] if x not in d["haystack_session_ids"])
    a["ans_sess_without_has_answer_turn"] += len(d["answer_session_ids"]) - len({si for si, _, _ in ev})
    a["ev_turns"] += n_in
    a["all_has_answer_turns"] += n_all
    a["ev_turns_with_img"] += sum(1 for _, _, turn in ev if turn["images"])
    a["q_with_img_evidence"] += any(turn["images"] for _, _, turn in ev)
    a["ev_img_needle"] += sum(1 for f in imgs if f.startswith("needle_images/"))
    a["ev_img_haystack"] += sum(1 for f in imgs if f.startswith("haystack_images/"))
    a["q_with_img_and_answer_not_in_text"] += int(
        any(turn["images"] for _, _, turn in ev)
        and not any(re.sub(r"[^a-z0-9]+", " ", d["answer"].lower()).strip() in re.sub(r"[^a-z0-9]+", " ", turn["content"].lower())
                    for _, _, turn in ev)
    )
    # 图片是否只出现在 has_answer 轮
    non_ev_imgs = sum(len(turn["images"]) for si, s in enumerate(d["haystack_sessions"]) for turn in s
                      if not (d["haystack_session_ids"][si] in set(d["answer_session_ids"]) and turn.get("has_answer")))
    a["non_evidence_imgs"] += non_ev_imgs

out("\n== 证据标注交叉核对（按题型）==")
for t, a in agg.items():
    n = a["n"]
    out(f"\n  [{t}] n={n}")
    out(f"    answer_session_ids 不在 haystack 中的次数: {a['ans_sess_not_in_haystack']}")
    out(f"    证据会话内没有 has_answer 轮的会话数: {a['ans_sess_without_has_answer_turn']}")
    out(f"    证据轮(has_answer ∧ 属于 answer_session): 共 {a['ev_turns']}，每题均值 {a['ev_turns']/n:.2f}")
    out(f"    全部 has_answer 轮(未按会话过滤): 共 {a['all_has_answer_turns']}，每题均值 {a['all_has_answer_turns']/n:.2f}"
        f"  → 不过滤会多出 {(a['all_has_answer_turns']-a['ev_turns'])/max(a['ev_turns'],1):.1f} 倍")
    out(f"    含图片的证据轮: {a['ev_turns_with_img']}；有图片证据的问题: {a['q_with_img_evidence']}/{n} = {a['q_with_img_evidence']/n:.1%}")
    out(f"    证据轮图片目录: needle_images={a['ev_img_needle']}  haystack_images={a['ev_img_haystack']}")
    out(f"    有图证据且答案不在证据文本中的问题: {a['q_with_img_and_answer_not_in_text']}/{n} = {a['q_with_img_and_answer_not_in_text']/n:.1%}")
    out(f"    非证据轮里的图片(干扰图): 共 {a['non_evidence_imgs']}，每题均值 {a['non_evidence_imgs']/n:.1f}")

tot_img_q = sum(a["q_with_img_evidence"] for t, a in agg.items() if t != "answer_refusal")
out(f"\n  合计「有图片证据」问题: {tot_img_q}/789 = {tot_img_q/789:.1%}（论文口径 80.4%）")

# ---------- 逐题打印 3 个样例的精确证据 ----------
out("\n== 精确证据样例 ==")
shown = 0
for d in data:
    if d["question_id"] not in ("q_4106e113", "q_ea6cbb9c", "q_02a2a7ab"):
        continue
    ev = evidence_turns(d)
    out(f"\n--- {d['question_id']} [{d['question_type']}/{d['question_subtype']}]  Q: {d['question'].replace(chr(10), ' ')[:150]}")
    out(f"    answer={d['answer']!r}  answer_session_ids={d['answer_session_ids']}")
    for si, ti, turn in ev:
        c = turn["content"]
        m = re.search(r"<image>", c)
        snippet = c if len(c) < 420 else c[:200] + " … " + c[-200:]
        out(f"    [sess {si} ({d['haystack_session_ids'][si]}) turn {ti} {turn['role']}] imgs={[im['file'] for im in turn['images']]}")
        out(f"        {snippet!r}")

# ---------- 干扰 has_answer 轮与本题证据的相似性（是否存在同主题干扰）----------
out("\n== 每题：answer_session 内 has_answer 轮数 vs 会话外 has_answer 轮数（前 12 题）==")
for d in data[:12]:
    ev = evidence_turns(d)
    n_out = sum(1 for si, s in enumerate(d["haystack_sessions"]) for turn in s
                if turn.get("has_answer") and d["haystack_session_ids"][si] not in set(d["answer_session_ids"]))
    out(f"  {d['question_id']} {d['question_type'][:14]:<14} sessions={len(d['haystack_sessions']):>2}  answer_sessions={len(d['answer_session_ids']):>2}"
        f"  evidence_turns={len(ev):>2}  distractor_has_answer_turns={n_out:>2}")
