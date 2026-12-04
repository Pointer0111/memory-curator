"""MemLens dataset_32k.json 结构探针（只读分析，不改数据）。

用法: python analyze_32k.py <dataset_32k.json>
"""
import collections
import json
import re
import statistics
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
out = print

out("n_records", len(data))
allkeys = collections.Counter()
for d in data:
    allkeys.update(d.keys())
out("top_level_keys(coverage)", dict(allkeys))
turnkeys = collections.Counter()
imgkeys = collections.Counter()
hav = collections.Counter()
for d in data:
    for s in d["haystack_sessions"]:
        for t in s:
            turnkeys.update(t.keys())
            hav[repr(t.get("has_answer"))] += 1
            for im in t.get("images", []):
                imgkeys.update(im.keys())
out("turn_keys", dict(turnkeys))
out("has_answer_value_dist", dict(hav))
out("image_ref_keys", dict(imgkeys))
out("question_id_unique", len({d["question_id"] for d in data}))

tc = collections.Counter(d["question_type"] for d in data)
out("\n== question_type ==")
for k, v in tc.most_common():
    out(f"  {k:<26} {v:>4}  {v/len(data):.1%}")

# ---------- 答案形态 ----------
def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()

choice_re = re.fullmatch
def is_choice_label(a):
    return re.fullmatch(r"\(?[A-Fa-f][\.\)]?", a.strip()) is not None

def q_has_options(q):
    # 题干里是否列出 A./B./C./D. 选项，或出现 multiple-choice 措辞
    letters = set(re.findall(r"(?m)^\s*\(?([A-D])[\.\)]\s+\S", q))
    if len(letters) >= 3:
        return "lettered_options"
    if re.search(r"\b(options?|choices?)\s*[:：(]", q, re.I) and re.search(r"\bA\b.*\bB\b", q, re.S):
        return "options_kw"
    if re.search(r"which of the following|multiple[- ]choice|choose (the )?(one|best|correct)", q, re.I):
        return "mcq_wording"
    return ""

ans_shape = collections.Counter()
shape_by_type = collections.defaultdict(collections.Counter)
choice_examples = []
yn_examples = []
for d in data:
    a = d["answer"].strip()
    if is_choice_label(a):
        shape = "choice_letter"
        if len(choice_examples) < 12:
            choice_examples.append((d["question_id"], d["question_type"], d["question"][-260:], a))
    elif a.lower() in ("yes", "no"):
        shape = "yes_no"
        if len(yn_examples) < 6:
            yn_examples.append((d["question_id"], d["question_type"], d["question"], a))
    elif "insufficient" in a.lower():
        shape = "insufficient_information"
    else:
        shape = "free_form"
    kind = q_has_options(d["question"])
    if shape == "free_form" and kind:
        shape = "free_form+question_lists_options:" + kind
    ans_shape[shape] += 1
    shape_by_type[d["question_type"]][shape] += 1

out("\n== 答案形态 ==")
for k, v in ans_shape.most_common():
    out(f"  {k:<45} {v:>4}  {v/len(data):.1%}")
out("== 按题型 x 答案形态 ==")
for t, c in shape_by_type.items():
    out(f"  {t}: {dict(c)}")
out("\n-- choice_letter 样例 --")
for e in choice_examples:
    out("  ", e)
out("-- yes/no 样例 --")
for e in yn_examples:
    out("  ", e)

alen = [len(d["answer"]) for d in data]
out(f"\nanswer 字符数: median={statistics.median(alen)} mean={statistics.mean(alen):.1f} max={max(alen)}")
out("answer 词数分布:", dict(collections.Counter(min(len(d['answer'].split()), 6) for d in data)))

# ---------- 历史/轨迹结构 ----------
def imgs_of(d):
    return [im for s in d["haystack_sessions"] for t in s for im in t.get("images", [])]

per = collections.defaultdict(list)
for d in data:
    sessions = d["haystack_sessions"]
    ans_ids = set(d["answer_session_ids"])
    sid = d["haystack_session_ids"]
    n_turns = sum(len(s) for s in sessions)
    imgs = imgs_of(d)
    needle = sum(1 for im in imgs if im["file"].startswith("needle_images/"))
    hay = sum(1 for im in imgs if im["file"].startswith("haystack_images/"))
    ha_in, ha_out, ha_img, ha_tok = 0, 0, 0, 0
    ev_imgs = []
    for si, s in enumerate(sessions):
        in_ans = sid[si] in ans_ids
        for t in s:
            if t.get("has_answer"):
                if in_ans:
                    ha_in += 1
                else:
                    ha_out += 1
                if t.get("images"):
                    ha_img += 1
                    ev_imgs.extend(t["images"])
                if "<image>" in t.get("content", ""):
                    ha_tok += 1
    chars = sum(len(t.get("content", "")) for s in sessions for t in s)
    per[d["question_type"]].append(dict(
        n_sess=len(sessions), n_turns=n_turns, turns_per_sess=n_turns / max(len(sessions), 1),
        n_img=len(imgs), needle=needle, hay=hay,
        n_ans_sess=len(ans_ids), ha_in=ha_in, ha_out=ha_out, ha_img=ha_img, ev_imgs=len(ev_imgs),
        chars=chars,
    ))

def q(v, p):
    v = sorted(v)
    return v[int(round((len(v) - 1) * p))]

out("\n== 历史结构（32K 档；按题型：中位数 [p10,p90]）==")
for t in ["information_extraction", "multi_session_reasoning", "temporal_reasoning", "knowledge_update", "answer_refusal"]:
    rows = per[t]
    def col(k):
        return [r[k] for r in rows]
    out(f"\n  [{t}] n={len(rows)}")
    for k in ["n_sess", "n_turns", "turns_per_sess", "n_img", "needle", "n_ans_sess", "ha_in", "ha_img", "ev_imgs", "chars"]:
        c = col(k)
        out(f"    {k:<14} median={statistics.median(c):>9.1f}  p10={q(c,.1):>9.1f}  p90={q(c,.9):>9.1f}  min={min(c):>8.1f} max={max(c):>9.1f}")
    out(f"    has_answer_turns_outside_answer_sessions: total={sum(col('ha_out'))}  questions_with_any={sum(1 for v in col('ha_out') if v)}")
    out(f"    questions_with_0_has_answer_turn={sum(1 for v in col('ha_in') if v == 0)}  with_0_answer_sessions={sum(1 for v in col('n_ans_sess') if v == 0)}")
    out(f"    evidence_has_image (>=1 has_answer turn with image): {sum(1 for v in col('ha_img') if v)}/{len(rows)} = {sum(1 for v in col('ha_img') if v)/len(rows):.1%}")

# ---------- 证据文本捷径：答案是否直接出现在 has_answer 轮文本里 ----------
def simple_norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

shortcut = collections.Counter()
for d in data:
    if d["question_type"] == "answer_refusal":
        continue
    a = simple_norm(d["answer"])
    texts = [t["content"] for s in d["haystack_sessions"] for t in s if t.get("has_answer")]
    hit = any(a and a in simple_norm(x) for x in texts)
    shortcut[(d["question_type"], hit)] += 1
out("\n== 参考答案(规范化后)是否为某个 has_answer 轮【文本】的子串 ==")
for t in ["information_extraction", "multi_session_reasoning", "temporal_reasoning", "knowledge_update"]:
    y, n = shortcut[(t, True)], shortcut[(t, False)]
    out(f"  {t:<26} yes={y:>3} no={n:>3}  ({y/(y+n):.0%} 文本直出)")

# ---------- AR / KU 专项 ----------
ar = [d for d in data if d["question_type"] == "answer_refusal"]
out("\n== answer_refusal ==")
out("  answer 取值:", dict(collections.Counter(d["answer"] for d in ar).most_common(5)))
out("  n_answer_session_ids 分布:", dict(collections.Counter(len(d["answer_session_ids"]) for d in ar)))
out("  has_answer 轮数分布:", dict(collections.Counter(sum(1 for s in d["haystack_sessions"] for t in s if t.get("has_answer")) for d in ar)))
ku = [d for d in data if d["question_type"] == "knowledge_update"]
out("== knowledge_update ==")
out("  含 old_answer 字段:", sum(1 for d in ku if d.get("old_answer")), "/", len(ku))
out("  含 question_subtype 字段:", sum(1 for d in data if "question_subtype" in d), "/", len(data))

# ---------- 会话共享 / 日期顺序 ----------
sess_use = collections.Counter()
for d in data:
    for sid in d["haystack_session_ids"]:
        sess_use[sid] += 1
out("\n== 会话复用 ==")
out("  distinct session ids:", len(sess_use), " 使用次数分布:", dict(collections.Counter(min(v, 10) for v in sess_use.values())))
shuffled = sum(1 for d in data if d["haystack_dates"] != sorted(d["haystack_dates"]))
out("  haystack_dates 非时间升序的问题数:", shuffled, "/", len(data))
pos = []
for d in data:
    if d["question_type"] == "answer_refusal":
        continue
    idx = [i for i, sid in enumerate(d["haystack_session_ids"]) if sid in set(d["answer_session_ids"])]
    pos.append((min(idx) + 0.5) / len(d["haystack_sessions"]))
out(f"  证据会话相对位置(首证据): median={statistics.median(pos):.2f} p10={q(pos,.1):.2f} p90={q(pos,.9):.2f}")

# ---------- 每题型样例 ----------
out("\n== 每题型 1 个真实样例（截断）==")
seen = set()
for d in data:
    t = d["question_type"]
    if t in seen:
        continue
    seen.add(t)
    out(f"\n--- {t} | {d['question_id']} | {d['question_date']}")
    out("  question:", d["question"].replace("\n", " ")[:400])
    out("  answer  :", d["answer"])
    out("  answer_session_ids:", d["answer_session_ids"], " / n_sessions:", len(d["haystack_sessions"]))
    for si, s in enumerate(d["haystack_sessions"]):
        for ti, turn in enumerate(s):
            if turn.get("has_answer"):
                out(f"  [sess {si} turn {ti} role={turn['role']} images={[im['file'] for im in turn['images']]}] {turn['content'][:260]!r}")
    if t == "answer_refusal":
        out("  (AR 无 has_answer 轮) 首轮:", d["haystack_sessions"][0][0]["content"][:200])
