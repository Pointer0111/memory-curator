"""路 A：两阶段教师定位——先选会话，再在选中会话内选轮
对比单阶段（recall 0.292）
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import load_api, render_turns, evidence_turns, call_api, PROMPT
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, eval_teacher_selection, answer_from_selection, qs

API_KEY, API_BASE = load_api()
JUDGE = "qwen3.5-plus"

STAGE1 = """You are a memory curator. Below is a list of conversation sessions (with dates and a short preview of the user's first message in each). A question follows.

Select the sessions most likely to contain information needed to answer the question. Be inclusive: if a session might contain relevant facts, include it.

Output ONLY a JSON list of session numbers, e.g. [2, 5, 7].

Sessions:
{sessions}

Question: {question}

JSON:"""

STAGE2 = """You are a memory curator. Below are the turns from selected conversation sessions (turns numbered [0], [1], ...). A question follows.

Select ALL turns whose text contains information needed to answer the question. Be inclusive — include every turn that carries a relevant fact, even if partially relevant. Then decide whether images are needed.

Output a JSON object with keys "evidence_turns" (list of turn indices), "need_images" (true/false), "reason" (short).

Turns:
{turns}

Question: {question}

JSON:"""


def two_stage_curate(q):
    # Stage 1: 选会话
    session_lines = []
    for si, (sid, session) in enumerate(zip(q["haystack_session_ids"], q["haystack_sessions"])):
        date = q["haystack_dates"][si]
        first_user = next((t["content"][:120].replace("<image>", "") for t in session if t["role"] == "user"), "")
        n_img = sum(len(t.get("images", [])) for t in session)
        session_lines.append(f"Session {si+1} ({date}, {len(session)} turns, {n_img} images): {first_user}")
    p1 = STAGE1.format(sessions="\n".join(session_lines), question=q["question"])
    o1 = call_api(p1, [], max_tokens=256)
    m = re.search(r"\[[\d,\s]*\]", o1)
    if not m:
        return None, None
    sel_sessions = [int(x) - 1 for x in re.findall(r"\d+", m.group())]
    sel_sessions = [s for s in sel_sessions if 0 <= s < len(q["haystack_sessions"])]

    # Stage 2: 选中会话内选轮（用全局编号以便与 gold 对齐）
    _, flat = number_turns(q)
    turn_lines = [f"[{i}] {t['role'].capitalize()}: {t['content'].replace('<image>', '')[:300]}"
                  + (f" [has {len(t.get('images', []))} image(s)]" if t.get("images") else "")
                  for i, si, t in flat if si in sel_sessions]
    if not turn_lines:
        return [], False
    p2 = STAGE2.format(turns="\n".join(turn_lines)[:40000], question=q["question"])
    o2 = call_api(p2, [], max_tokens=1024)
    m = re.search(r"\{[^{}]*\}", o2, re.S)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group())
        return obj.get("evidence_turns", []), bool(obj.get("need_images"))
    except Exception:
        return None, None


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    results = []
    t0 = time.time()

    def work(q):
        sel, need_img = two_stage_curate(q)
        if sel is None:
            return {"qid": q["question_id"], "qtype": q["question_type"], "score": 0,
                    "recall": 0, "precision": 0, "img_correct": False, "parse_fail": True}
        rec, prec, img_ok, _ = eval_teacher_selection(q, sel, need_img)
        pred, score, n_img, n_char = answer_from_selection(q, sel, need_img)
        return {"qid": q["question_id"], "qtype": q["question_type"], "score": score,
                "recall": rec, "precision": prec, "img_correct": img_ok,
                "need_img": need_img, "n_sel": len(sel), "n_img": n_img, "parse_fail": False}

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs[:n]):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[{len(results)}/{n}] acc={sum(x['score'] for x in results)/len(results):.3f} "
                      f"recall={sum(x['recall'] for x in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)

    R = [r for r in results if not r["parse_fail"]]
    print(f"\n=== 两阶段教师 (n={len(results)}, ok={len(R)}) ===")
    print(f"准确率 {sum(r['score'] for r in R)/len(R):.3f} | 召回 {sum(r['recall'] for r in R)/len(R):.3f} | "
          f"精确 {sum(r['precision'] for r in R)/len(R):.3f} | 视觉判断 {sum(r['img_correct'] for r in R)/len(R):.3f}")
    print(f"平均选中 {sum(r['n_sel'] for r in R)/len(R):.1f} 轮")
    for t in sorted(set(r["qtype"] for r in R)):
        rs = [r for r in R if r["qtype"] == t]
        print(f"  {t:25s} acc={sum(r['score'] for r in rs)/len(rs):.3f} recall={sum(r['recall'] for r in rs)/len(rs):.3f}")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/memlens/teacher_2stage_n{n}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TWO_STAGE_DONE")


if __name__ == "__main__":
    main()
