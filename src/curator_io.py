"""curator IO 共享模块：候选输入构建 + prompt 模板（教师 v3 与学生 SFT 共用，防不一致）。
输入 = BM25 top-K 会话（保持时间顺序）+ 问题；输出 = 证据 payload。
"""

CANDIDATE_PROMPT = """You are a memory curator for a long-term conversational assistant.
Below are retrieved candidate sessions from the conversation history between a user and an assistant (chronological order), followed by a question.

Your job: produce an EVIDENCE PAYLOAD that a separate answering model (which sees ONLY your payload and the question) can use to answer correctly.

Rules:
- Output complete turns as verbatim excerpts, one per line, formatted as "User: ..." or "Assistant: ...".
- Keep exact wording of names, numbers, dates, and preferences. Never paraphrase specifics.
- Include every turn needed to answer; if the answer depends on neighboring context, include that context too.
- If a fact changed over time (preferences, plans, statuses, schedules), include BOTH the earlier statement AND the later statement, so the reader can identify the current value.
- You may prepend a session date like "[2023/05/20]" before its turns.
- Do NOT answer the question. Output ONLY the payload, no commentary.
- Prefer completeness over brevity: missing evidence cannot be recovered; extra related evidence is tolerable.

=== CANDIDATE SESSIONS ===
{candidates}
=== END OF CANDIDATES ===

Question: {question}

Evidence payload:"""


def format_session(sess, date):
    lines = [f"[{date}]"]
    for t in sess:
        role = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{role}: {t['content']}")
    return "\n".join(lines)


def build_candidates_text(s, cand_idx):
    """cand_idx = 会话索引列表（已按位置序）。"""
    parts = []
    for i in cand_idx:
        parts.append(format_session(s["haystack_sessions"][i], s["haystack_dates"][i]))
    return "\n\n".join(parts)


def build_input(s, cand_idx):
    return CANDIDATE_PROMPT.format(candidates=build_candidates_text(s, cand_idx),
                                   question=s["question"])
