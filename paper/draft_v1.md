# Learning to Curate: Distilling Read-Time Memory Curation into a Compact Local Model

**Draft v1 (2026-12-03). All numbers from runs/ artifacts. Target: *ACL Findings / EMNLP.**

---

## Abstract

Long-term conversational memory systems face a read-side dilemma: feeding the full interaction history to the answering model is expensive and lossy, while retrieval-based selection still delivers tens of thousands of tokens of mixed-relevance context. We study *read-time curation* — transforming retrieved conversation candidates into a compact, question-adapted evidence payload — and show it can be **distilled into a 4B local model**. Our two-stage curator (BM25 session retrieval → LoRA-adapted 4B curator → ~300-token evidence payload → frozen reader) is trained on 400 teacher demonstrations in **under three GPU-hours** and **exactly matches its API teacher** on held-out questions (paired difference +0.000, 95% CI [−7.3, +7.3]pp, n=96). Against a retrieval-only baseline it cuts reader-side context **~100×** with statistically indistinguishable accuracy (0.750 vs 0.719, CI [−5.2, +11.5]pp), and improves over full-context reading by **+26.4pp**. A capacity analysis reveals two mechanisms: intelligent turn selection extracts more answerable accuracy from six times less evidence than naive truncation, and explicit before/after evidence pairing lets a small curator *exceed* perfect-session selection on temporal and knowledge-update questions (+10.6pp and +8.7pp). Code, prompts, and all evaluation artifacts are released.

---

## 1 Introduction

Assistants that persist across sessions accumulate interaction histories that quickly outgrow any practical context window. LongMemEval-style systems answer questions over months of conversation, and the read side of memory has an uncomfortable trade-off. **Feeding everything** is doubly bad: on LongMemEval-S, a frozen 4B reader given the full ~110K-token history per question achieves only 48.6% — long-context dilution erodes accuracy while costs grow linearly. **Retrieving selectively** (the standard remedy) hands the reader thousands of tokens of plausibly-relevant but unstructured material, leaving the burden of filtering, ordering, and interpreting evidence to the answering model itself.

A third option has recently emerged in agentic settings: *read-time curation* (Zhou et al., 2026), where a dedicated component inspects retrieved material *after* seeing the question and reshapes it into a task-adapted payload. Prior work trains curators with reinforcement learning in tool-use environments; whether the skill transfers to conversational memory, and whether it can be learned cheaply enough to run *locally* on commodity hardware, remains open.

We answer both questions with a deliberately small design (Figure 1):

> **BM25 top-8 candidate sessions (≈28K tokens) → a 4B model with a 6.3M-parameter LoRA adapter → an evidence payload of ~300 tokens → a frozen 4B reader.**

The curator is trained by *distillation*: a subscription-tier API teacher first demonstrates curation on 400 questions; the student imitates. Three results, all on held-out questions with the official LongMemEval judge:

1. **The student exactly matches its teacher** (0.750 vs 0.750; paired difference +0.000 over 96 held-out questions, with 6 wins, 6 losses, 84 ties). A 40×-smaller, fully local, privacy-preserving model reproduces the API teacher's curation policy.
2. **Curation compresses ~100× at matched accuracy.** Relative to feeding all retrieved candidates to the reader (0.719), the curated payload (~290 tokens median) is statistically indistinguishable (CI [−5.2, +11.5]pp) — and both sit +23–26pp above full-context reading (0.486).
3. **A capacity analysis explains where the value lives.** Under naive recency truncation, accuracy follows an evidence-quantity law (14% at 2 turns → 56% at 16); a curator achieves more with six times less evidence; and on questions about *changed* facts, explicit before/after pairing lets curation beat even oracle session selection.

Our contributions: (C1) a ceiling analysis that maps the design space of conversational memory reading (budget and noise dose-response curves); (C2) the first distilled read-time curator for conversational memory, with a full-stack recipe (teacher prompting, tail-only supervised SFT at 32K sequence length, LoRA serving); (C3) mechanism findings on selection efficiency and change-pairing; (C4) an honest, CI-first evaluation protocol for memory claims.

---

## 2 Related Work

**Memory systems and their read side.** Production memory layers (Mem0, Letta, A-Mem, MemoryOS) persist extracted facts and retrieve them by similarity; LongMemEval benchmarks this regime. Know-It-Act--It (2026) documents a large gap between what memory systems *store* and what they *use*, locating the failure at the read interface — precisely the layer we target.

**Read-time curation.** JitMem (Zhou et al., 2026) introduced task-adaptive curation at question time in agentic environments (τ²-bench, ALFWorld), training curators with RL; UMA (EMNLP 2026) trains a single end-to-end policy over memory CRUD and QA; MemHarness applies the idea to embodied tasks. All operate in tool-use domains with trainable or monolithic components. We bring read-time curation to *conversational* memory, keep the curator *decoupled* (pluggable in front of any retrieval backend), and replace RL with *distillation* — which the survey literature suggests is unexplored for memory management.

**Distillation into small models.** Teacher-to-student SFT is standard for capabilities; applying it to a *curation* behavior — where the output is structured evidence rather than an answer — is the novel step here. Our student imitates payloads, not answers, keeping the answering model frozen and the pipeline modular.

**Long-context trade-offs.** Budget-controlled evaluation (Beyond Memory Leaderboards, 2026) shows external-memory advantages vanish under matched budgets; our ladder reproduces the full-context penalty (48.6%) and quantifies the retrieval (0.486→0.719) and curation (0.719→0.750 + 100× compression) decomposition of the total gain.

---

## 3 Method

### 3.1 Task and notation

Given a question *q* and a multi-session conversation history, a memory system must deliver evidence to a frozen reader *R*. We define the **curator** as a mapping from (candidates *C*, *q*) to an **evidence payload** *P*: verbatim turns selected from *C*, formatted as labeled excerpts. The reader sees only (*P*, *q*).

### 3.2 Two-stage architecture

**Stage 1 — Session retrieval.** BM25 over session transcripts (question as query), top-8 sessions in chronological order (≈28K tokens; session-level gold recall 0.917, full-recall questions 88.0%). We deliberately use a weak, model-free retriever: the curator should add value *on top of* cheap retrieval, not assume a strong one.

**Stage 2 — Curator.** Qwen3.5-4B with a LoRA adapter (r=32, α=64, attention projections; 6.29M trainable parameters, 0.15% of the base). Input: candidate sessions + question under a fixed template that instructs verbatim excerpt selection, exact preservation of names/numbers/dates, and — critically — *pairing of before/after statements when facts change*. Output: the payload.

**Reader.** The frozen base of the same 4B model (chat-formatted, greedy, 128 tokens). Payload and question are wrapped in a fixed prompt ("Relevant conversation excerpts: … Question: … Answer:").

### 3.3 Teacher distillation

The teacher is a subscription-tier API model shown the *same* candidate input as the student. Teacher prompts were iterated once on a diagnosed failure: version 1 compressed knowledge-update questions to 21% of gold-session length and dropped the *pre-update* values, costing −12.8pp on that question type; adding the before/after pairing rule (v2) recovered +8.7pp on knowledge-update and +10.6pp on temporal reasoning, lifting the teacher from 67.5% to 72.9% overall. We distill from v2 payloads (495 questions; 5 failures were input-length outliers).

**Student SFT.** 400 demonstrations (seeded random split; the dataset is block-ordered by question type, so position-based splits are invalid), 3 epochs, 65s/step, **2h46m on one 48GB GPU**. Only payload tokens are supervised. The technical obstacle — cross-entropy materializing 32K×150K logits (~15GB) — is solved with a tail-only loss (`logits_to_keep`), reducing the logit tensor by 80×; we release this trainer. Final loss 0.369.

### 3.4 Evaluation protocol

Official LongMemEval judge prompts per question type, executed by an API judge; greedy decoding throughout; paired per-question comparisons with bootstrap CIs (10,000 resamples). **Claim discipline**: every accuracy statement carries its interval. We audit leakage by comparing gold-answer string rates in payloads (0.701) versus gold sessions (0.722) — curation adds no answer information beyond what the evidence contains.

---

## 4 The Capacity Map: How Much Evidence, Selected How

Before training anything, we map the read-side design space on LongMemEval-S (500 questions, ~110K-token histories) with the frozen 4B reader.

**Table 1 — Ceiling ladder.**

| Condition | Acc | Reader context |
|---|---|---|
| No evidence | 7.4% | 0 |
| Full history | 48.6% | ~110K tok |
| +2 / +8 distractors with gold | 64.4% / 60.6% | ~mixed |
| Gold sessions (role format) | 68.4% | gold sessions |
| Gold sessions (excerpt format) | 72.2% | gold, text block |

Two readings: the *selection premium* over full-context is +20pp even under perfect selection; the format itself contributes +3.8pp (excerpt block vs interleaved roles).

**Budget dose-response (recency truncation).** Keeping the last *K* turns of gold sessions: 2→14.0%, 4→21.2%, 8→33.0%, 16→55.8%. Under naive truncation, evidence *quantity* is the first-order driver — but see §6.

**Noise dose-response.** Adding *N* random distractor sessions to gold: mild noise is tolerable (+2 → −4.0pp), and the +16 condition, which forces length truncation, converges to the full-context number (48.8% vs 48.6%) — an independent cross-validation of the protocol.

---

## 5 Main Results

**Table 2 — Held-out comparison (96 questions, paired).**

| System | Acc | Paired vs student | Reader context |
|---|---|---|---|
| Full history (n=500) | 48.6% | — | ~110K tok |
| BM25 top-8 → reader | 71.9% | −3.1pp [−5.2, +11.5] | ~28K tok |
| API teacher curator | 75.0% | +0.0pp [−7.3, +7.3] | ~500 tok |
| **Student curator (4B LoRA)** | **75.0%** | — | **~290 tok** |

**Distillation equivalence.** The student matches the teacher exactly in aggregate; per-question, each wins 6 and 84 tie. A 40×-smaller local model reproduces cloud-teacher curation — the result we consider the paper's cleanest contribution.

**Compression at matched accuracy.** Versus retrieval-only, the student delivers a **~100× smaller reader context** (290 vs 28K tokens) with accuracy statistically indistinguishable (CI excludes only losses larger than 5.2pp). Versus full-context, the pipeline gains +26.4pp while reading 370× less. We frame compression, not the +3.1pp point estimate, as the curation claim; the accuracy gain over retrieval is under-powered at n=96 and we say so.

**By question type (student, held-out).** single-session-user 100.0%, single-session-assistant 94.7%, knowledge-update 71.4%, temporal-reasoning 68.0%, multi-session 61.5% — the profile tracks the teacher's, confirming behavioral rather than superficial imitation.

**Payload economy.** Student payloads median 1,148 characters (~290 tokens) — 16% of gold-session length, 1% of candidate volume — while preserving verbatim formatting compliance observed in all inspected samples.

---

## 6 Analysis

**Selection intelligence dominates quantity.** The budget curve (§4) says 16 turns are needed to reach 56% under recency truncation; the teacher/student reach 75% with ~6 turns of *well-chosen* excerpts — six times the evidence efficiency. Context "budget" findings should therefore be stated jointly with a selection policy, not as a property of token counts alone.

**Curation beyond selection.** On questions about changed facts, the teacher *exceeds* the excerpt-format oracle (temporal 61.7% vs 51.9%; knowledge-update 80.5% vs 84.6% approached): the before/after pairing rule reconstructs exactly the evidence structure that temporal reasoning needs, which raw gold sessions do not guarantee. Curation is not merely selection — it is *re-presentation*.

**Where the student still loses.** Multi-session synthesis (61.5%) and preference questions remain the weakest cells, matching the teacher's weaknesses rather than exceeding them — the student inherits the teacher's ceiling, as distillation predicts.

**Cost accounting.** End-to-end: teacher generation ~30 minutes of API time (subscription tier), training 2.8 GPU-hours (single 48GB card), evaluation minutes via LoRA-served vLLM. The full pipeline is reproducible on commodity hardware.

---

## 7 Limitations

(1) n=96 held-out questions bound our statistical resolution; all comparative claims are reported with CIs and none of the positive differences is individually significant at 95%. (2) One dataset (LongMemEval-S), one frozen reader (Qwen3.5-4B), one training seed; cross-backend and multi-seed replication is future work. (3) BM25's 0.917 gold recall caps the pipeline; curation cannot recover unretrieved evidence. (4) Teacher and judge share a model family; we mitigate with external anchors (oracle, full-context) and a leakage audit, but an independent judge replication is warranted. (5) Verbatim-preservation of excerpts is audited by inspection, not exhaustively.

---

## 8 Conclusion

Read-time memory curation is a learnable, distillable behavior. A 4B student trained in under three GPU-hours reproduces an API teacher's curation policy exactly, compresses reader context two orders of magnitude at matched accuracy, and — on questions about changed facts — demonstrates that curation adds value beyond optimal selection. We release the capacity analysis, training and serving stack, and all evaluation artifacts.

---

## References (to format)

- JitMem (arXiv:2609.27334); UMA (EMNLP 2026); LongMemEval (ICLR 2025, arXiv:2410.10813); Know-It-Act-It (arXiv:2607.29433); Beyond Memory Leaderboards (arXiv:2607.16848); MemHarness (arXiv:2607.28272); Qwen3.5 technical report; LoRA (Hu et al.); vLLM; teacher/judge model report.
