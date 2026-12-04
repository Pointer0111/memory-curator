# MemLens 调研报告（2026-12-04，子代理 memlens-recon）

> 全部数字来自：arXiv 2605.14906v1 原文（本地 HTML）、GitHub README 与评测源码、HF 数据集 `dataset_32k.json`（789 条全量实测）。
> 本地产物：`data/memlens/`（32K 档 JSON + 图片包 + 已解压图片）、`refs/memlens/`（论文 HTML/TXT、探针脚本与输出）。

## 0. 结论

**适合"对话记忆策展器"研究，且证据标注齐全（可做 oracle），明显优于 LME-V2。**
MemLens 是多会话"用户—助手"图文对话记忆（不是 agent 轨迹），带会话级 + 轮级证据标注，图片级黄金证据可由证据轮直接导出。需要剔除约 28% 不适合的题（拒答题、A/B 二选一、Yes/No），并单独复核"知识更新"题的视觉必要性。

## 1. 数据获取

- 代码（MIT）：https://github.com/xrenaf/MEMLENS
- 数据（CC-BY-4.0，仅评测、无训练划分）：https://huggingface.co/datasets/xiyuRenBill/MEMLENS
- 图片：**有 tar 包** `release_images.tar.gz`（225,061,390 B ≈ 225 MB），解压得 `release_images/needle_images/`（3,251 张）+ `release_images/haystack_images/`（1,444 张），共 4,695 张（jpg 4183 / png 386 / jpeg 125 / webp 1）。

| 文件 | 大小 | 说明 |
|---|---|---|
| `dataset_32k.json` | 98 MB | 789 题，32K 档 |
| `dataset_64k.json` | 191 MB | 同 789 题，更长干扰历史 |
| `dataset_128k.json` | 369 MB | 同上 |
| `dataset_256k.json` | 732 MB | 同上 |
| `agent_subset_195.json` | 5.6 KB | 仅索引：记忆 agent 评测用的 195 个 question_id |
| `release_images.tar.gz` | 225 MB | 全部图片（四档共用） |
| `dataset_*.parquet` | 共 736 MB | JSON 的等价副本，**不必下** |

- 最小集（32K 档 + 图片）≈ **323 MB**；四档 JSON + 图片 ≈ 1.6 GB；整个仓库 ≈ 2.35 GB。
- 本机直连 huggingface.co 实测：98 MB JSON 用时 9.5 s，225 MB 图片包用时 62 s。

```bash
export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像按需
hf download xiyuRenBill/MEMLENS \
  --include "dataset_32k.json" "agent_subset_195.json" "release_images.tar.gz" \
  --local-dir data/memlens
tar -xzf data/memlens/release_images.tar.gz -C data/memlens
```

已核对：32K 档引用的 4,090 个不同图片文件在本地**全部存在**（缺失 0）；每轮 `<image>` 占位符数与图片数完全一致（不一致 0 轮）。
用 JSON 而非 parquet：parquet 的 viewer 特征里没有 `question_subtype`，JSON 里有（789/789）。

## 2. 数据格式（真实字段）

顶层字段（789 条全覆盖）：`question_id`、`question_type`、`question_subtype`、`question`、`answer`、`question_date`、`haystack_dates`、`haystack_session_ids`、`haystack_sessions`、`answer_session_ids`。
**没有** `old_answer` 字段（知识更新题的旧值未随数据发布）。

```jsonc
// q_ea6cbb9c（已删减，字段名与取值均为真实值）
{
  "question_id": "q_ea6cbb9c",
  "question_type": "information_extraction",
  "question_subtype": "previnfo",
  "question": "Where on the sign is the photo of the mountains located? Answer with a short phrase only, no explanation.",
  "answer": "In the bottom right corner",
  "question_date": "2024/05/31 (Fri) 01:51",
  "haystack_dates": ["2024/05/06 (Mon) 17:17", "..."],            // 每个会话的日期
  "haystack_session_ids": ["sess_...", "..."],                     // 本题 10 个会话
  "haystack_sessions": [
    [ // 一个会话 = 轮次列表
      {"role": "user", "content": "What is ...?", "images": []},
      {"role": "assistant", "content": "That is ...", "images": []},
      {"role": "user",
       "content": "Yeah, that breakdown ... I'm at a trailhead ... mind helping me read this kiosk map? <image> From the layout alone, ...",
       "images": [{"file": "haystack_images/9d751ed364d5.jpg",
                   "image_url": "https://...",
                   "blip_caption": "a photo of a map of a trail"}]},
      // ...
    ],
    // ... 共 10 个会话
  ],
  "answer_session_ids": ["sess_8308ec3c"]                         // 证据会话
}
```

- 轮字段：`role`（user/assistant）、`content`（图片用 `<image>` 内联占位）、`images`（`file`/`image_url`/`blip_caption`）、`has_answer`（仅证据轮出现且为 true，其余缺失/None）。
- **历史组织方式 = 多会话对话**（会话 → 轮 → 内联图片），不是轨迹。评测时 `data.py` 拼成 `=== Session i (Date: ...) ===` + `[User]:` / `[Assistant]:`。
- 32K 档实测（789 题）：每题中位 **12 个会话**（10–19）、约 **118 轮**（每会话约 9.5 轮）、中位 **13 张图**、约 11 万字符。论文 Table 2 口径为 14 → 93 个会话/题、20 → 138 张图/题（32K → 256K），与发布数据略有出入。
- 对话为合成数据：GPT-5.1 扮用户、Gemini-3-Pro 扮助手，英文；填充会话来自 ShareGPT/UltraChat。
- 同一会话被多题复用（5,998 个不同会话 id 服务于约 9,400 个会话位）。

## 3. 证据标注（核心）

| 粒度 | 标注 | 结论 |
|---|---|---|
| 会话级 | `answer_session_ids` | ✅ 有，且总是 `haystack_session_ids` 的子集 |
| 轮级 | `has_answer: true` | ✅ 有，但**必须与 `answer_session_ids` 求交**（见下方坑） |
| 图片级 | 无独立字段 | ✅ 可导出：证据轮上挂的图片即黄金证据图（带图证据轮基本 1 轮 1 图） |

**本题证据 = `has_answer == true` 且所在会话 ∈ `answer_session_ids` 的轮次。**
全库 `has_answer` 轮共 5,851 个，其中真正的本题证据轮只有 **2,145** 个（IE 246 / MSR 801 / TR 634 / KU 464）——恰好等于论文的"2,145 evidence sessions"。其余 3,706 个是**别的题的"针"**，在本题里是干扰项；不按会话过滤，IE 会多出 6.5 倍假证据（TR 1.6 倍、KU 1.2 倍、MSR 0.7 倍）。

每题证据量（32K 档）：

| 题型 | 证据会话数 | 证据轮数（均值） | 有图片证据的题 | 证据轮图片目录 |
|---|---|---|---|---|
| 信息抽取 IE | 恒为 1 | 1.00 | 246/246 | needle 120 + haystack 129 |
| 多会话推理 MSR | 中位 6（3–8） | 5.60 | 79/143（55%） | 全部 needle |
| 时序推理 TR | 中位 4（1–8） | 3.27 | 194/194 | 全部 needle |
| 知识更新 KU | 恒为 4 | 4.00 | 115/116 | 全部 needle |
| 拒答 AR | 0 | 0 | 0/90 | — |

- 合计"有图片证据"的题 **634/789 = 80.4%**，与论文口径完全一致。
- ⚠️ 不能用 `needle_images/` 目录名判断证据：IE 的证据图有一半在 `haystack_images/` 里。

**视觉必要性**（论文 §3.4，Table 3，n=634，只给证据不给干扰历史）：GPT-5.4 93.13%、Gemini-3.1-Pro 89.42%；去掉证据图后 1.74% / 1.89%。
我在发布数据上的复核（参考答案是否原样出现在本题证据轮的**文本**里，已剔除选择题与 Yes/No）：

| 题型 | 自由作答题数 | 答案出现在证据轮文本中 |
|---|---|---|
| IE | 245 | 4（2%） |
| MSR | 106 | 11（10%） |
| TR | 103 | 0（0%） |
| KU | 116 | **114（98%）** |

即 IE/MSR/TR 的视觉必要性在发布数据上成立；**KU 不成立**——对话文本直接点名答案（例：问题"现在离不开的主食"→ 答案 `brioche`，证据轮原文"Here's a photo of the brioche <image> I keep coming back to"）。论文的去图消融用的是构建期的"evidence facts"（实体已抽象），不是发布的对话原文，所以两者不一致。这只是子串代理，尚未用模型实测。

## 4. 题型分布（789 题，实测）

| 能力 | 子类型（`question_subtype`） | 题数 | 答案形态 |
|---|---|---|---|
| 信息抽取 IE | previnfo 126 / entity 120 | 246（31.2%） | 自由短语 |
| 时序推理 TR | duration_comparison 91 / temporal_info_extraction 79 / order_ranking 24 | 194（24.6%） | A/B 二选一 91；日期；排序排列 24 |
| 多会话推理 MSR | arithmetic 50 / entity_resolution 47 / counting 46 | 143（18.1%） | 金额、数量；Yes/No 37 |
| 知识更新 KU | knowledge_update | 116（14.7%） | 自由短语 |
| 拒答 AR | answer_refusal | 90（11.4%） | 恒为 "Insufficient information" |

- 五种能力即 LongMemEval 式的信息抽取 / 多会话推理 / 时序推理 / 知识更新 / 拒答。
- **没有四选一多选题**；A/B 二选一 91 题（11.5%，全部是"哪段持续时间更长"）。
- **没有"前提识别题"**这一类型。
- 不适合做策展研究的题：拒答 90 + A/B 二选一 91 + Yes/No 38 = **219 题（27.8%）**；再加排序题 24，共 243 题（30.8%）。
- 最干净的子集是 **IE（246 题）**：单证据会话、单证据轮、100% 带图、答案几乎不在文本里。

## 5. 评测方式

- **官方指标 = LLM-as-judge 二值判分**，代码在仓库根目录 `llm_judge.py`，提示词在 `judge_prompts/`（按题型/子类型分 10 个判分准则）。
- 论文所用裁判：Qwen3-VL-235B-A22B-Instruct（关思考）；与 GPT-5.4-mini 复判一致率 96.40%（800 条，κ=0.93），与人工共识一致率 93.60%。
- 裁判输入只有"问题 + 参考答案 + 模型输出"的文本，**不看图**，可用任意 OpenAI 兼容端点（`--api_model`）。裁判端有一个文本 LLM 即可，不必部署 235B。
- 输出：`judge_metrics.json`（总体 + 按题型/子类型）与 `judge_details.json`（逐题）。
- 附带规则指标在 `parse_utils.py`：SubEM、F1、拒答识别、校准分（可答题 SubEM 与拒答准确率的调和平均）。论文不采用，因为答案格式混杂。
- 复现缺口：裁判给知识更新题会读取 `old_answer`，但公开数据没有该字段，也不在仓库里（`llm_judge.py` 会打印 "question metadata not found" 并退化为通用判分）。
- 评测提示：系统提示"依据对话历史作答，答不了就回答 Insufficient information"，并给出 `Question Date`；指令固定为"直接输出答案"。

## 6. 域

**对话记忆**：多会话的用户—助手图文聊天（用户发图并顺口提到生活事实，助手长回复）。合成对话、英文，不含真实用户数据；没有工具调用、动作或环境状态，不属于 agent 轨迹记忆。

## 7. 官方基线（LLM 裁判准确率，%）

全量投喂（直接把历史喂给 LVLM，n=789，Table 12）：

| 模型 | 32K 总体 | 64K | 128K |
|---|---|---|---|
| Qwen3.5-122B-A10B | 58.68 | 55.89 | 45.50 |
| Qwen3-VL-30B (I) | 55.01 | 49.81 | 44.23 |
| Kimi-K2.5 | 54.88 | 53.99 | 51.99 |
| Gemini-3.1-Pro | 54.10 | 52.99 | 51.99 |
| GPT-5.4 | 52.72 | 52.34 | 49.56 |
| Qwen3-VL-8B (I) | 49.18 | 42.84 | 34.73 |

Qwen3-VL-8B (I) 在 32K 的分题型：IE 52.85 / MSR 17.48 / TR 58.25 / KU 33.62 / AR 90.00。

记忆 agent / RAG 类管线（n=195 子集，Table 13）：

| 系统 | 32K 总体 | 128K | 256K | 32K 分题型 IE/MSR/TR/KU/AR |
|---|---|---|---|---|
| MemAgent-7B（循环记忆，纯文本） | 32.82 | 28.21 | 24.62 | 18.03 / 25.71 / 62.50 / 41.38 / 13.64 |
| Mem0（向量检索，纯文本） | 31.79 | 30.26 | 30.77 | 13.11 / 25.71 / 50.00 / 17.24 / 77.27 |
| MemOS（纯文本） | 30.26 | 31.28 | 29.74 | 18.03 / 22.86 / 39.58 / 24.14 / 68.18 |
| Memory-T1（BM25 检索，纯文本） | 28.72 | 30.26 | 29.23 | 18.03 / 25.71 / 62.50 / 13.79 / 9.09 |
| M3-Agent（多模态） | 19.49 | 19.49 | 23.59 | 18.03 / 22.86 / 29.17 / 6.90 / 13.64 |
| M3C（多模态） | 18.46 | 14.87 | 16.92 | 8.20 / 25.71 / 31.25 / 10.34 / 18.18 |
| M2A（多模态，Qwen3-VL-8B 骨干） | 15.38 | 16.92 | 16.41 | 14.75 / 8.57 / 2.08 / 0.00 / 22.73 |

- 四个纯文本 agent 看到的是 BLIP-2 字幕而非原图；三个多模态 agent 在作答时也拿不到原始像素。作者明确说这些数字**不是**记忆架构的上界。
- 同骨干对照（195 子集，32K）：直接推理 Qwen3-VL-8B (I) 50.77，对 M2A 15.38。
- Oracle（只给证据会话，n=634）：GPT-5.4 93.13、Gemini-3.1-Pro 89.42。
- **论文没有报告"无记忆"（只给问题）与"全量纯文本"（去掉所有图、保留文字）两个基线**；评测代码里有 `--no_context` 与 `--text_only` 开关，可自行补跑。

## 8. 接入时的注意事项

1. 证据必须按 `answer_session_ids` 过滤 `has_answer`（见第 3 节）。
2. "32K"是 MMLongBench 的跨模态计数口径：每题约 11 万字符文本 + 约 13 张图。按 Qwen 系分词，文本本身就约 2.7 万 token，再加图片 token 会超过 32K，需要用 `--max_image_size` 降分辨率或 `--input_max_length` 截断（此项为估算，未实测 token 数）。
3. 知识更新题在发布数据上文本可答，需单独用纯文本 oracle 实测后再决定是否纳入。
4. 裁判复现：用官方 `judge_prompts/` + 一个强文本模型；先在小样本上与人工对拍。
5. 时效：arXiv 仅 v1（2026-05-14，标注"Work in progress"），HF 数据集最后更新 2026-06-14；HF 裁决书引用为 NeurIPS 2026 Datasets & Benchmarks。另有匿名评审用仓库 `11541nobody/memlens-anonymous`（2026-09-23，内容相同）。
6. 论文自己的结论就指向"读时保留像素级证据的混合架构"，即本方向；需关注原作者后续工作。

## 9. 本地文件

- `memory-curator-mm/data/memlens/dataset_32k.json`、`agent_subset_195.json`、`release_images.tar.gz`、`release_images/`（已解压）
- `memory-curator-mm/refs/memlens/paper_2605.14906v1.html`、`paper_2605.14906v1.txt`
- 探针脚本与输出：`analyze_32k.py`、`probe_evidence.py`、`recheck_shortcut.py`、`check_integrity.py`、`html2txt.py` 及对应 `*.out.txt`
