# 论文骨架 v1（2026-12-03，全部数字为实测）

> 目标：B 会（*ACL Findings / EMNLP / NAACL）。状态：骨架+已验证数字；[] 内为待补实验。

## 题目候选

1. **Learning to Curate: Distilling Read-Time Memory Curation into a 4B Local Model**
2. Distilled Memory Curators: 100× Context Compression with Teacher-Matching Accuracy
3. Curation Beats Compression: A Distilled Read-Time Curator for Long-Term Conversational Memory

## Abstract（数字版草稿）

Long-term conversational assistants face a context dilemma: feeding full interaction histories is costly and lossy (4B reader: 48.6%), while retrieval alone leaves the reader with tens of thousands of tokens. We show that **read-time curation** — selecting and formatting question-relevant evidence into a compact payload — can be **distilled into a 4B local model**: a two-stage curator (BM25 candidates → LoRA-adapted 4B → ~300-token evidence payload → frozen reader) trained on 400 teacher demonstrations in under 3 GPU-hours **exactly matches its API teacher** (paired diff +0.000, 96 held-out questions) while cutting reader context **~100×** versus candidate retrieval (0.750 vs 0.719 accuracy, CI [−5, +12]pp) and **+26pp** over full-context. A capacity analysis shows naive truncation needs ≥16 turns to reach 0.56, while intelligent selection achieves more with 6× less evidence; and that curation adds value beyond selection on change-over-time questions (temporal +10.6pp over perfect-selection oracle). [待定：跨后端泛化数字]

## 1. Introduction
- 痛点：多会话记忆系统的读取端困境（长上下文稀释 / 检索噪声 / token 成本）
- 主张：read-time curation 可蒸馏进小模型（本地、隐私、便宜）
- 贡献清单：
  C1 容量分析（ceiling ladder + budget/noise 曲线）——策展的设计空间地图
  C2 蒸馏 curator（主结果：4B=教师、100× 压缩、+26pp vs full）
  C3 机制发现两条：智能选择 vs 朴素截断的效率差（6×证据效率）；变化类问题上策展>完美选择（old/new 配对效应）

## 2. Related Work
- 记忆系统与读取端（Mem0/Letta/A-Mem；JitMem 的 read-time curation 在 agentic 域=最近邻；UMA 端到端一体）
- 蒸馏到小模型（通用 SFT 蒸馏；记忆策展蒸馏=空白，检索确认）
- 长上下文 vs 检索（full 的损失量化=我们的 ladder；Beyond Memory Leaderboards 的预算协议）
- Know-Act gap（2607.29433）——策展=Know→Act 的接口
- 定位表：我们=对话域 × 解耦即插即用 × 蒸馏信号 × 容量分析

## 3. Method
- 3.1 两段式架构：BM25 top-8（会话级检索，gold 召回 0.917）→ 4B LoRA curator（r=32, 6.3M 参数）→ payload → 冻结 4B reader
- 3.2 教师：包月 API 模型 + 结构化 prompt（逐字轮次、新旧版本规则）——教师不是贡献，是数据管线
- 3.3 蒸馏：400 示范 × 3 epoch、payload-only 监督、logits_to_keep 尾部损失（工程贡献：32K 序列 SFT 的 OOM 解法）
- 3.4 评测协议：官方 LME judge prompt × 包月 judge、同题配对 + bootstrap CI、增益四问纪律

## 4. The Capacity Map（C1，全部已有数据）
- Fig.1 天花板阶梯：nomem 7.4 / full 48.6 / oracle 68.4 / oracle_wrapped 72.2 / teacher 75.0（96 题）
- Fig.2 预算曲线（oracle_last 2/4/8/16 = 14/21/33/56%）：朴素截断的证据量定律
- Fig.3 噪声曲线（+2/8/16 干扰 = 64.4/60.6/48.8%）：选择压力
- 发现 F1：证据量一阶驱动**仅在朴素截断下成立**；教师/学生用 6× 更少证据超过全量 gold（智能选择改变效率量级）
- 发现 F2：+20pp 选择溢价（oracle vs full）；格式贡献 +3.8pp（oracle_wrapped vs oracle）
- 发现 F3：教师策展在 temporal (+10.6pp) / knowledge-update (+8.7pp) 超越完美选择——"old/new 配对"效应（消融：v1→v2 的题型分解已做，[待补：定向消融——去掉 old/new 规则重训教师]）

## 5. Main Results（C2）
- Table 1 主矩阵（96 held-out 配对）：student 75.0 / teacher 75.0 / bm25_direct 71.9 / full 48.6（500 题）
- 配对差 + bootstrap CI：student−teacher +0.000 [−7.3, +7.3]；student−bm25 +3.1 [−5.2, +11.5]（ns）
- **主张的诚实分级**：①压缩（100×，精度无显著损失——CI 排除 >5.2pp 损失）②蒸馏等价（±7.3pp 带）③精度增益（不显著，需要 [扩样：合成题/跨基准]）
- 上下文-精度权衡图（payload ~290 tok vs 候选 28K vs 全量 110K）
- Table 2 按题型（temporal 68.0 / k-update 71.4 / single-user 100.0）
- Fig.4 payload 压缩分布（中位 = gold 的 16%）

## 6. Analysis
- 6.1 教师诊断学：v1→v2 的题型归因（knowledge-update −12.8pp → 修复）——"蒸馏前先解剖教师"
- 6.2 学生学到了什么：payload 格式 100% 合规、长度分布与教师同族、按题型与教师同构 [待补：错误样本分析]
- 6.3 失败模式：[待补 96 题中的 24 个错的题型分布]
- 6.4 工程账：3 GPU 时全管线（教师 30min API + 训练 2h46m + 评测分钟级）

## 7. Limitations
- n=96 的统计边界（三个 CI 都宽——诚实展示）
- LME-S 单数据集、单 reader（4B）、单种子 [待补：多种子×3]
- BM25 检索的 gold 召回上限 0.917（策展无法救检索丢失的 8.3%）
- 教师与 judge 同为 flash 家族（自评风险——[待补：换 judge 模型复判抽样]）
- 泄漏核查已做（gold 字符串率 0.701≈0.722 基线）但 payload 逐字性未全查

## 8. [可选] 跨后端泛化（C4 候选）
- [待做：Mem0 抽取事实池作为候选源的管线接入]
- [待做：LME-M（更难设定：~120K 候选池）的迁移数字——数据已下载]

## 图表清单（数据→图映射）
| 图/表 | 数据来源 | 状态 |
|---|---|---|
| Fig.1 阶梯 | day1 + student_eval | ✅ |
| Fig.2 预算曲线 | day1_ext | ✅ |
| Fig.3 噪声曲线 | day1_ext | ✅ |
| Fig.4 压缩分布 | teacher/student payloads | ✅ |
| Table 1 主矩阵 | *_judged | ✅ |
| Table 2 题型 | student_eval_judged | ✅ |
| Table 3 资源账 | 训练日志 | ✅ |
| Fig.5 教师题型诊断 | v1 vs v2 vs oracleW | ✅ |

## 审稿人攻击点预演
| 攻击 | 回应 |
|---|---|
| "+3.1pp 不显著，贡献何在" | 主张排序：压缩（100×，等价精度）>蒸馏等价>精度；系统贡献定位 |
| "教师也是 flash，自蒸馏循环" | 教师是数据管线非对照；对照=bm25_direct/oracle/full（外部锚点）；[补：换 judge 复判] |
| "LME-S 单集" | [LME-M 迁移] + 容量分析的协议贡献独立于数据集 |
| "和 JitMem 什么区别" | 域（对话 vs agentic）、解耦（即插即用 vs 端到端）、蒸馏信号、容量分析——定位表 |
| "payload 只是检索结果的转写？" | 压缩率 16%、格式转化、old/new 配对=超出检索的信息重组（F3） |
| "500 题里训了 400" | held-out 96 全部报告；训练/测试严格分离（种子随机分） |

## 写作纪律
- 论文体非实验报告（用户 standing 指令）
- 每个 claim 带 CI 或配对检验
- 数字全部从 runs/*.json 程序化生成（防手抄错）
