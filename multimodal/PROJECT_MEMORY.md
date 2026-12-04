# memory-curator-mm 项目记忆

> 多模态记忆策展研究（memory-curator 的多模态延伸）。2026-12-04 启动，**12-05 收口为学位论文附录 B**。

## 最终结论（已写入学位论文附录 B）

**策展的价值取决于读取端能力与上下文预算的相对关系，不是普适的。** MemLens 的 110K token 全量投喂在 7B VL 上可行 → 策展连压缩价值都有限。

三个瓶颈归因：
| 瓶颈 | 归因 | 策展能否解决 |
|---|---|---|
| 证据定位 | 检索问题 | 是——embedding k=30 召回 0.80，准确率 0.483 ≈ full 0.500 |
| 视觉模态 | **伪问题** | 否——图像剂量曲线单调递增饱和，加图永不伤害（45 题 0 下降）→ "要不要图"无信息价值 |
| 跨会话推理 | 基准算术难度 | 否——换强读取端 +1/40，扩证据 +2/40；arithmetic 子类型 0.154 |

学习型策展器负结果：联合决策 0.383 / 题型条件化 0.317 / 固定策略 0.467 / oracle 0.550。
**证伪了 MemPilot 那条"学策略编排"路线在此基准上的必要性。**

唯一正面发现：检索器选择的题型依赖性（IE→BM25 k=5，KU→embedding k=20）。

## 关键数据（MemLens 分层 60 题，qwen3.5-plus judge）

| 条件 | 准确率 |
|---|---|
| oracle_img | 0.617 |
| full | 0.500 |
| emb k=30 + 模态 | 0.483 |
| emb k=15 + 模态 | 0.433 |
| oracle_txt | 0.383 |
| text_only | 0.233 |
| noctx | 0.083 |

图像剂量（45 题）：0张 0.378 / 1张 0.644 / 2张 0.644 / 4张 0.667 / 8张 0.644。

## 工作纪律（用户明确要求）

- **不等指示，自动跑**：实验完成后自动推进下一步，不空等。只有方向性决策（换研究问题、大改方案）才问用户。
- **每次实验完成都要汇报结果**（表格 + 关键发现），**需要用户决策的事项要高亮标出**（用 🔶 标记并单独列出）。汇报和自动推进不矛盾：汇报的同时继续跑下一个无争议的实验。
- **持续监控——自适应间隔 + 定期巡检**：实验刚启动时**每 1-2 分钟检查一次**（前 5 分钟内至少 2 次，确认没崩、有进度输出），确认稳定运行后（连续 2 次检查日志有增长）再拉长到 5-10 分钟。任何一次检查发现 Traceback/进程消失/日志 6 分钟不变，立即报警处理。监控脚本要带崩溃/死亡/卡死三重检测。**用户睡觉时也一样巡检**——不等用户提醒。
- **关键节点主动巡检**：一个阶段结束（如 embed 完成）转入下一阶段（如标签生成）时，不等监控周期，**主动在 2-3 分钟内检查下一阶段的输出**。
- **监控正则要精确比对完成标记字符串**（`$done.Trim() -eq "1"`），不能用模糊匹配——曾因 tail 输出末尾的数字误判 DONE。
- **启动后必查**：nohup 启动实验后，**第一次日志检查不能晚于 2 分钟**——12-05 曾因 format 占位符崩溃 29 分钟才发现。
- **代码改完必须确认**：scp 后在服务器上 grep 关键改动，确认真的上传了（12-04 曾因 scp 失败跑了旧代码）。
- **不冲突的实验并行跑**：API 实验 + 本地 GPU 实验、不同条件的 GPU 实验同时启动。
- **全零/异常结果要立刻调研**，不能等汇报（12-04 曾出 401 全零却没查）。

## 服务器

- `ssh memt`（config 已更新到 18978 端口），RTX 4080 SUPER 32GB
- Python: `/root/autodl-tmp/envs/vllm-serve/bin/python`
- **API key 在 `/root/autodl-tmp/memory-curator-mm/.env`**（从本地 scp 的；agent-memory 下的 .env 是别的 key，别用）
- 调用 API 时必须 `source .env; export TP_KEY TP_BASE`
- vLLM: `qwen2.5-vl-7b` 在 `/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct`，served-name `vl_reader`，端口 8000
- API 多模态模型用 **`qwen3-vl-plus`**（专门的 VL 模型，不用 omni 系列）
- 调用 VL 模型 **max_tokens 必须 ≥2048**（512 会被推理吃光导致没输出 boxed 答案）

## 数据

- LME-V2: `/root/autodl-tmp/memory-curator-mm/data/longmemeval-v2/`
  - 451 题，5 种记忆能力，web + enterprise 两个域
  - 每题 100 条轨迹（small tier），每条轨迹 ~100 个 state，每个 state 有 accessibility_tree + 截图
  - **没有证据轨迹标注**——证据要靠系统自己找
  - 截图在 `screenshots/<traj_id>/<step>.png`
- 评测 harness: `/root/autodl-tmp/memory-curator-mm/lme_v2_harness/`，官方评测函数在 `evaluation/qa_eval_metrics.py`（norm_phrase_set_match，二值）
- HF 直连慢（1.6MB/s），**本地下载再 scp** 快得多

## 实验结果（2026-12-04，n=50，官方评测）

| 条件 | 分数 | 说明 |
|---|---|---|
| no_context | 0.000 | 零知识 |
| text_rag（BM25 on goal） | 0.000 | goal 不含答案 |
| all_goals（100 条 goal） | 0.000 | 同上，彻底确认 |
| vl_rag（弱检索+截图） | 0.040 | 截图来自错轨迹 |
| all_goals_vl | 0.020 | 同上 |
| oracle（词匹配选轨迹+截图，7B 本地） | 0.100 | 轨迹粒度太粗 |
| oracle_api（词匹配选轨迹，qwen3-vl-plus） | 0.060 | 同上 |
| state_oracle 纯文本 | 0.020 | state 粒度词匹配 |
| **state_oracle + 截图** | **0.120** | 截图带来 6 倍提升 |
| LME-V2 官方 RAG 基线 | 0.485 | 语义检索 |
| LME-V2 官方策展基线 | 0.725 | 编码 agent |

**关键发现**：
1. 答案在 state 级的 accessibility_tree 和截图里，不在 goal 里
2. 截图比纯文本证据重要 6 倍
3. 词匹配只能为 50% 的题找到含全部答案词的 state——**另 50% 是纯视觉答案，文本检索完全失效**
4. 多模态版与文本版（LongMemEval）结构相反：文本版检索强、策展只买压缩；多模态版检索弱、策展可能买精度

## 查新结论（2026-12-04）

- 竞品：MemPilot（NTU，重编排 RL，编排器不看像素）、LongMemEval-V2（UCLA，基准+固定读取端设定）、MemLens（HKUST，诊断"存储时压缩丢视觉保真"但没方法）
- 白地：**轻量 VLM 直接看像素做策展** + **模态保真度分配**（原图/裁剪/降分辨率/文本转写的剂量曲线）
- 风险：MemPilot 团队 follow-up、问题设定被基准占领

## 当前进行中

- **主战场：MemLens**（2026-12-04 晚决定，LME-V2 不适合：26% 前提识别题、大量多选题、无证据标注）
- **正式 judge：qwen3.5-plus**（2026-12-05 凌晨定，judge 评测 160 样本：准确率 0.981、balanced；3.7-plus/3.8-flash/vl-plus 都 0.969 略偏松；substring 0.863 偏松不可用）
- **MemLens 容量地图（LLM judge 重打分，分层 60 题）**：

| 条件 | 总体 | 信息抽取 | 知识更新 | 多会话 | 时序 |
|---|---|---|---|---|---|
| noctx | 0.083 | 0.00 | 0.00 | 0.00 | 0.33 |
| text_only | 0.233 | 0.40 | 0.13 | 0.13 | 0.27 |
| full | 0.500 | 0.80 | 0.67 | 0.20 | 0.33 |
| oracle_txt | 0.383 | **0.00** | 0.87 | 0.20 | 0.47 |
| oracle_img | 0.617 | **0.80** | 0.87 | 0.33 | 0.47 |

  核心发现：**视觉证据按题型分割**——信息抽取纯视觉（去图归零），知识更新纯文本（图多余）。没有固定策略对所有题最优 → 策展器需按题决定视觉取舍。
  排序题（order_ranking）模型几乎答不对（0.33-0.47），用户决定保留但分析时分开报告。

- 教师策展实验跑着：`teacher_curate.py`（qwen3-vl-plus 看全部历史选证据轮+判断视觉必要性）
- 调研报告：`memory-curator-mm/refs/memlens/REPORT.md`；官方代码：`/root/autodl-tmp/memory-curator-mm/memlens_official/`

## LME-V2 结论（保留作参考）

- web 域 state_oracle+截图 0.260，static-environment 0.636；enterprise 记忆题 0.220
- 纯视觉检索（VLM 看 100 张粗采样截图）= 0.000，不可行
- 多选题和 -abs 题是结构性问题，与视觉无关
