# memory-curator — 对话多会话域的 read-time curator

> 2026-12-02 立项。前期调研/查新/方案演化见 `parametric-memory/实验方案-2026-12-02.md`（Mini-MemT 时代的完整记录与方向转型决策）。

## 一句话

在 Mem0/A-Mem 等记忆系统的多会话对话场景里，训一个**即插即用的小型 read-time 策展人**（4B LoRA，50-80 GPU 时）：看到问题后才决定检索出的原料怎么删、拼、排、压缩成证据包，让冻结的大模型答得更好更省。**容量探针定天花板 → curator 追天花板 → 训练信号机制解释**三段成论文。

## 查新定位（2026-12-02 四路探针+定向深核）

- **已占**：agentic 工具域 read-time curation（JitMem 2609.27334 / MemHarness 2607.28272 / UMA 2602.18493 端到端一体）；对话域写侧 RL（Memory-R1 / Mem-alpha / MemCon）
- **空角（本项目）**：对话多会话域 × 解耦即插即用 curator × 训练信号对照（蒸馏信号检索近零）× 容量探针天花板论证
- 抢发风险：Salesforce JitMem v2 扩对话域（惯性在 agentic 生态）；每 4 周复查近邻新版本

## 论文三步

1. **容量探针（无训练）**：oracle 证据包直投读取端 → 各条件天花板（NOMEM / ORACLE / FULL 阶梯 + 预算-精度曲线）；与系统实际检索的差距 = curator 的可攻击空间
2. **LoRA curator（50-80 GPU 时）**：4B GRPO（奖励=最终答案正确）+ 蒸馏臂（包月 API 大模型教师示范策展 → SFT）
3. **训练信号机制**：蒸馏 vs RL vs 即时奖励对照；probe 诊断训出的 curator 学到了什么（选择/格式化/压缩哪一项在起作用）

## 资源预算（已评估，用户 2026-12-02 认可）

| 项 | 预算 |
|---|---|
| GRPO 训练 | 30-60 GPU 时（48GB 4090D `ssh memt`，2-4 天墙钟） |
| 蒸馏 SFT | 5-10 GPU 时 |
| 评测 | 5-10 GPU 时 + 包月 API judge |
| 数据 | LongMemEval（500 问，oracle 标注）+ 受控生成器扩 2-5k episodes |

## 目录

- `src/` 代码（探针/训练/评测）
- `runs/` 结果（json/md，从服务器同步回）
- `data/` 数据副本（正本在服务器数据盘）
- `refs/` 参考

## 服务器

- `ssh memt` = connect.bjb3.seetacloud.com:12149（4090D 48GB，本项目专用，2026-12-02 迁移验收）
- 模型 `/root/autodl-tmp/models/Qwen3.5-4B`；env `/root/autodl-tmp/envs/memory-bench`
- 检索工具 ips.py 在 automaster（InsightPro 本地库）

## M0 第一周计划（2026-12-02 起）

- D1-2：**天花板三点阶梯**（NOMEM / ORACLE-RAW / FULL，Qwen3.5-4B，LongMemEval）+ 检查点（ORACLE−NOMEM < 10pp 则读取端无空间，止损转备选方向）
- D3-5：训练数据就位 + GRPO 环境冒烟
- D6-7：第一个 LoRA curator 臂开训

## 纪律（继承）

增益四问硬编码 / 同批配对 / 分层归因 / 增量落盘+断点续跑 / 训练集与 held-out 双报 / 评测前先查官方默认参数 / 中间结论写进 runs/ 的 md
