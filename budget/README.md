# Puppeteer-Budget

三组一起运行时，按 [v3 运行指南](../aligned/README.md) 执行 `bash 04_run.sh full --all` 即可。下文适用于只跑新组。

`06_run.sh` 只训练和测试新增的一组。模型、Agent、工具、提示、答案格式和计分沿用 [aligned v3](../aligned/README.md)。默认离线，AIME24 训练 30 题，冻结策略后在 AIME25 测试 30 题，无跨题记忆。

| 默认设置 | Puppeteer | Puppeteer-Budget | Tree-GRPO |
| --- | --- | --- | --- |
| 全局路径数上限 | 3 | 无固定上限 | 无固定上限 |
| 单节点候选 | 官方阈值，最多 3 个 | 官方阈值，最多 3 个 | 按熵请求 2 到 4 个 |
| 分配额外路径 | 按路径顺序，受全局上限约束 | 逐层留预算，优先高熵节点 | 逐层留预算，优先高熵节点 |
| 训练 | 官方 REINFORCE | 官方 REINFORCE | 树回传、分层优势、纠错奖励 |
| 深度和生成预算 | 4 层，32 次 | 4 层，32 次 | 4 层，32 次 |

新组保留官方 `p > 2/N` 降序选择，无动作过线时按概率无放回抽样。同层先为每条路径留一次汇总，为活跃路径留一步，按剩余深度限制额外名额，再按策略熵降序分配。预算不足时截取候选前缀。工具参数、错误修复、工具解读及最终汇总等每次 LLM 生成均计入 32 次，编码器和工具执行单独记录。各组实际调用次数与 token 数可以不同。

[适配器](rollout.py) 复用 [同一套调度代码](../aligned/rollout.py)。[测试](test_budget.py) 固定两种方法的候选动作，核对路径、决策、生成顺序和用量。官方轨迹复制共享前缀的奖励张量，逐路径结算可能重复缩放前缀成本。两个 Puppeteer 组都保留此行为，分析实际消耗应使用 `agent_tokens`，共享前缀只计一次。

## 等已有实验结束再复用服务

同步代码后保持原来的两个终端运行，在同一台机器的新终端执行以下命令。请先运行一次 `bash 00_setup.sh client` 更新实验工具依赖。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 06_run.sh full --after
```

默认等待 `runs/aligned-v3-full-7` 的锁释放并检查 `paired.json`。原实验中断或失败时不会发起推理。保留 `03_serve.sh` 直到新组也结束。若仅有旧版 `runs/aligned-full-7`，脚本会等待旧版结束并仅复用服务，旧版成绩不参与 v3 比较。两个目录都存在时可明确指定要等待的实验。

```bash
bash 06_run.sh full --after --reference runs/aligned-full-7
```

## 有空闲 GPU 时并行运行

在终端一确认空闲卡编号。示例假定 GPU 0 空闲，脚本检查指定卡是否已有计算进程。沿用已有的模型目录和 vLLM 环境。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 00_setup.sh client
nvidia-smi
PILOT_GPUS=0 bash 05_serve.sh
```

新服务使用 8300、8301 和 `logs/budget-ready.json`。看到 `SKYWORK READY` 后，在终端二执行以下命令。可以先用 `smoke` 替换 `full` 验证各一道训练题和测试题。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 06_run.sh full
```

## 看进度和对比结果

重复原启动命令可续跑。正式结果写入 `runs/puppeteer-budget-v3-full-7/puppeteer_budget/`。排队阶段只有锁文件，开始运行后可查看状态。

```bash
bash 06_run.sh status
python diagnose_router.py runs/puppeteer-budget-v3-full-7
bash 06_run.sh compare
```

`compare` 在三组都完成后读取同一机器上的结果，核对配置、共享源码和题序，输出 `runs/puppeteer-budget-v3-full-7/comparison.json`。含 AIME25 正确率、平均调用次数、叶子数、Agent 与编码器 token 用量、两两配对检验。等待 v3 的模式会自动运行对比。若在另一实例运行，可将原 v3 结果目录复制到新实例后执行对比。

若原实验用自定义目录或分叉阈值，给 `--after` 或 `compare` 加 `--reference runs/实际目录`。若原实验用了 `--seed`、`--graph readme` 或 `--web`，启动和对比时都追加相同参数。联网模式需沿用原来的 Tavily 密钥。非默认路径可用 `bash 06_run.sh status runs/实际新组目录`。本地无 GPU 可用 `bash 06_run.sh mock` 检查流程。
