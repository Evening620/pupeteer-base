# AIME24 → AIME25 三组路由对比 v3

三组从相同的随机 MLP 参数和各自独立的 Adam 状态开始。按同一题序各训练 30 道 AIME24，全部训练结束后冻结三个 router，各测试 30 道 AIME25。无跨题记忆。

| 方法 | 选人 | 调度 | 更新 |
| --- | --- | --- | --- |
| Puppeteer | 官方阈值 | 默认全局最多 3 条路径 | 官方 REINFORCE |
| Puppeteer-Budget | 官方阈值 | 无全局路径上限，高熵优先 | 官方 REINFORCE |
| Tree-GRPO | 按熵请求 2–4 叉 | 无全局路径上限，高熵优先 | 树回传、分层优势和纠错辅助奖励 |

后两组直接共用 [调度函数](rollout.py)。三组同一父节点内均无放回选人。每题默认最多 32 次生成、4 层，每次输出上限 4096 tokens。不会为凑齐 32 次而增加额外推理。用 Puppeteer 对比 Puppeteer-Budget 检查取消路径上限并改变调度的效果，用 Puppeteer-Budget 对比 Tree-GRPO 检查同一调度下的方法差异，再看实际调用和 token 差异。

## 仅比较 Puppeteer-Budget 和 Tree-GRPO

使用下方的实验环境和 `03_serve.sh` 服务。终端二用 `--pair` 选择两组，和 `--all` 互斥。两组训练和测试的 Agent 生成温度均为 0.7，结果单独存放，不续跑 0.1 的旧检查点。先分别训练两个独立路由器，再分别冻结测试。每题日志及 CSV 中的 `truncated` 是达到生成上限的调用次数。测试结果以 Puppeteer-Budget 为基准，差值方向为 Tree-GRPO 减 Puppeteer-Budget。

```bash
bash 04_run.sh smoke --pair
bash 04_run.sh full --pair
bash 04_run.sh status runs/fair-v3-pair-t0.7-full-7
python diagnose_router.py runs/fair-v3-pair-t0.7-full-7
cat runs/fair-v3-pair-t0.7-full-7/comparison.json
python inspect_truncation.py runs/fair-v3-pair-t0.7-full-7 -o runs/fair-v3-pair-t0.7-full-7/truncations.html
```

再次运行相同命令会续跑。可在有已完成题目时生成离线 HTML 查看截断原文，按题号、方法、角色、调用类别和最终正误筛选。报告是生成时的快照。索引从 0 开始，与每题 JSON 的 `generations` 下标相同。报告只包含已生成的文本。也可以在本地将输入目录换成仅含一轮实验的 ZIP 文件。原提交 bd00941 的三组实验可用 `bash 04_run.sh v3 full --all` 续跑，旧两组用 `bash 04_run.sh v3 full`，旧独立预算组用 `bash 06_run.sh v3 full` 并沿用原参数。

## 服务器运行

把本地仓库同步到服务器。已有模型和 vLLM 环境时，只需配置一次实验端。在服务器终端一运行以下命令。

```bash
cd /root/autodl-tmp/pupeteer-base
git pull --ff-only
bash 00_setup.sh client
PILOT_GPUS=1 bash 03_serve.sh
```

若是另一台只显示一张卡的实例，改用 `PILOT_GPUS=0`。新实例需先准备好权重和 vLLM 环境，可参考[环境说明](../comparison/README.md)。默认读取 `models/Qwen3-4B-Instruct-2507` 和 `models/skywork-Reward-Qwen3-8B`，可沿用原来的 `MODEL_DIR`、`SKYWORK_DIR` 和 `VLLM_VENV`。新服务使用 8200、8201 和 `logs/aligned-ready.json`，不占用原服务的 8100、8101 和就绪文件。

实验端使用 Python 3.11 或 3.12。即使之前装过环境也需执行一次 `bash 00_setup.sh client` 来安装 [wasi-python](https://pypi.org/project/wasi-python/) 和 wasmtime 并自检。首次需要下载约 140 MB 依赖，首次编译会在 `.comparison-tools/` 中缓存。推理环境和权重可复用。

终端一出现 `SKYWORK READY` 后保持运行。终端二执行以下命令。已有空闲的 `03_serve.sh` 服务可直接复用。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 04_run.sh full --all
```

默认离线，保留 11 个动作。再次执行相同命令从上个已完成的题目继续。用 `smoke` 替换 `full` 先对每组各跑一道真实训练题和一道真实测试题，结果独立存放。用 `mock` 在无 GPU 时检查流程。自定义随机种子可加 `--seed 17`，改变预算可加 `--budget 16`，脚本分别建立新目录。

```bash
bash 04_run.sh status runs/fair-v3-full-7
python diagnose_router.py runs/fair-v3-full-7
cat runs/fair-v3-full-7/comparison.json
```

每题的 JSON 和路由 CSV 持续写入各方法目录，全部结束后生成 `comparison.json`，包括三组准确率、成本、两两配对检验和逐题调用差。兼容用的 `paired.json` 中差值仅针对 Tree-GRPO 减 Puppeteer。可打包全部非权重结果。

```bash
tar -czf fair-v3-results.tar.gz --exclude='*.pt' --exclude='*.tmp' --exclude='.lock' runs/fair-v3-full-7
```

## 旧版及分开运行

- 不加 `--all` 时，`bash 04_run.sh full` 仅跑 Puppeteer 和 Tree-GRPO，结果为 `runs/aligned-v3-full-7`。[单独运行 Puppeteer-Budget](../budget/README.md) 可配合该目录使用。三组连跑无需执行 `06_run.sh`。
- 老实验保留旧目录。`bash 04_run.sh legacy full` 调用提交 32185d0 的有放回版本。`bash 04_run.sh v2 full` 和 `bash 06_run.sh v2 full` 使用 90048b7 的旧双组和单组入口，需要本地 Git 中存在相应提交。旧结果不能与 v3 合并。
- 如需保留联网实验，先设置 `TAVILY_API_KEY`，再加 `--web`。该模式会向外部服务发送查询和网址，结果独立存放。默认阈值来自离线池，未在联网池重新拟合。

## 与论文和开源实现的关系

[论文第 3 节 Implementation Details](https://arxiv.org/pdf/2505.19591) 给出 4 步、最多 3 路并行、成本系数 0.1、折扣 0.99。图 7 另标 W4D2。[源码版本 b24e6e6](https://github.com/OpenBMB/ChatDev/tree/b24e6e6bd00bb04d317e0447cb7acb1e4973c83a) 的 global.yaml 未填写图上限，[README 示例](../README.md) 写 5 步和 4 路。默认用正文值填补空项，`--graph readme` 切换为示例值。两种方案都保留 [policy.json](../puppeteer/config/policy.json) 中单次最多选 3 个及 max_path=6。图并行上限仅约束 Puppeteer，Tree-GRPO 保留熵控制的分叉，三组使用相同最大深度和 32 次生成总上限。

- Puppeteer 直接使用 [REINFORCE_continuous.py](../puppeteer/inference/policy/REINFORCE_continuous.py) 的前向、轨迹复制、成本、终止结算、折扣回报和更新。按 `p > 2/N` 降序选择，无动作越线时无放回采样 3 个。图满后保留能执行的前缀。无动态动作屏蔽，起点可以直接终止。按路径正确性给 +1 或 −1，步成本使用源码的对数函数及 `2 × 4 × action.tokens / 100000`，搜索系数 −1.5，其他非终止动作 −1，终止系数 0.5。未主动停止时按源码追加终止策略项。以每题为单位求和并减去决策熵之和，Adam 1e-4，不裁剪梯度。
- Tree-GRPO 使用同一输入、网络、Agent、工具和判分。归一化熵低于 0.814277、位于两个分位点之间、达到 0.859410 时分别请求 2、3、4 个子分支，同一父节点内无放回采样。预算不足时可缩到单分支。保留原树方法的正确性与成本叶奖励、子节点均值回传、根策略加权基线、其他兄弟均值或其他根子树均值基线，采用两轮裁剪更新。官方提示不要求 PASS/FAIL，训练时用上一答案确实错误且 critique 出现明确错误词作为检测代理。格式恢复、检错、改对的额外信用分别为 0.05、0.10、0.20。测试无更新。
- 直接加载 [personas.jsonl](../puppeteer/personas/personas.jsonl)，调用 [Reasoning_Agent](../puppeteer/agent/reasoning_agent.py) 和带 AIME 答案格式说明的原角色提示词。推理动作包括 planning、reasoning、critique、reflect、question、summarize、conclude、modify，另有 terminate 和 5 个工具。AIME 使用 GSM-Hard 数字任务提示和逐路径汇总，按 0–999 整数规范化后多数投票，并列取最后出现的新候选。无有效候选时跳过汇总并弃票，无法解析的汇总也弃票，合法数字 0 保留。全体弃票时预测为空，按错误计。只从推理和工具解读正文提取 FINAL ANSWER 或独立的 LaTeX 方框答案，工具输出与参数不能直接投票。每条分支隔离当前题的历史，避免跨分支污染。
- 按本次实验约定，三组统一用 Qwen3-4B-Instruct-2507 和 Skywork-Reward-V2-Qwen3-8B 最后一层原始向量，CPU 训练 MLP。`--pair` 温度为 0.7，其余入口为 0.1。top_p 为 1，每次最多 4096 输出 token。推理服务拒绝超长输入时压缩最长消息重试，计入 context_trims。论文使用不同模型和数据集，此处检验相同本地模型下的路由差异。
- [微软已停用 Bing Search API](https://learn.microsoft.com/en-us/lifecycle/announcements/bing-search-api-retirement)。保留 search_bing 名称和提示，改用 Tavily Basic Search，不生成搜索引擎的额外答案。access_website 用 Tavily Basic Extract，search_arxiv 用 arXiv 接口。详见 [Tavily 计费](https://docs.tavily.com/documentation/api-credits)。密钥缺失时拒绝启动联网实验，部分限额或鉴权错误会中断，避免中途切换到离线池。
- 三组复用 PythonInterpreter 和 FileRead 的执行入口。Python 在新的 WASI 实例内运行，限制 10 秒、256 MiB 内存、16 KiB 输出，不挂载宿主机目录。启动时验证 itertools、fractions、SymPy。读文件参数提示只列本分支的 problem.txt、history.txt 和存在时的 python.txt。Python 末尾的单独表达式可本地转为打印，无需额外调用。
- 预算按整题实际生成计，包括工具参数、JSON 修复、程序修复、结果解读和路径汇总。每次选人后先为工具保留两次生成，再允许至多一次参数修复及一次程序修复。若不足以汇总所有路径，先用模型汇总有冲突的候选，其余路径以本路径已有有效候选投票，记录为 `budget_vote`。无候选记录为 `empty`。未调用汇总模型的 `aggregate_call` 为 null。终止、编码器及工具执行本身不占生成次数。官方成本仍按 action.tokens 计算，额外修复和汇总计入实际用量。
- 两个 Puppeteer 组保留源码共享前缀的成本张量和结算逻辑。重复缩放可能影响策略奖励，比较实际用量请看 agent_tokens。

## 树分支、奖励和用量

- [固定阈值](aime24_entropy.json) 取自已完成的 aligned-full-7 中 30 道 AIME24 的 412 个 Tree-GRPO 决策，按节点等权，对归一化熵取线性插值的 1/3 和 2/3 分位数。旧分布回放的目标数量为 138、136、138。计算只读取 tree_grpo/train，排除所有 AIME25 文件。可用 `python -m aligned.calibrate offline-results.zip` 或 `python -m aligned.calibrate runs/aligned-full-7` 复核，服务器运行无需原压缩包。
- 低于 low 请求 2 叉，达到 low 请求 3 叉，达到 high 请求 4 叉。训练和测试共用固定阈值，新的策略分布和剩余预算会改变实际比例。可用 `--low`、`--high` 显式指定另一组训练集预设值，结果另存。请勿依 AIME25 选参。
- `edges[].prob` 为当前父节点的原始策略概率。Tree-GRPO 的 `draw_prob` 为排除此前已抽中的兄弟后重新归一化的条件概率。更新使用同一抽取顺序上的条件概率比和条件熵。分叉熵和根基线仍基于原始分布。不同父节点可以选中同一个 Agent。
- 每条叶路径的奖励为 `ok × (1 − 0.1 × min(tokens / 24000, 1))`。每个非叶节点取直接子节点均值。各边以本节点价值减掉对应基线，除以整题叶奖励的总体标准差（下限 0.1），再加本边的一项纠错信用。依次检查检错、格式恢复和改对，命中即返回，不叠加。测试阶段不应用纠错信用。
- 每题 `tokens` 等于 `agent_tokens`，即真正发给 Agent 的输入与输出 Token 之和。每次生成只计一次。编码器输入单独记为 `usage.encoder_tokens`。每条叶子的 `tokens` 包括完整路径和本条路径的汇总，`logical_tokens` 对所有叶子求和，共享前缀会被多次计入。

## 输出

三组默认联网目录为 `runs/fair-v3-web-full-7`，离线为 `runs/fair-v3-full-7`。README 图配置在 full 前增加 readme-。每个目录有 config.json 和配对测试 paired.json，记录胜负、准确率差及精确 McNemar 检验。各方法目录下的 train-routing.csv、aime25-routing.csv 提供逐题和最近 5 题熵、最大概率、Agent 占比、路径数量和最常见路径占比。train/ 与 aime25/ 中每题 JSON 存完整动作概率、实际分叉、调用种类、工具返回和路径。Agent 选择次数与生成次数分开统计。联网结果还应检查 usage 中的 tavily_search、tavily_extract、arxiv_requests 以及 edges 中实际看到的网页内容。
