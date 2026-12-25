# AIME24 → AIME25 两组路由对比

两组从相同的随机 MLP 参数开始，以同样的顺序各训练 30 道 AIME24，冻结 router 后各测试 30 道 AIME25。无跨题记忆。原四组实验仍使用 `01_serve.sh` 和 `02_run.sh`，这里的结果不能直接与原四组混算。

## 新版与旧版

`bash 04_run.sh full` 运行 v2，Tree-GRPO 在同一父节点下按概率无放回抽样。两组都接受 `FINAL ANSWER: 7`、`FINAL ANSWER: \boxed{007}` 和独立的 `\boxed{7}`，路径汇总仍接受纯整数。推理及工具解读的答案提示增加了 AIME 格式说明。工具参数、代码和工具原始输出不参与候选答案提取。

旧版有放回实验可继续运行。需要恢复时用 `bash 04_run.sh legacy full`，联网版追加 `--web`。命令从本地 Git 提交 `32185d0` 临时解压旧源码，沿用旧实验目录和原来的配置校验。旧版不含新版的格式提示和采样逻辑。使用浅克隆时须先取回该提交。旧版状态可用 `bash 04_run.sh status runs/aligned-full-7` 查看。

## 在第二张卡上运行

把本地仓库同步到服务器。已有模型和 vLLM 环境时，只需配置一次实验端。在服务器终端一运行以下命令。

```bash
cd /root/autodl-tmp/pupeteer-base
git pull --ff-only
bash 00_setup.sh client
PILOT_GPUS=1 bash 03_serve.sh
```

若是另一台只显示一张卡的实例，改用 `PILOT_GPUS=0`。新实例需先准备好权重和 vLLM 环境，可参考[环境说明](../comparison/README.md)。默认读取 `models/Qwen3-4B-Instruct-2507` 和 `models/skywork-Reward-Qwen3-8B`，可沿用原来的 `MODEL_DIR`、`SKYWORK_DIR` 和 `VLLM_VENV`。新服务使用 8200、8201 和 `logs/aligned-ready.json`，不占用原服务的 8100、8101 和就绪文件。

终端一出现 `SKYWORK READY` 后保持运行。在终端二选择一种配置。联网版保留 14 个动作，需从 [Tavily](https://app.tavily.com/) 获取密钥。密钥只通过终端环境变量传入，勿写入仓库。模型生成的查询和网址会发送到相应服务。联网可能直接检索到 AIME 试题及答案，请单列成绩。

```bash
cd /root/autodl-tmp/pupeteer-base
read -rsp 'Tavily API key: ' TAVILY_API_KEY
echo
export TAVILY_API_KEY
bash 04_run.sh full --web
```

离线版在建池时移除三个联网动作，两组均保留 11 个动作。去掉 `--web` 即可，不会发送搜索请求。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 04_run.sh full
```

- 用 `mock` 替换 `full` 可用模拟数据、模型和工具网络响应检查流程。用 `smoke` 可对每组各运行一道真实训练题和一道真实测试题，独立存放。
- 默认按论文正文运行。若要用官方 README 示例，加 `--graph readme`。改变随机种子可用 `--seed 17`。自定义目录可用 `--run runs/my-run`。
- 重复相同命令可从已提交的题目继续。中断时正在做的题会重跑，可能再次消耗查询额度。配置、源码或数据变化时换一个目录。
- 可在其他终端用 `bash 04_run.sh status --web` 查看默认联网实验，离线用 `bash 04_run.sh status`。自定义目录用 `bash 04_run.sh status runs/my-run`。

## 与论文和开源实现的关系

[论文第 3 节 Implementation Details](https://arxiv.org/pdf/2505.19591) 给出 4 步、最多 3 路并行、成本系数 0.1、折扣 0.99。图 7 另标 W4D2。[源码版本 b24e6e6](https://github.com/OpenBMB/ChatDev/tree/b24e6e6bd00bb04d317e0447cb7acb1e4973c83a) 的 global.yaml 未填写图上限，[README 示例](../README.md) 写 5 步和 4 路。默认用正文值填补空项，`--graph readme` 切换为示例值。两种方案都保留 [policy.json](../puppeteer/config/policy.json) 中单次最多选 3 个及 max_path=6。图并行上限仅约束 Puppeteer，Tree-GRPO 保留熵控制的分叉，两组使用相同最大深度和 32 次生成总上限。

- Puppeteer 直接使用 [REINFORCE_continuous.py](../puppeteer/inference/policy/REINFORCE_continuous.py) 的前向、轨迹复制、成本、终止结算、折扣回报和更新。按 `p > 2/N` 降序选择，无动作越线时无放回采样 3 个。图满后保留能执行的前缀。无动态动作屏蔽，起点可以直接终止。按路径正确性给 +1 或 −1，步成本使用源码的对数函数及 `2 × 4 × action.tokens / 100000`，搜索系数 −1.5，其他非终止动作 −1，终止系数 0.5。未主动停止时按源码追加终止策略项。以每题为单位求和并减去决策熵之和，Adam 1e-4，不裁剪梯度。
- Tree-GRPO 使用同一输入、网络、Agent、工具和判分。归一化熵低于 0.98、介于 0.98 和 0.997、达到 0.997 时分别请求 2、3、4 个子分支，同一父节点内无放回采样。预算不足时可缩到单分支。保留原树方法的正确性与成本叶奖励、子节点均值回传、根策略加权基线、其他兄弟均值或其他根子树均值基线，采用两轮裁剪更新。官方提示不要求 PASS/FAIL，训练时用上一答案确实错误且 critique 出现明确错误词作为检测代理。格式恢复、检错、改对的额外信用分别为 0.05、0.10、0.20。测试无更新。
- 直接加载 [personas.jsonl](../puppeteer/personas/personas.jsonl)，调用 [Reasoning_Agent](../puppeteer/agent/reasoning_agent.py) 和带 AIME 答案格式说明的原角色提示词。推理动作包括 planning、reasoning、critique、reflect、question、summarize、conclude、modify，另有 terminate 和 5 个工具。AIME 使用 GSM-Hard 数字任务提示和逐路径汇总，按 0–999 整数规范化后多数投票，并列取最后出现的新候选。沿用源码对空候选列表也调用汇总的行为。每条分支隔离当前题的历史，避免跨分支污染。
- 按本次实验约定，两组统一用 Qwen3-4B-Instruct-2507 和 Skywork-Reward-V2-Qwen3-8B 最后一层原始向量，CPU 训练 MLP。温度 0.1、top_p 1、每次最多 4096 输出 token。推理服务拒绝超长输入时压缩最长消息重试，计入 context_trims。论文使用不同模型和数据集，此处检验相同本地模型下的路由差异。
- [微软已停用 Bing Search API](https://learn.microsoft.com/en-us/lifecycle/announcements/bing-search-api-retirement)。保留 search_bing 名称和提示，改用 Tavily Basic Search，不生成搜索引擎的额外答案。access_website 用 Tavily Basic Extract，search_arxiv 用 arXiv 接口。详见 [Tavily 计费](https://docs.tavily.com/documentation/api-credits)。密钥缺失时拒绝启动联网实验，部分限额或鉴权错误会中断，避免中途切换到离线池。
- 两组复用 PythonInterpreter 和 FileRead 的执行入口。Python 用限时 Monty 沙箱执行，第三方库和部分标准库不可用。文件读取限于本分支的 problem.txt、history.txt 和存在时的 python.txt。工具没有服务器目录、标准答案或密钥访问权。
- 32 次按整题实际 Agent 生成计，含参数、JSON 修复、Python 补写 print、结果解读和每条路径的汇总。预留汇总次数，预算不足时可跳过补写或无法继续解读工具结果。终止本身、编码器和工具执行不占生成次数。源码成本中的 action.tokens 与实际总消耗分别记录，前者不含额外修复、补写、路径汇总。

## 树分支、奖励和用量

- `--low 0.98 --high 0.997` 控制目标分叉数。区间是 H < low、low ≤ H < high、H ≥ high。使用其他阈值会另建目录。阈值为初值，不能按区间长度推断节点频率。运行 `python diagnose_router.py runs/aligned-v2-full-7` 查看目标与实际宽度、缩减数、重复兄弟数及训练熵分位数。调参只用训练集，保持测试集独立。
- `edges[].prob` 为当前父节点的原始策略概率。Tree-GRPO 的 `draw_prob` 为排除此前已抽中的兄弟后重新归一化的条件概率。更新使用同一抽取顺序上的条件概率比和条件熵。分叉熵和根基线仍基于原始分布。不同父节点可以选中同一个 Agent。
- 每条叶路径的奖励为 `ok × (1 − 0.1 × min(tokens / 24000, 1))`。每个非叶节点取直接子节点均值。各边以本节点价值减掉对应基线，除以整题叶奖励的总体标准差（下限 0.1），再加本边的一项纠错信用。依次检查检错、格式恢复和改对，命中即返回，不叠加。测试阶段不应用纠错信用。
- 每题 `tokens` 等于 `agent_tokens`，即真正发给 Agent 的输入与输出 Token 之和。每次生成只计一次。编码器输入单独记为 `usage.encoder_tokens`。每条叶子的 `tokens` 包括完整路径和本条路径的汇总，`logical_tokens` 对所有叶子求和，共享前缀会被多次计入。

## 输出

默认联网目录为 `runs/aligned-v2-web-full-7`，离线为 `runs/aligned-v2-full-7`。README 图配置在 full 前增加 readme-。每个目录有 config.json 和配对测试 paired.json，记录胜负、准确率差及精确 McNemar 检验。各方法目录下的 train-routing.csv、aime25-routing.csv 提供逐题和最近 5 题熵、最大概率、Agent 占比、路径数量和最常见路径占比。train/ 与 aime25/ 中每题 JSON 存完整动作概率、实际分叉、调用种类、工具返回和路径。Agent 选择次数与生成次数分开统计。联网结果还应检查 usage 中的 tavily_search、tavily_extract、arxiv_requests 以及 edges 中实际看到的网页内容。
