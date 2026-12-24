# Puppeteer 与 Tree-GRPO 的离线数学对比

每组从相同的 MLP 初值开始，在相同题序的 AIME 2024 全部 30 题上各训练一遍。等四组训练都完成后加载最终权重，在 AIME 2025 全部 30 题上测试。测试不更新参数，不选择检查点。四组都不读写结构记忆。

## 四组配置

| 目录 | 采样和更新 | MLP 输入 | 学习率 | 熵系数 |
|---|---|---|---:|---:|
| `puppeteer` | 阈值选择、REINFORCE | 原始向量 | 1e-4 | 0.01 |
| `puppeteer_stable` | 阈值选择、REINFORCE | LayerNorm | 1e-5 | 0.05 |
| `tree_grpo` | 熵分叉、Tree-GRPO | 原始向量 | 1e-4 | 0.01 |
| `tree_grpo_stable` | 熵分叉、Tree-GRPO | LayerNorm | 1e-5 | 0.05 |

按表中顺序串行训练，所有组完成训练后再依次冻结测试。两组 Stable 在每次采样、更新、测试时都对单个状态的特征维做无可训练参数的 LayerNorm。四组共享相同初始 MLP 参数、题序和生成种子规则，独立保存权重和 Adam 状态，梯度裁剪均为 1.0。原始组用 `--lr` 和 `--entropy` 调节，Stable 组用 `--stable-lr` 和 `--stable-entropy` 调节。稳定版同时改变三个因素，差异只能归因于这套组合，不能据此确定哪一个因素有效。

## 从之前的实验切换

本地用 `git add comparison/ README.md` 包含新增的 routing.py 和 status.py，再提交并同步至 GitHub。数据缓存不需要上传。若终端一已经显示 SKYWORK READY，可保持服务运行。在终端二用 Ctrl+C 停止旧训练，再运行以下命令。

```bash
cd /root/autodl-tmp/pupeteer-base
git pull --ff-only && bash 00_setup.sh client && bash 02_run.sh full
```

`client` 安装缺少的 PyArrow 和 Monty，下载缺失题集并运行测试，无需重装 vLLM 或模型。正式实验改用 AIME 整数判分，不再依赖 math-verify。旧的 `runs/compare-full-7` 和 `runs/aime24-aime25-full-7` 不会被读取或覆盖。新实验从相同的随机初始化开始，不能接着旧权重训练。

## 服务器运行

两个终端都进入同一个 Git 仓库根目录。以下沿用之前 AutoDL 单卡的目录。新机器建议 Linux x86_64、Python 3.11 或 3.12，NVIDIA 驱动需兼容所安装的 vLLM 构建。

**首次配置与终端一**

```bash
cd /root/autodl-tmp/pupeteer-base
bash 00_setup.sh && bash 01_serve.sh
```

安装普通 Python 包时先沿用现有 pip 源，失败后用官方 PyPI 重试。可指定 `PIP_FALLBACK_INDEX`，设为空字符串可关闭重试。CPU 版 PyTorch 使用独立的 `CPU_INDEX`。脚本不会改全局 pip 配置。

配置脚本校验数据并运行 CPU 测试，复用已有环境和完整模型，缺文件时从 ModelScope 下载。仅安装实验环境和准备数据可用 `bash 00_setup.sh client`。加上推理环境检查但跳过权重下载可用 `bash 00_setup.sh env`。

- 实验端优先使用指定的 `EXP_PYTHON`，其次使用已有的 `.comparison-venv`，然后检查 `/root/miniconda3` 的 base 是否有 torch、modelscope。以上均不可用时创建独立 CPU 环境。缺少的 PyArrow 和 Monty 单独装在 `.comparison-tools`。如果手动指定实验解释器，配置和运行都要指定同一绝对路径。
- 推理端自动激活 `VLLM_VENV`。优先使用仓库内已有的 `.vllm-venv`，也会检测之前的 `/root/autodl-tmp/pupeteer-base/.vllm-venv`。新装版本为 vLLM 0.11.0、Transformers 4.57.1。已安装其他 vLLM 版本时可在配置前设置 `export VLLM_VENV="$PWD/.vllm-venv"` 指向新的环境。模型默认在 `models/skywork-Reward-Qwen3-8B` 和 `models/Qwen3-4B-Instruct-2507`，可在配置和启动服务前设置 `MODEL_DIR`、`SKYWORK_DIR`。
- 服务只监听本机。Skywork 使用 8101 端口，Qwen3 使用 8100。默认单卡 `PILOT_GPUS=0 EMBED_MEM=0.55 AGENT_MEM=0.35 CONTEXT=10240`，沿用之前 32 GB 卡的起点。显存能否容纳取决于实际空闲显存和驱动。保留原始权重，准备临时主干时需要少量额外磁盘空间。
- 默认先用原始 Transformers 奖励模型校验三条短输入，再释放显存。vLLM 的最后一个非填充 token 向量需匹配参考向量，脚本同时检查 token 数、维度和非单位化。实验推理全走 vLLM。等到 **SKYWORK READY** 后保持运行。不要同时启动旧版自动拉起服务的脚本。

如果安装依赖时遇到 `No matching distribution found`，可直接指定官方源续装。若上次配置中断，缺少 `.vllm-venv/bin/activate` 通常意味着还没执行到推理环境安装阶段。仅安装或检查推理环境可运行 `bash 00_setup.sh vllm`，它不准备数据和权重，也不启动服务。

```bash
cd /root/autodl-tmp/pupeteer-base
PIP_INDEX_URL=https://pypi.org/simple bash 00_setup.sh && bash 01_serve.sh
```

**终端二**

```bash
cd /root/autodl-tmp/pupeteer-base
bash 02_run.sh full
```

默认目录为 `runs/aime4-full-7`。可选的 `bash 02_run.sh smoke` 用前两道训练题检查真实端点与训练，不跑 AIME25 测试，独立保存。无 GPU 时 `bash 02_run.sh mock` 只在玩具算术上检查流程。旧的 `quick` 和 `test` 参数保留给原四组 pilot。

每道训练题保存权重和 Adam 状态，每道测试题独立落盘。中断后用原命令续跑，已完成的题会跳过，中断当题可能重跑。代码、依赖、配置、题序或服务信息不一致时需要新目录。两个终端分别记录 `logs/vllm-*.log` 和 `logs/compare-*.log`。跑完后在终端一按 Ctrl+C。

推荐先固定参数，再用多个训练种子复现。以下命令保持 30 道训练题和顺序不变，第一条默认实验已跑完时只需补跑其余种子。

```bash
for seed in 17 27; do
  bash 02_run.sh full "runs/aime4-full-$seed" --seed "$seed" || break
done
```

## 实验定义

- [AIME24](https://huggingface.co/datasets/math-ai/aime24) 从 Parquet 的 solution 提取框内整数，通过来源网址确认 I、II 两卷各 15 题。训练只打乱题序，默认 `--data-seed 2025`，每组每题采样一次整棵树。[AIME25](https://huggingface.co/datasets/math-ai/aime25) 从 JSONL 的 answer 读取标准答案，保持原顺序。校验两份文件的 SHA-256、答案范围和全部 60 道题去空白后的唯一性。两阶段统一使用 0–999 的整数提示与判分，保留前导零等价性，拒绝小数、表达式和未框出的答案。
- [Skywork-Reward-V2-Qwen3-8B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B) 冻结，输入题面和当前分支历史，取奖励头之前的 4096 维主干末层向量。共用原 MLP 4096→512→128→32→14。只训练 CPU 上的 Router。所有生成共用 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)，temperature 0.7，top_p 0.9，最多 3072 个生成 token。长历史保留题面和最近的片段，按 UTF-8 字节保守截短，记录 `trimmed_states`。
- 直接读取原始 personas 的角色和顺序。保留 planning、reasoning、reflect、question、critique、summarize、conclude、modify、run_python、read_file、terminate。统一屏蔽 search_arxiv、search_bing、access_website。数学任务提示要求可提交答案用 LaTeX `\boxed{...}`。Python 使用 Monty 支持的子集，限时 2 秒，限制内存和分配次数，不提供宿主文件或网络接口。文件工具只允许题面、当前分支历史、最近一次 Python 记录。工具结果交给后续路由，没有隐藏的二次生成。
- 每组每题整棵树最多 32 次 Agent 生成，包含生成工具参数和失败的工具请求。先预留额度再并发，默认最多 2 个并发请求。终止动作、编码器、工具执行不额外消耗生成额度。默认深度上限 5。优先为活跃路径预留后续求解机会，最后一层只允许解答或提交。预算接近耗尽可只延伸一个子节点。
- Puppeteer 是仓库数学适配基线。复用原阈值选择、无放回回退和折扣回报，阈值 2/11，每步最多 3 个角色，全局最多 6 条路径，REINFORCE 折扣 0.99。沿用 pilot 的共同数学奖励、共享前缀和更新函数，省去原框架额外的答案生成。四组均用 Adam，学习率和熵系数见配置表。
- Tree-GRPO 每个决策用合法动作归一化熵 H/log(N)，低于 0.98 目标 2 叉，达到 0.98 目标 3 叉，达到 0.997 目标 4 叉。阈值是可调初值，见 `--low`、`--high`。同层高熵优先分配剩余额度。按策略有放回抽样，相同角色可以用不同生成种子展开。记录目标和实际宽度，检查是否长期退化为固定宽度。
- 叶子奖励为正确性乘以 `1 - 0.1 × min(路径输入输出 token / 24000, 1)`。父节点价值为直接子节点价值的算术平均，自底向上递推。根分支基线按各采样分支旧策略概率归一加权，多子分支取排除自身后的兄弟均值，单子分支取其他根子树价值均值。相对优势除以题内叶奖励标准差，下限 0.1。梯度权重从根向下均分，每条共享边只计算一次。裁剪比率 0.8–1.2，每题更新两轮。
- 仅 Tree-GRPO 训练时给触发动作额外优势。解答未给出有效框后恢复格式 +0.05，已有错误答案被 critique 判为 FAIL +0.10，错误答案修成正确答案 +0.20。发现错误依赖答案判分与 FAIL 一致，不能保证点评中的具体推导正确。格式恢复仅衡量可解析性。可用 `--recover 0 --detect 0 --fix 0` 关闭。
- AIME 测试冻结四组，保留各自的搜索规则。终局仅对有效的 0–999 整数投票，去前导零，平票取遍历中先出现的答案。无有效答案计错。投票后才对照标准答案。主指标是整套方法的投票准确率，结果同时受到训练方式、搜索策略和实际调用量影响，无法单独归因于信用分配。

## 分析路由坍缩

可在同一台服务器的另一个终端查看，命令只读 CSV 和配置，不发模型请求。自定义目录时替换最后的路径。

```bash
cd /root/autodl-tmp/pupeteer-base
python3 -m comparison.status runs/aime4-full-7
```

每组的 `train-routing.csv` 和 `aime25-routing.csv` 按完成顺序每题一行，写入后可以立即查看。阶段之间重置滚动窗口。训练行统计的是这道题更新前的采样策略，梯度范数来自更新过程。主要字段如下。

| 指标 | 统计口径 |
|---|---|
| `mean_entropy`、`mean_pmax` | 合法动作掩码后的归一化熵、最大动作概率，对每个决策节点等权平均。一次分叉只算一个决策 |
| `root_entropy`、`root_pmax`、`root_top_action`、`root_selected` | 根节点熵、最大概率、最高概率动作和实际抽中的全部动作 |
| `count_*`、`share_*` | 各 Agent 实际生成次数和占比，工具计入，共享前缀只计一次，terminate 单列为 `terminations` |
| `unique_paths`、`unique_path_ratio`、`dominant_path_share` | 每条根到叶路径按动作序列去重，含显式 terminate。去重数量、去重数量除以叶子数、最常见序列占全部叶子的比例 |
| `same_action_forks`、`forks` | 所有子分支选中同一角色的分叉数和总分叉数 |
| `last5_*` | 最近 5 题合并后重新统计，不足 5 题取已有题目。熵按节点、角色按调用、路径按叶子计权 |

如果滚动熵接近 0、最大动作概率接近 1，且同一个 Agent 和同一条路径的占比都长期接近 100%，可进一步检查策略坍缩。单题只有一条路径时，最高频路径占比天然为 100%，要结合跨题统计。若熵仍高而执行路径单一，检查阈值选择和动作掩码。若叶子多、独特路径少，检查同角色重复分叉。训练末段和冻结测试应分开分析。

## 查看结果

先看 `runs/aime4-full-7/comparison.csv`，每完成一组的一个阶段就更新一行，完整运行共 8 行。包含正确率、调用和 token、角色分布、路径多样性和末 5 题统计。`comparison.json` 中每组的 `routing` 和 `last5_routing` 还包含完整路径频次和根节点动作分布。逐题 JSON 的 `decisions` 含概率向量、选中角色、合法动作数、归一化熵、自然对数熵、最大概率和原始特征范数。`config.json` 的 actions 决定概率向量的坐标顺序。

`aime25` 的 `accuracy` 按每题一次最终提交计算，`any_correct_rate` 是任一叶命中的比例。每阶段 `comparisons` 记录两种算法在相同配置下的对比，以及每种算法稳定版与原配置的对比。键名为 candidate_vs_reference。`agent_token_saving` 按 1 − 候选组实际输入输出 token / 参照组实际输入输出 token 计算。`prefix_reuse` 衡量同一棵树相对于逐叶重复计算的前缀复用。AIME25 另含逐题胜负、准确率差（候选组减参照组）和双侧精确 McNemar 检验。30 题每多答对一道约增加 3.33 个百分点，四个检验未做多重比较校正。

`config.json` 保存参数、题号、哈希和版本，`service.json` 保存服务校验信息。每组目录分别包含 `router.pt`、`checkpoint.pt`、`train.json`、`aime25.json`。逐题记录在 `train/000.json` 和 `aime25/000.json` 等文件中，按 `edges` 下标和 `parent` 可以还原整棵树，并检查各次调用、概率、奖励和优势。
