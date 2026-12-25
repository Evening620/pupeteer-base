# V4 结构状态路由 · Tree-GRPO

`07_run.sh` 只运行 Tree-GRPO。沿用 V1.5 Stable 的数学角色、动作掩码和训练目标。Adam 学习率 1e-5，熵系数 0.05，梯度范数上限 1。训练 AIME24 全部 30 题一次，冻结 Router 后测试 AIME25 全部 30 题。无跨题记忆，无排序损失。

同一父节点无放回，下一步重新按合法动作选人。树回传和分层相对优势沿用 V1.5，保留格式恢复、发现错误和修正奖励。根基线用原策略概率，GRPO 的两轮更新用逐次去除已抽动作后的条件概率。

使用 Qwen3-4B-Instruct-2507 和冻结的 Skywork-Reward-V2-Qwen3-8B。生成温度 0.7，top_p 0.9，单次最多 3072 个输出 token。最多 5 层，叶子数随选人和预算变化。

## 运行

服务器已安装 vLLM 并准备好模型时，终端一运行以下命令。单卡实例把 GPU 编号改成 0。已有空闲的 03 服务可复用。首次配置模型可参考[环境说明](../comparison/README.md)。

```bash
cd /root/autodl-tmp/pupeteer-base
git pull --ff-only
bash 00_setup.sh client
PILOT_GPUS=1 bash 03_serve.sh
```

等到 `SKYWORK READY`，保持终端一运行。服务提示里的 04 是 V3 入口，V4 使用 07。终端二执行以下命令。

```bash
cd /root/autodl-tmp/pupeteer-base
bash 07_run.sh smoke && bash 07_run.sh full
```

smoke 跑一道训练题和一道测试题，写入独立目录。正式实验写入 `runs/v4-tree-h0.8-0.9-full-7`，中断后执行 `bash 07_run.sh full` 从上次完成的题目继续。支持 `--seed 17` 或 `--run runs/自定义目录`。相同目录会校验代码、数据、模型环境和配置。无 GPU 测试用 `bash 07_run.sh mock`。

```bash
bash 07_run.sh status
cat runs/v4-tree-h0.8-0.9-full-7/comparison.json
cat runs/v4-tree-h0.8-0.9-full-7/tree_grpo/thresholds.json
python inspect_truncation.py runs/v4-tree-h0.8-0.9-full-7 -o runs/v4-tree-h0.8-0.9-full-7/truncations.html
```

## Router 如何看到题目和状态

- 每题的题干独立编码一次，根节点历史向量置零。其余节点只编码当前路径，按时间顺序保留角色和输出，包括工具结果及其解读。长历史按字节在各步间分配空间，保留各步开头和结尾。Agent 仍按 V1.5 的方式读取题目和最近的本路径上下文。
- 题目和历史向量分别经过共享的无仿射 LayerNorm 和 64 维投影。41 维显式特征投影到 32 维，包含深度、剩余预算、活跃路径数、父决策的熵与分叉数、动作计数、连续重复、答案状态、批评结果、截断和工具成败等。三者拼接后经 MLP 和合法动作掩码得到概率。标签只在完成投票后用于评分和训练。

## 固定熵阈值

根节点和后续节点共用阈值，训练和测试全程固定。仍按 V4 合法动作集合计算归一化熵 H。

| 归一化熵 | 申请叉数 |
| --- | --- |
| H < 0.8 | 2 |
| 0.8 ≤ H < 0.9 | 3 |
| H ≥ 0.9 | 4 |

V4 可能频繁申请 4 叉。查看 `tree_grpo/train.json` 和 `tree_grpo/aime25.json` 的 `requested_widths`、`actual_widths` 了解预算和合法动作限制的影响。

## 预算和结果

使用 V3 的分层配额函数，按熵从高到低分配额外分支。保留 V1.5 的叶子直接投票，因此将预留额度用于工具解读。末层屏蔽工具，按剩余的单次生成额度分配。预算紧张时可能只延续一条子分支。每题整棵树最多 32 次 Agent 生成，工具参数、一次可选修复、成功后的解读都计费。编码器、实际工具执行和终止单列。不强制花完预算，实际调用数和 token 用量见 comparison.json。

Python 在隔离的 WASI 环境执行，支持 SymPy、fractions、itertools 等。文件读取限定为当前路径的 problem.txt、history.txt 和已存在的 python.txt。工具原始输出不参与投票。每条路径取最近有效整数，保留 0，被 FAIL 否决且未修正的答案和空候选弃权。票数相同取遍历时最先出现的答案，全空计错。

tree_grpo 下的 train 和 aime25 子目录保存逐题 JSON。decisions 中有特征、概率、熵、阈值、目标和实际分叉数，edges 的 call_ids 对应 generations 的原文和 token 记录。aime25.json 中 sensitivity 给出不同题目根节点之间、同题同深度同掩码节点之间的平均总变差距离。越接近 0 表示分布越相似，无可比较节点对时为 null。需要结合正确率和实际成本判断策略效果。
