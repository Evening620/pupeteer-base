# Skywork 单卡版

将 Skywork-Pilot-base.zip 放到服务器 /root/autodl-tmp/Puppeteer 下。解压后是独立的 Skywork-Pilot 子目录，保留旧代码、数据、权重和 quick7。首次启动会链接上级的 pilot/data。若是直接用本地更新后的仓库，也可直接在仓库根目录执行 bash pilot/skywork.sh。

```bash
cd /root/autodl-tmp/Puppeteer
unzip Skywork-Pilot-base.zip
cd Skywork-Pilot
export PILOT_GPUS=0
export VLLM_VENV=/root/autodl-tmp/Puppeteer/.vllm-venv
bash pilot/skywork.sh --env
set -o pipefail
bash pilot/skywork.sh quick runs/sky7 --verify 2>&1 | tee sky7.log
```

可先单独用 `bash pilot/skywork.sh check --verify` 检查特征。quick 已含服务检查，附加 --verify 后会先运行一次原始 Transformers 模型，在三个短输入上取奖励头输入作为参照，退出释放显存后再启动 vLLM。检查 token 数、余弦相似度至少 0.99 和相对误差至多 0.15。这是工程检查阈值。去掉 --verify 后仍检查两个端点、维度、数值、是否单位化和不同答案的向量是否不同。正式实验全部由 vLLM 推理。若校验失败应先核对权重、服务版本和模板。

## 环境与显存

- 实验脚本先加载 conda.sh 并激活 Conda base。默认通过 conda info --base 定位，找不到 conda 时尝试 /root/miniconda3，可设置 CONDA_BASE。实验启动、采样、判题、训练和评估始终使用 base。
- 仅模型准备、--verify 原模型校验及两个 vLLM 服务的子进程执行 `source "$VLLM_VENV/bin/activate"`。VLLM_VENV 默认是 Puppeteer/.vllm-venv。如果你原来的命令是 `source /path/to/venv/bin/activate`，设置 `export VLLM_VENV=/path/to/venv`。不用手动切换环境。请通过 skywork.sh 启动。
- `bash pilot/skywork.sh --env` 只检查两个解释器和依赖，不加载权重或启动服务。确认实验 Python 来自 Conda base，推理 Python 来自 vLLM 虚拟环境。正式运行前关闭旧服务，保证 8100、8101 空闲。服务环境需含 torch、transformers、safetensors。按 [vLLM 0.11.0](https://docs.vllm.ai/en/v0.11.0/models/pooling_models.html) 的接口编写，其他版本的 pooler 参数可能不同。
- 沿用前次单张 32 GB 卡的设置，Skywork 和 Qwen3-4B 在同一张卡常驻。先启动 Skywork，再启动 Qwen，默认 EMBED_MEM=0.55、AGENT_MEM=0.35、CONTEXT=10240。分配比例只供启动参考，实际能否容纳取决于 GPU、驱动和可用显存。24 GB 卡不能假定能放下这套 BF16 配置。未启用量化。启动器只关闭自己启动的服务。
- 模型路径为 Puppeteer/models/skywork-Reward-Qwen3-8B 和 Puppeteer/models/Qwen3-4B-Instruct-2507。可覆盖 MODEL_DIR、SKYWORK_DIR。原权重目录只读使用。临时目录在 models 下，其他分片使用软链接，仅重写带 score.weight 的分片，退出时清理。预留该分片大小的可用空间。原目录必须是完整的 [Skywork V2 Qwen3 8B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B) 含 tokenizer 和 safetensors。脚本检查模型结构及单输出头，不能凭目录名鉴定权重来源。
- 根节点只输入 user 题目，其余节点使用 user 题目与 assistant 累积角色历史。无 system、标准答案和生成前缀。用 vLLM 的 LAST pooling 取主干末层最终 RMSNorm 后的最后一个非 padding token，经 /v1/embeddings 传回 4096 维向量，服务和客户端均不做额外 L2 归一化。只训练 CPU 上的 MLP，奖励仍按原判题和 token 惩罚计算。与旧实验比较时，模型、输入模板和向量尺度均变化，不能单独归因于奖励模型训练。
- 默认沿用 quick7 的 seed=7、32 训练、32 配对验证、24 dev、8 probe、宽 4 深 5、每次最多 1536 生成 token、每个 gate 最多一个候选、至少 20 道配对题。沿用旧版百分数判题和截断行为。按 flat、tree_leaf、tree、puppeteer 顺序运行。每组单独从相同初始化训练。组内最多 2 个并发 agent 请求，如需单请求可设置 WORKERS=1。新训练用新目录。不要混用上一轮权重或记忆库。

## 查看结果

各组 dev.json 的 routing_off 给出正常路由与置零特征 zero、同深度同 gate 同合法动作的上一道可用题特征 swap 的动作一致率 agreement 和平均总变差距离 mean_tv。root 为首步，all 为所有决策。固定当前历史和抽样种子，仅改变这一步的 MLP 输入，不增加模型调用。swap 一致率很高且 mean_tv 很低提示状态利用有限。动作变化本身不能说明准确率更高。逐步信息在 dev-routing.json。

tree/probe.json 看冻结路由的 agent_saving 和 leaves_matched。dev-credit.json 比较 Tree 与 Tree-Leaf，dev-tree-v-flat.json、dev-tree-v-puppeteer.json 比较另外两组，默认均关记忆。flat 和 tree 的 validation.json 看 accepted、sequence_supported，dev.json 看 on_minus_off 和 on_minus_first。空库时没有记忆上线比较。

确认开发集方案后，在 Skywork-Pilot 目录单独运行以下命令，使用已保存的四份路由依次评估 MATH-500 和 AIME 2025。

```bash
bash pilot/skywork.sh test runs/sky7 2>&1 | tee sky7-test.log
```
