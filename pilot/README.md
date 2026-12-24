# Puppeteer 数学预实验

**单卡 Skywork 版请直接使用 [SKYWORK.md](SKYWORK.md)**。下文保留原 Qwen3-Embedding 对照流程。

先回答三个问题。树状采样是否有净节省，局部优势是否改善路由，已验证的角色组合能否跨题复用。代码只训练 Puppeteer 的路由 MLP。智能体和编码器全程冻结。暂不训练宏动作选择头，不做双路检索、熵自适应或多路径测试。

## 1. GPU 服务器准备

在 GPU 服务器上进入 Git 仓库根目录（包含 `pilot/` 和 `puppeteer/`）。以下命令适用于 Linux 和 Python 3.11 或 3.12。推理服务可以用已有的 vLLM 环境。路由、采样与统计用单独的轻量实验环境，路由 MLP 默认跑 CPU。无需安装原仓库的整套工具依赖。

```bash
unset PYTHONPATH PYTHONHOME
python -m venv .pilot-venv
source .pilot-venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r pilot/requirements.txt modelscope==1.40.3
python -m pip check
bash pilot/download.sh data
bash pilot/download.sh models
python -m unittest -v pilot.test_pilot
```

### 单独准备 vLLM 服务环境（两台服务器各检查一次）

实验依赖不包含 vLLM。遇到 `exec: vllm: not found` 或返回码 127 时，在服务终端检查 `command -v vllm` 和 `conda env list`。已有环境可直接激活它，或指定 `export VLLM_BIN=/绝对路径/bin/vllm`。启动器依次查找 VLLM_BIN、仓库的 .vllm-venv/bin/vllm 和 PATH 中的 vllm。运行 `bash pilot/serve.sh --check` 可查看最终选中的命令路径。

若尚未安装，先运行 `nvidia-smi` 和 `python -V`。下面是一套用于 Linux x86_64、Python 3.11/3.12、驱动支持 CUDA 12.8 或更新版本的配置，使用 [vLLM 0.11.0 的 CUDA 12.8 预编译包](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html)。若驱动较旧，需按驱动和 GPU 型号选择兼容的构建。仅在首次配置时安装。

```bash
unset PYTHONPATH PYTHONHOME VLLM_BIN
python -m venv .vllm-venv
source .vllm-venv/bin/activate
python -m pip install -U pip
python -m pip install --no-cache-dir "vllm==0.11.0" "transformers>=4.55.2,<5" --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip check
vllm --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

重新登录时在服务终端执行 `source .vllm-venv/bin/activate`。后续启动见第 2 节。实验终端继续使用 .pilot-venv，不用重新下载模型或数据。

### 实验环境检查

如果曾在 Miniconda 的 base 环境遇到 `All ufuncs must have type numpy.ufunc`，请在实验终端按上面的步骤新建独立环境。vLLM 继续使用原来的服务环境。重新登录时先切到 Puppeteer 目录，执行 `unset PYTHONPATH PYTHONHOME` 和 `source .pilot-venv/bin/activate`。可用以下命令检查解释器路径、数值库以及判题依赖。

```bash
python -c 'import sys,numpy,scipy,math_verify; from scipy.stats import t; from importlib.metadata import version; print(sys.executable,numpy.__version__,scipy.__version__,version("antlr4-python3-runtime"),t.ppf(.975,9))'
```

预期为独立环境中的 Python、NumPy 1.26.4、SciPy 1.14.1、ANTLR 4.9.3 和约 2.262。若三份 ModelScope 数据已经下载到 pilot/ms，直接执行 `python -m pilot prepare --modelscope`。若已有 pilot/data/manifest.json 及划分文件，可直接运行单元测试。无需重复下载已备好的模型。

两个下载命令可以合并成 `bash pilot/download.sh all`。默认模型目录为项目下的 models，可提前设置 `export MODEL_DIR=/data/models`，启动服务时保持一致。单独执行的完整 ModelScope 命令如下，和脚本二选一。

```bash
modelscope download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/Qwen3-4B-Instruct-2507
modelscope download Qwen/Qwen3-Embedding-8B --local-dir models/Qwen3-Embedding-8B

modelscope download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset --local-dir pilot/ms/math500
modelscope download math-ai/aime25 test.jsonl --repo-type dataset --local-dir pilot/ms/aime25
modelscope download AI-ModelScope/MATH-lighteval data/train-00000-of-00001.parquet --repo-type dataset --local-dir pilot/ms/math
python -m pilot prepare --modelscope
```

模型与数据来源为 [Qwen3-4B-Instruct-2507](https://modelscope.cn/models/Qwen/Qwen3-4B-Instruct-2507)、[Qwen3-Embedding-8B](https://modelscope.cn/models/Qwen/Qwen3-Embedding-8B)、[MATH-500](https://modelscope.cn/datasets/HuggingFaceH4/MATH-500)、[AIME 2025](https://modelscope.cn/datasets/math-ai/aime25)、[MATH train](https://modelscope.cn/datasets/AI-ModelScope/MATH-lighteval)。只下载训练集的合并分片，避免和分学科文件重复。三份文件在两边的 SHA-256 一致。若已有 pilot/raw 中的文件，可离线执行 `python -m pilot prepare`，缺文件时该命令使用固定版本的 Hugging Face 源。

训练集按题面去空白后的哈希去重并排除测试题。7500 条中排除 2 条重复和 4 条无法提取框内答案的样本。固定种子 2025 划分 6494 题训练与结构发现、500 题配对验证、500 题开发。最终评测独立保留 MATH-500 的 500 题及 AIME 2025 的 30 题。清单在 pilot/data/manifest.json。未做语义近重复检查，不能排除预训练污染。MATH 取最后一个完整框内答案做字符串匹配及 Math-Verify 等价判定，AIME 要求框内一至三位整数。无框、末框残缺、未处理的 FAIL 记错。符号、单位和多解题需要抽查。

## 2. 两台独立租用的服务器，每台 1 张 32 GB GPU

本地推送代码后，在服务器仓库根目录执行 `git pull --ff-only`。Git 忽略模型目录 `models/`、数据目录 `pilot/{ms,raw,data}/`、实验结果 `runs/` 和虚拟环境 `.pilot-venv/`。在原目录更新时可继续使用已有文件，无需重复下载。若依赖文件有改动，在实验环境重新执行 `python -m pip install -r pilot/requirements.txt`。更新运行中的服务代码后，重启相应服务以加载新版。

两台服务器各自准备第 1 节的环境、权重和数据，使用相同的代码版本与实验参数。两台机器可以不同时间开跑，无需互通端口或共享磁盘。每台只启动本机一张 GPU 上的两个服务，均使用 127.0.0.1 的 8100 和 8101 端口。a、b 指实验分组，和物理卡号无关。

**两台服务器各自的终端 1**。在 vLLM 环境和仓库根目录执行，权重在仓库外时先设置 MODEL_DIR。启动器默认使用唯一可见设备，未配置时用 0。若此前设置过双卡的 PILOT_GPUS 或 SHARED，请先清除。看到 `LOCAL GPU READY` 后保持运行。Ctrl+C 关闭本机两个服务。

```bash
unset PILOT_GPUS
python -m pilot.dual serve-one
```

**两台服务器各自的终端 2**。在仓库根目录进入实验环境。

```bash
unset PYTHONPATH PYTHONHOME SHARED
source .pilot-venv/bin/activate
```

| 机器 | 只在本机执行这一条 | 顺序 | 导出文件 |
|---|---|---|---|
| A | `bash pilot/run.sh quick runs/quick7 a` | Flat-GRPO 含结构验证 → Tree-Leaf | `runs/quick7/dev-a.json` |
| B | `bash pilot/run.sh quick runs/quick7 b` | Tree-GRPO 含结构验证和采样对比 → Puppeteer | `runs/quick7/dev-b.json` |

每个目录仅用于一次训练，请保留末尾的 a 或 b。日志为 `quick-a.log` 或 `quick-b.log`，终端也会显示进度。两边默认各方法训练 32 题，验证 32 题，开发评估 24 题，B 另用 8 题做采样对照。四条路径、最多五步、每次最多 1536 个生成 token。单个结构仍至少需要 20 道独立配对题。小样本只用于筛查。若需先离线验证，改用 `quick-smoke` 和新目录。

**本地合并**。从两台机器分别下载 dev-a.json 和 dev-b.json，放入本地仓库的 runs/quick7 目录。只需这两个文件，Git 不同步 runs。合并使用装有 NumPy 的本地 Python 环境，不需要 GPU、模型或原始对话。

```bash
python -m pilot.merge compare runs/quick7/dev-a.json runs/quick7/dev-b.json > runs/quick7/dev-merged.json
```

合并校验配置、数据哈希、题号和种子。tree-v-flat、credit 和 tree-v-puppeteer 都按无记忆的同题结果做配对比较，summaries 中保留各方法的记忆实验、验证和采样报告。两台服务器的硬件与负载可能不同，跨机器优先比 token 和正确率。B 上的 tree/probe.json 在同一台机器比较三种采样方式。

最终配置冻结后，A 运行 `bash pilot/run.sh quick-test runs/quick7 a`，B 运行 `bash pilot/run.sh quick-test runs/quick7 b`。将合并命令里的 dev 分别换为 math500 或 aime25。每台机器需保留各自的检查点和记忆库。

### 可选配置，同一台服务器有两张卡时使用

以下不带 a、b 参数的双卡命令只适用于同一台服务器。两台独立租用的机器使用上面的 serve-one 和分组命令。

**终端 A，vLLM 环境**。在 Puppeteer 目录启动两套服务。先加载两张卡各自的编码器，再启动各自的智能体，看到 `BOTH GPUS READY` 后保持终端开启。Ctrl+C 关闭本次启动的四个服务。

```bash
python -m pilot.dual serve
```

**终端 B，实验环境**。运行小规模开发实验，保留原始模型、温度、每题最多 5 步、4 条路径、每次最多生成 1536 token。每轮使用新的输出目录。

```bash
unset PYTHONPATH PYTHONHOME
source .pilot-venv/bin/activate
bash pilot/run.sh quick runs/quick7
```

| GPU | 本卡的两个模型服务 | 同一卡上依次执行 |
|---|---|---|
| 0 | agent 8100，embedding 8101 | Flat-GRPO 含记忆验证 → Tree-Leaf |
| 1 | agent 8200，embedding 8201 | Tree-GRPO 含记忆验证及固定策略采样比较 → Puppeteer |

两个队列同时运行，互不等待切换实验。只使用一套磁盘权重，每张卡各加载一份。默认尊重 CUDA_VISIBLE_DEVICES 的两张可用卡，可用 `PILOT_GPUS=0,1 python -m pilot.dual serve` 明确指定。实验客户端运行 CPU 路由，仅通过独立端口访问模型。同一层最多并发发出两个独立请求，按原始顺序记录边、奖励和用量。vLLM 动态批处理可能产生细微数值差异，必要时使用 WORKERS=1。

| 每个适用方法的预算 | 原 128 题示例 | quick |
|---|---:|---:|
| 训练与候选发现 | 128 | 32 |
| 独立配对验证题池 | 128 | 32 |
| 开发评估 | 64 | 24 |
| 固定路由采样对比 | 32 | 8 |
| 每种触发状态最多验证的候选 | 2 | 1 |
| 单个结构入库所需独立题数下限 | 20 | 20 |

先用 quick 看成本、截断、全错率、候选覆盖率及大幅效果。四组使用相同的随机划分前缀和路由初始化种子。与 128 题示例相比，训练题组数减少 75%，实际耗时还受平均解答长度、服务吞吐和验证触发次数影响。24 题开发集一题约 4.17 个百分点，8 题的采样比较也容易受长解答影响。不能用它确认小幅提升或质量等价。32 道验证题中，某个 FAIL 结构若只有 5 题触发，有效配对数就是 5，没有入库资格。先看 validation.json 的 n 和 extra_lcb，别因样本不足下调门槛。

在第三个终端执行 `tail -f runs/quick7/lane*-quick.log` 可以查看进度。完成后看 quick-seconds.txt 的实际秒数、tree/probe.json 的实测采样成本、dev-credit.json、dev-tree-v-puppeteer.json、dev-tree-v-flat.json 和两个记忆库各自的 validation.json 与 dev.json。

```bash
# 在已有服务上运行较大的复核实验，仍低于 128 题示例
TRAIN_N=64 VAL_N=64 DEV_N=32 PROBE_N=16 bash pilot/run.sh quick runs/confirm7

# 仅在设置锁定后运行。沿用该目录的检查点与冻结记忆库，完整评估 500+30 题
bash pilot/run.sh quick-test runs/confirm7

# 不需要任何服务的合成数据流程检查
bash pilot/run.sh quick-smoke runs/check7
```

**显存与备选方式**。半精度 4B 和 8B 的权重合计约 22–23 GiB，额外还需 CUDA 上下文、激活、KV 缓存和框架开销。双卡启动器将单卡 agent 与 embedding 的 [vLLM 显存比例](https://docs.vllm.ai/en/latest/configuration/engine_args/#gpu-memory-utilization) 分别设为 0.35、0.55，限制上下文 10240，关闭 CUDA Graph，agent 最多并发 2 条，embedding 为 1 条。可用 AGENT_MEM、EMBED_MEM 和 CONTEXT 调整。实际能否同卡运行取决于可用显存和 vLLM 版本。该配置未在真实 GPU 上测量显存或速度。

如果已按旧方式运行两个服务，或者单卡装不下两个模型，可以继续让两组实验共用原来的 8000/8001 服务。此时并行实验会共享推理资源。无需启动 dual serve。使用以下命令，最终测试同样加 SHARED=1。

```bash
SHARED=1 bash pilot/run.sh quick runs/shared7
```

### 共用服务的启动方式

在支持相应 CUDA 版本的 vLLM 环境中，两个终端分别运行以下命令。示例假设两张 GPU，各跑一个服务。新环境可按 [vLLM 安装指南](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) 安装，Embedding 使用 [pooling runner](https://docs.vllm.ai/en/latest/models/pooling_models/)。

```bash
CUDA_VISIBLE_DEVICES=0 bash pilot/serve.sh agent
CUDA_VISIBLE_DEVICES=1 bash pilot/serve.sh embed
```

也可以用一张显存足够的 GPU，在两个终端都指定 GPU 0，给每条命令分别追加 `--gpu-memory-utilization 0.35` 和 `--gpu-memory-utilization 0.55` 作为起点，按实际显存调整。默认上下文 16384，调大深度或单次输出上限后需检查上下文。已有服务时只需在运行实验的终端设置环境变量。

```bash
export AGENT_URL=http://127.0.0.1:8000/v1
export EMBED_URL=http://127.0.0.1:8001/v1
export AGENT_MODEL=Qwen/Qwen3-4B-Instruct-2507
export EMBED_MODEL=Qwen/Qwen3-Embedding-8B
export EMBED_DIM=4096
```

可选密钥用 AGENT_API_KEY 和 EMBED_API_KEY。两个服务分别需支持 chat/completions 和 embeddings，并返回 usage。缺 usage 或服务不可达会直接报错。只有显式使用 smoke 或 --mock 才使用模拟器。模型权重、显存占用和真实吞吐需在服务器验证。

## 3. 原有串行流程与单项实验（使用共用服务）

每个训练目录和每个评测 split 都只写一次，避免误覆盖。中断后保留逐题日志，当前不提供优化器断点续训。建议先做小规模联调，检查 boxed 输出、截断率和服务端 seed 行为。

```bash
# 离线功能检查，合成算术题和模拟 token，不能作为模型效果
bash pilot/run.sh smoke runs/smoke

# 真实服务联调，不访问最终测试集
python -m pilot train runs/pilot7 --method tree --seed 7 -n 8
python -m pilot probe runs/pilot7 -n 8
python -m pilot eval runs/pilot7 --split dev --single -n 8

# 四组初筛。可先根据联调实测 token 决定题数
TRAIN_N=128 VAL_N=128 DEV_N=64 PROBE_N=32 SEED=7 bash pilot/run.sh dev runs/s7

# 确认配置冻结之后，单独运行最终评测
bash pilot/run.sh test runs/s7
```

初筛会独立训练 puppeteer、flat、tree_leaf、tree。flat 和 tree 分别发现并验证自己的库。tree 额外做固定策略的采样对照、单模型和记忆类型消融。默认宽度 4、深度 5、每次最多生成 1536 token。可设置 WIDTH、DEPTH、MAX_TOKENS。将训练上限改为相同的 BUDGET 并把 TRAIN_N 设为 0 可复查等 agent token 的结果。预算在完整题组结束后检查，可能超出最后一组，实际花费以 training.json 为准。编码和验证成本另列。首次试跑应留意验证会对每个候选额外续跑两次。

只看结构记忆时可以单独跑以下流程。若第一次采样没有发现候选，应先查 fragments.jsonl 里的支持题数、入口优势和 FAIL 覆盖。用新的训练目录调整发现策略，保留独立确认数据，避免反复用同一验证集调阈值。

```bash
python -m pilot train runs/mem7 --method flat --seed 7 --support 3 --top 2 -n 128
python -m pilot validate runs/mem7 --min-pairs 20 -n 128
python -m pilot eval runs/mem7 --memory --by-type --single --split dev -n 64
```

正式比较建议至少 3 个种子。按相同题号和种子配对，先在题内平均再做 2000 次题级 bootstrap。报告中 mean 均为左减右，ci95 是百分位区间。训练种子间差异另看各目录，题级区间不能涵盖全部训练不确定性。AIME 每题占约 3.33 个百分点，报告答对题数和胜平负。

```bash
# 在三个运行目录均已完成 dev 后
python -m pilot compare --left runs/s{7,17,27}/tree --right runs/s{7,17,27}/tree_leaf --split dev
python -m pilot compare --left runs/s7/tree --right runs/s7/puppeteer --split dev
# 有入库结构才会生成 on 和 first
python -m pilot compare --left runs/s7/tree --left-mode on --right runs/s7/tree --right-mode first --split dev
```

## 4. 如何判断结果

| 要回答的问题 | 看哪个结果 | 判读 |
|---|---|---|
| 有没有可复用的结构 | flat 或 tree 下的 validation.json | n 是独立题数。lcb 为相对自由路由的单侧下界，extra_lcb 为相对只指定首个角色的下界。两者都为正才有更强的两步证据。检查 delta_ok、delta_tokens 和 aborted |
| 启用记忆后是否有用 | 同一检查点的 dev.json、math500.json、aime25.json | on_minus_off 看整体收益，on_minus_first 看第二步增益。另看 hit、repair 和 regular。空库标记 empty_bank_no_memory_test，不能据此宣称记忆无效 |
| 树是否真的省 | tree/probe.json | 相同冻结策略、题目、深度。tree_minus_flat 比较等叶子数的实测开销，tree_minus_puppeteer 检查相对原阈值分叉的净收益。agent_saving 为 1 减两组总 agent token 之比。leaves_matched 为假时不能声称同叶数节省 |
| 是否牺牲探索 | tree/probe.json 和各组 training.json | 同看 unique_routes、unique_answers、all_wrong、mixed_forks、sample_acc。共享前缀使叶子相关，不能把叶子当独立样本 |
| 更细的信用分配是否值得 | dev-credit.json，最终看对应测试文件 | tree 减 tree_leaf，两组只换优势算法，训练后轨迹自然会分化。sign_flip 只说明更新信号变了，需要冻结后单路径正确率或成本改善 |
| 收益是否来自树而非训练算法 | dev-tree-v-flat.json、compare | tree_leaf 与 flat 隔离采样，tree 与 tree_leaf 隔离信用。可再跑 --method reinforce，与 flat 共用独立采样来区分优化目标 |
| 路由本身有何问题 | 各 split 的 jsonl 和 single_minus_off | 查看 repeated、missing、stopped、truncated、fail_seen、false_alarm、recovered、spoiled。误报仅表示被批评的答案数值正确，推导仍可能有误。这些事件按所有题计算占比，history 可回查各角色原文 |

**先定标准再看测试。** 准确率差的置信区间跨 0，只能说证据不足。若主张省成本且质量可接受，应预先确定最大可接受掉点，并检查准确率差下界和 token 差上界。路由次数下降可能仅节约 encoder 开销，完整两步仍计两次 agent 调用。额外验证成本可用 validation.json 的 prompt + completion 除以开发集每题平均节省，估算要跑多少题才能摊平，若每题没有节省则没有对应的回本点。

## 5. 代码边界和上游风险

基于 [OpenBMB/ChatDev 的 puppeteer 分支快照](https://github.com/OpenBMB/ChatDev/tree/b24e6e6bd00bb04d317e0447cb7acb1e4973c83a)。从 REINFORCE_continuous.py 抽取 policy_core.py，两套入口共享原 512→128→32→softmax 网络、阈值选择和折扣回报。角色描述读取原 personas.jsonl。这里的 puppeteer 是数学受控适配版，不能当作论文原始分数复现。替换了编码器、智能体、奖励、可用动作和数学提交方式。保留 planning、reasoning、reflect、critique、modify、terminate，宽度 1 评测，提交最新有效答案，无外部工具或额外聚合器。

- 上游 inference/reasoning/path.py 的 split 已能复制前缀。只拿树和完全独立采样比较会高估相对上游的新增价值。原路由使用 2/角色数的阈值，无高分动作时无放回抽样。其实际行为分布与直接用 softmax 记下的概率可能不同。在本实验首步只有三个合法动作，阈值为 1/3，尤其要检查首步集中。保留该启发式为参照，GRPO 训练用有放回的掩码分布记录真实旧概率。
- 上游 agent_graph.py 按角色索引取对话，重复角色和分叉时应核对历史顺序。原 finalize_task 也会为未主动停止的路径补终止项。这里每个分支持有不可变有序历史，达到深度上限时不补 STOP 梯度，标准答案只在打分时使用。
- 训练成本分为实际 agent 的 prompt、completion 和独立的 encoder_tokens。cached 是服务商报告的缓存命中子集，不重复相加。没有按 GPU 时间换算。相同状态的编码在同题组内缓存。logical_tokens 是逐叶展开的路径总和，reuse 是对这棵树自身的核算，不能替代实跑对照。
- 固定树先采 G/2 个首步，每个首步再采两个后继，随后各自独立走到停止。宽度 4、每条都调满 5 次时，共调用 18 次，独立轨迹为 20 次。少 10% 的调用并不等价于少 10% 的 token。后面每个智能体仍重新读入历史。只共享一步刻意限制了预实验范围。
- 组内奖励为正确指示量乘以 1 减 penalty × min(路径 agent token / scale, 1)。默认 penalty=0.1，scale=24000，后者是归一化尺度和入库平均成本限值。flat 和 tree_leaf 用组内标准化叶回报。tree 在分叉处用其他兄弟的均值作基线，单子边借用其他根子树均值，共用组标准差。共享边按后代叶占比加权一次，GRPO 使用 0.2 裁剪、两次更新和熵正则，无参考策略 KL。全错组只有熵信号。
- 只挖同路径相邻的两个不同角色，排除终止。相同入口边和同一角色对只统计一次。只按执行前可见状态匹配，包括首步、草稿、FAIL 等，FAIL 后才算纠错。独立验证对每题每结构取首个合格快照，复用自由路径前缀，同步按深度设采样种子。候选数乘两个对照做 Bonferroni 校正，默认至少 20 道配对题。极少非零差值时 t 下界不稳，需看逐题 pairs.jsonl。
- 通过自由路由检验的结构可入库。每题在首个匹配状态执行下界最大的片段一次，第二步不合法则中止片段并交还路由。first 只固定首个动作。这个试验衡量规则触发下的复用价值，还不能证明模型已学会检索或选择宏动作。首步记忆可能遮住后续纠错，单列 repair 消融。
