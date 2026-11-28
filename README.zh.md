# 无需人类演示即可求解奥林匹克几何难题 (Solving Olympiad Geometry without Human Demonstrations)

[ [English](README.md) | **中文** ]

本仓库包含复现 **DDAR** 与 **AlphaGeometry** 所需的代码，这两款几何定理证明器均发表于 [Nature 2024](https://www.nature.com/articles/s41586-023-06747-5) 论文：

*<center>《无需人类演示即可求解奥林匹克几何难题》（"Solving Olympiad Geometry without Human Demonstrations"）。</center>*


</br>


<center>
<img alt="fig1" width="800px" src="fig1.svg">
</center>

**更新（2026 年 1 月）：** AlphaGeometry2 现已[正式发表](https://jmlr.org/papers/v26/25-1654.html)，其 DDAR 相关代码已发布于 [alphageometry2](https://github.com/google-deepmind/alphageometry2)。


## 依赖环境 (Dependencies)

下文介绍的操作说明均基于 Python 3.10.9，所有依赖包及其精确版本号均列于 `requirements.txt` 中。

本项目代码依赖于 `meliad`，该库未注册在 `pip` 官方索引中。请参阅下文说明手动安装 `meliad`。

注意：在未安装 `meliad` 与 `sentencepiece` 依赖的情况下，仍然可以独立运行 DDAR 符号求解器。

## 一键运行说明 (Run the instructions)

本 `README.md` 中的所有步骤均可通过以下命令一键执行：

```
bash run.sh
```

下文将对每一步操作进行详细拆解说明。

## 安装依赖、下载模型权重与词表 (Install dependencies, download weights and vocabulary)

建议在虚拟环境中完成安装：

```
virtualenv -p python3 .
source ./bin/activate
pip install --require-hashes -r requirements.txt
```

下载预训练模型权重与词表：

```
bash download.sh
DATA=ag_ckpt_vocab
```

最后，由于 `meliad` 未在 `pip` 注册，需单独克隆安装：

```
MELIAD_PATH=meliad_lib/meliad
mkdir -p $MELIAD_PATH
git clone https://github.com/google-research/meliad $MELIAD_PATH
export PYTHONPATH=$PYTHONPATH:$MELIAD_PATH
```

## 配置通用参数标志 (Set up common flags)

在运行 Python 脚本之前，先配置若干常用命令行标志（Flags）。符号推理引擎需要几何定义与演绎推理规则才能运行，这些定义与规则分别保存在 `defs.txt` 和 `rules.txt` 两个文本文件中：

```shell
DDAR_ARGS=(
  --defs_file=$(pwd)/defs.txt \
  --rules_file=$(pwd)/rules.txt \
);
```

接下来定义与证明搜索（Proof Search）相关的参数。为复现下文的简单示例，此处采用轻量级搜索参数配置：

```shell
BATCH_SIZE=2
BEAM_SIZE=2
DEPTH=2

SEARCH_ARGS=(
  --beam_size=$BEAM_SIZE
  --search_depth=$DEPTH
)
```

**注意：** 论文中的完整实验结果可通过在 Methods 章节中所述的参数设置复现：
`BATCH_SIZE=32`，`BEAM_SIZE=512`，`DEPTH=16`。
如需在 IMO 竞赛时间限制内完成求解，则需如 Extended Data - Figure 1 所示配备 4 张 V100 GPU 与 250 个 CPU 工作进程。
另请注意，为消除内部基础设施依赖并提升代码可读性，本开源实现已剥离了其他内存/速度优化模块。

假设下载的模型检查点与词表已存放于 `DATA` 目录，且已安装的 `meliad` 源码位于 `MELIAD_PATH`。遵循 `meliad` 规范，本项目使用 `gin` 库管理模型配置。现定义语言模型（LM）相关的参数标志：

```shell
LM_ARGS=(
  --ckpt_path=$DATA \
  --vocab_path=$DATA/geometry.757.model
  --gin_search_paths=$MELIAD_PATH/transformer/configs,$(pwd) \
  --gin_file=base_htrans.gin \
  --gin_file=size/medium_150M.gin \
  --gin_file=options/positions_t5.gin \
  --gin_file=options/lr_cosine_decay.gin \
  --gin_file=options/seq_1024_nocache.gin \
  --gin_file=geometry_150M_generate.gin \
  --gin_param=DecoderOnlyLanguageModelGenerate.output_token_losses=True \
  --gin_param=TransformerTaskConfig.batch_size=$BATCH_SIZE \
  --gin_param=TransformerTaskConfig.sequence_length=128 \
  --gin_param=Trainer.restore_state_variables=False
);
```

**提示：** 在未定义 `SEARCH_ARGS` 与 `LM_ARGS` 的情况下，依然可以独立运行 DDAR 求解器。此时只需在 `alphageometry.py` 中注释掉对 `lm_inference` 模块的导入即可。

## 运行 DDAR 求解器 (Run DDAR)

脚本通过从文本文件中读取题目列表，并根据题目名称求解指定几何题。上述两项信息通过 `--problems_file` 与 `--problem_name` 参数传入，并设置 `--mode=ddar` 以指定使用 DDAR 求解器。

以下示例展示了使用 DDAR 求解 IMO 2000 第一题（IMO 2000 P1）：

```shell
python -m alphageometry \
--alsologtostderr \
--problems_file=$(pwd)/imo_ag_30.txt \
--problem_name=translated_imo_2000_p1 \
--mode=ddar \
"${DDAR_ARGS[@]}"
```

预期输出如下所示：

```shell
graph.py:468] translated_imo_2000_p1
graph.py:469] a b = segment a b; g1 = on_tline g1 a a b; g2 = on_tline g2 b b a; m = on_circle m g1 a, on_circle m g2 b; n = on_circle n g1 a, on_circle n g2 b; c = on_pline c m a b, on_circle c g1 a; d = on_pline d m a b, on_circle d g2 b; e = on_line e a c, on_line e b d; p = on_line p a n, on_line p c d; q = on_line q b n, on_line q c d ? cong e p e q
ddar.py:41] Depth 1/1000 time = 1.7772269248962402
ddar.py:41] Depth 2/1000 time = 5.63526177406311
ddar.py:41] Depth 3/1000 time = 6.883412837982178
ddar.py:41] Depth 4/1000 time = 10.275688409805298
ddar.py:41] Depth 5/1000 time = 12.048273086547852
alphageometry.py:190]
==========================
 * From theorem premises:
A B G1 G2 M N C D E P Q : Points
AG_1 ⟂ AB [00]
BA ⟂ G_2B [01]
G_2M = G_2B [02]
G_1M = G_1A [03]

...
[log omitted]
...

036. ∠QEB = ∠(QP-EA) [46] & ∠(BE-QP) = ∠AEP [55] ⇒  ∠EQP = ∠QPE [56]
037. ∠PQE = ∠EPQ [56] ⇒  EP = EQ

==========================
```

输出内容首先列出用到的相关已知条件（premises），随后给出逐步构建完整证明的推理步骤。所有谓词均带有编号，用于追踪其是如何从前提推导而来的，从而确保每一步证明都有据可依。

**提示：** 额外传入 `--out_file=path/to/output/text/file.txt` 参数可将证明过程保存至指定文本文件。

对 `imo_ag_30.txt` 中的全部题目运行 DDAR，将解出其中 14 道题，与论文 Table 1 报告的数据一致。

## 运行 AlphaGeometry 求解器 (Run AlphaGeometry)

作为基础示例，下面从 `--problem_file=examples.txt` 加载 `--problem_name=orthocenter`（垂心问题）。本次传入 `--mode=alphageometry` 以启用 AlphaGeometry 神经符号求解器，并携带 `SEARCH_ARGS` 与 `LM_ARGS` 参数：

```shell
python -m alphageometry \
--alsologtostderr \
--problems_file=$(pwd)/examples.txt \
--problem_name=orthocenter \
--mode=alphageometry \
"${DDAR_ARGS[@]}" \
"${SEARCH_ARGS[@]}" \
"${LM_ARGS[@]}"
```

预期输出如下所示：

```shell
...
[log omitted]
...
training_loop.py:725] Total parameters: 152072288
training_loop.py:739] Total state size: 0
training_loop.py:492] Training loop: creating task for mode beam_search

graph.py:468] orthocenter
graph.py:469] a b c = triangle a b c; d = on_tline d b a c, on_tline d c a b ? perp a d b c
ddar.py:41] Depth 1/1000 time = 0.009987592697143555 branch = 4
ddar.py:41] Depth 2/1000 time = 0.00672602653503418 branch = 0
alphageometry.py:221] DD+AR failed to solve the problem.
alphageometry.py:457] Depth 0. There are 1 nodes to expand:
alphageometry.py:460] {S} a : ; b : ; c : ; d : T a b c d 00 T a c b d 01 ? T a d b c {F1} x00
alphageometry.py:465] Decoding from {S} a : ; b : ; c : ; d : T a b c d 00 T a c b d 01 ? T a d b c {F1} x00
...
[log omitted]
...
alphageometry.py:470] LM output (score=-1.102287): "e : C a c e 02 C b d e 03 ;"
alphageometry.py:471] Translation: "e = on_line e a c, on_line e b d"

alphageometry.py:480] Solving: "a b c = triangle a b c; d = on_tline d b a c, on_tline d c a b; e = on_line e a c, on_line e b d ? perp a d b c"
graph.py:468]
graph.py:469] a b c = triangle a b c; d = on_tline d b a c, on_tline d c a b; e = on_line e a c, on_line e b d ? perp a d b c
ddar.py:41] Depth 1/1000 time = 0.021120786666870117
ddar.py:41] Depth 2/1000 time = 0.033370018005371094
ddar.py:41] Depth 3/1000 time = 0.04297471046447754
alphageometry.py:140]
==========================
 * From theorem premises:
A B C D : Points
BD ⟂ AC [00]
CD ⟂ AB [01]

 * Auxiliary Constructions:
E : Points
E,B,D are collinear [02]
E,C,A are collinear [03]

 * Proof steps:
001. E,B,D are collinear [02] & E,C,A are collinear [03] & BD ⟂ AC [00] ⇒  ∠BEA = ∠CED [04]
002. E,B,D are collinear [02] & E,C,A are collinear [03] & BD ⟂ AC [00] ⇒  ∠BEC = ∠AED [05]
003. A,E,C are collinear [03] & E,B,D are collinear [02] & AC ⟂ BD [00] ⇒  EC ⟂ EB [06]
004. EC ⟂ EB [06] & CD ⟂ AB [01] ⇒  ∠(EC-BA) = ∠(EB-CD) [07]
005. E,C,A are collinear [03] & E,B,D are collinear [02] & ∠(EC-BA) = ∠(EB-CD) [07] ⇒  ∠BAE = ∠CDE [08]
006. ∠BEA = ∠CED [04] & ∠BAE = ∠CDE [08] (Similar Triangles)⇒  EB:EC = EA:ED [09]
007. EB:EC = EA:ED [09] & ∠BEC = ∠AED [05] (Similar Triangles)⇒  ∠BCE = ∠ADE [10]
008. EB:EC = EA:ED [09] & ∠BEC = ∠AED [05] (Similar Triangles)⇒  ∠EBC = ∠EAD [11]
009. ∠BCE = ∠ADE [10] & E,C,A are collinear [03] & E,B,D are collinear [02] & ∠EBC = ∠EAD [11] ⇒  AD ⟂ BC
==========================

alphageometry.py:505] Solved.
```

**注意：** 点 `H` 会被自动重命名为 `D`，这是因为语言模型在合成几何题上训练时点名均按字母顺序排列，因此在测试推理阶段也预期保持相同命名习惯。

**注意：** 在本开源版本的 AlphaGeometry 实现中，已移除了所有依赖内部基础设施的优化，例如多 GPU 并行模型推理、多 CPU 并行 DDAR、语言模型与 DDAR 异步并行执行、跨题目共享 CPU 工作进程池等；同时也精简了部分内存/速度优化与代码抽象，以优先保证代码的清晰可读性。

从上述输出可以看出，DDAR 最初未能直接解出该题。随后语言模型提出了两条辅助点构造方案（因为设置了 `BATCH_SIZE=2`）：

* `e = eqdistance e c a b, eqdistance e b a c`，即将点 `E` 构造为圆（圆心 `C`，半径 `AB`）与圆（圆心 `B`，半径 `AC`）的交点，该构造方案得分为 `-1.186`。
* `e = on_line e a c, on_line e b d`，即将点 `E` 构造为直线 `AC` 与直线 `BD` 的交点。该构造方案的得分（`-1.102287`）高于前者。

由于第二种辅助构造得分更高，DDAR 优先尝试了第二种构造并立即找到了证明解。证明搜索随之终止，无需进入第二轮迭代。

## 实验结果 (Results)

在尝试复现论文中报告的 AlphaGeometry 评测指标前，请先确保通过内置测试套件的所有单元测试：

```
bash run_tests.sh
```

**注意：** 据 [Issues#14](https://github.com/google-deepmind/alphageometry/issues/14) 反馈，尽管束搜索（beam）生成的最高分辅助构造结果一致，但不同用户环境下语言模型输出的得分数值可能会有细微差异。

随后，按下方表格传入对应的 `--problem_file`（列）与 `--mode`（行）参数并遍历所有题目，即可获得如下解题数量结果：

<center>

<b>成功求解题目数量：</b>

|          | `imo_ag_30.txt`  | `jgex_ag_231.txt` |
|----------|------------------|-------------------|
| `ddar`   | 14               | 198               |
| `alphageometry`     | 25               | 228               |

</center>

## 源码结构说明 (Source code description)

本仓库包含运行求解器所需的 Python 模块/脚本以及脚本执行必需的资源文件。下方列出了各文件及其功能说明：

| 文件名 | 功能说明 |
|------------------------|------------------------------------------------------------------------------------|
| `geometry.py`          | 实现证明状态图中的几何节点（点 `Point`、线 `Line`、圆 `Circle` 等）。 |
| `numericals.py`        | 实现动态几何环境中的数值计算引擎。 |
| `graph_utils.py`       | 实现证明状态图的实用辅助工具函数。 |
| `graph.py`             | 实现证明状态图核心数据结构。 |
| `problem.py`           | 实现表示题目已知前提、结论以及有向无环图（DAG）节点的类。 |
| `dd.py`                | 实现演绎数据库（DD）及其回溯追踪。 |
| `ar.py`                | 实现代数推理（AR）及其回溯追踪。 |
| `trace_back.py`        | 实现递归回溯与依赖差异分析算法。 |
| `ddar.py`              | 实现 DD+AR 联合符号推理引擎。 |
| `beam_search.py`       | 实现基于 JAX 的语言模型束搜索（Beam Decoding）。 |
| `models.py`            | 实现 Transformer 模型架构。 |
| `transformer_layer.py` | 实现 Transformer 网络层。 |
| `decoder_stack.py`     | 实现 Transformer 解码器堆叠结构。 |
| `lm_inference.py`      | 实现已训练语言模型的推理与解码接口。 |
| `alphageometry.py`     | 主入口脚本，负责加载题目、调用 DD+AR 或 AlphaGeometry 求解器并输出证明过程。 |
| `pretty.py`            | 对求解器输出的证明过程进行格式化美化排版。 |
| `*_test.py`            | 对应模块各自的单元测试文件。 |
| `download.sh`          | 用于下载模型检查点与语言模型词表的脚本。 |
| `run.sh`               | 一键顺序执行 README 中所有操作说明的脚本。 |
| `run_tests.sh`         | 用于执行完整测试套件的脚本。 |


资源文件：

| 资源文件名 | 功能说明 |
|------------------------|------------------------------------------------------------------------------------|
| `defs.txt`             | 各类几何作图动作的定义文件。 |
| `rules.txt`            | 供 DD 使用的几何演绎推理规则集。 |
| `geometry_150M_generate.gin`| 基于 `meliad` 实现的语言模型 Gin 配置文件。 |
| `imo_ag_30.txt`        | IMO-AG-30 基准测试题目集。 |
| `jgex_ag_231.txt`      | JGEX-AG-231 基准测试题目集。 |



## 引用格式 (Citing this work)

```bibtex
@Article{AlphaGeometryTrinh2024,
  author  = {Trinh, Trieu and Wu, Yuhuai and Le, Quoc and He, He and Luong, Thang},
  journal = {Nature},
  title   = {Solving Olympiad Geometry without Human Demonstrations},
  year    = {2024},
  doi     = {10.1038/s41586-023-06747-5}
}
```

## 致谢 (Acknowledgements)

本研究由 Google Brain 团队（现 Google DeepMind）与纽约大学（New York University）计算机科学系联合完成。
衷心感谢 Rif A. Saurous、Denny Zhou、Christian Szegedy、Delesley Hutchins、Thomas Kipf、Hieu Pham、Petar Veličković、Debidatta Dwibedi、Kyunghyun Cho、Lerrel Pinto、Alfredo Canziani、Thomas Wies、He He 研究团队、Evan Chen（美国 IMO 国家队教练）、Mirek Olsak、Patrik Bak 以及《Nature》的三位审稿人所提供的宝贵帮助与支持。

AlphaGeometry 代码使用了或参考了以下独立的开源库与软件包：

*   [Abseil](https://github.com/abseil/abseil-py)
*   [JAX](https://github.com/google/jax/)
*   [matplotlib](https://matplotlib.org/)
*   [NumPy](https://numpy.org)
*   [SciPy](https://scipy.org)
*   [TensorFlow](https://github.com/tensorflow/tensorflow)
*   [Meliad](https://github.com/google-research/meliad)
*   [Flax](https://github.com/google/flax)
*   [Gin](https://github.com/google/gin-config)
*   [T5](https://github.com/google-research/text-to-text-transfer-transformer)
*   [SentencePiece](https://github.com/google/sentencepiece)



由衷感谢上述所有项目的贡献者与维护者！


## 免责声明 (Disclaimer)

本项目并非 Google 官方支持的产品。

本科研代码按“原样”（"as-is"）向广大研究社区提供。Google 不承诺以任何方式维护或支持本代码。

## 代码许可证 (Code License)

Copyright 2023 DeepMind Technologies Limited

所有软件代码均采用 Apache 2.0 许可证（Apache License, Version 2.0）授权；除遵守 Apache 2.0 许可证外，不得使用本文件。您可以在以下地址获取 Apache 2.0 许可证副本：
https://www.apache.org/licenses/LICENSE-2.0

所有其他非软件材料均采用知识共享署名 4.0 国际许可协议（CC-BY）授权。您可以在以下地址获取 CC-BY 许可协议副本：
https://creativecommons.org/licenses/by/4.0/legalcode

除非适用法律要求或书面同意，依据 Apache 2.0 或 CC-BY 协议分发的所有软件和材料均按“原样”提供，不附带任何明示或暗示的担保或条件。关于权限及限制的具体条款，请参阅相应许可证文本。

## 模型参数许可证 (Model Parameters License)

AlphaGeometry 模型检查点与词表均依据知识共享署名 4.0 国际许可协议（CC BY 4.0）开放提供。详情请参阅：
https://creativecommons.org/licenses/by/4.0/legalcode

---

> **社区翻译免责声明**：本文档为开源社区提供的中文翻译版，仅供参考与学习交流。如翻译内容与英文原文存在出入，请以原版英文 [README.md](README.md) 为准。
