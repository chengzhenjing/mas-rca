# Ours 停止阈值与最大轮数：训练＋验证联合网格实验

## 1. 当前结论

按“训练集与最新验证集合并后的单故障 exact accuracy 最高”规则，唯一最高配置为：

```json
{
  "max_rounds": 4,
  "epsilon": 0.075,
  "max_steps": 6,
  "max_team_size": 3,
  "stop_rule": "delta",
  "tau": 0.8,
  "force_rounds": false
}
```

| 数据 | 正确数／案例数 | exact accuracy |
|---|---:|---:|
| 原训练集单故障 | 35／81 | 43.21% |
| 最新验证集单故障 | 0／16 | 0.00% |
| 训练＋验证联合单故障 | **35／97** | **36.08%** |
| 最新测试集 | 真实在线运行中 | 待运行完成后填写 |

联合平均诊断轮数为 3.693。测试集不参与网格搜索或配置选择。`vanilla_mas` 仍保持固定三轮，不随 ours 的调参结果改变。

本轮按最新要求只报告网格准确率，不进行 Pareto 或 bootstrap 分析。旧版三轮实验文档中的相应分析不作为本轮选参依据。

## 2. 数据与真实轨迹

| 数据 | 案例数 | 真实运行方式 | 用途 |
|---|---:|---|---|
| 原训练集 | 85＝81 单故障＋4 双故障 | qwen3.8-flash 强制真实五轮，85／85 完成、0 失败 | 100 组完整网格 |
| 最新验证集 | 16 单故障 | qwen3.8-flash 强制真实五轮，16／16 完成、0 失败 | 仅回放训练阶段允许的 22 个候选 |
| 最新测试集 | 55＝52 单故障＋3 双故障 | 冻结配置后的真实非强制在线运行 | 最终准确率 |

训练轨迹保存了每例五轮答案。340 个非最终轮停止决策全部按原始候选身份与 `delta_hat` 重算，不一致数为 0。验证集第 1～5 轮逐轮正确数均为 0，因此验证准确率为 0／16；这是实际轨迹结果，不是缺失数据。

训练集五轮轨迹从**零初始记忆**开始：每个案例独立运行，不加载其他训练案例的记忆，结束后只生成该案例自己的 1 条记忆。因此，训练集 35／81 是零初始记忆轨迹的停止轮回放结果。

最新验证集和测试集则加载冻结共享记忆 `memory_snapshots/qwen3.8-flash_train85_v1`，并在各自独立副本上运行，禁止案例间串写。该快照的 `memory.json` SHA-256 为：

```text
a4902bf9f46abb1eed94173aed906f28e96c11b5f5b8188e9300d7bb776e8b3b
```

按实验要求，训练轨迹沿用原 85 例计划，验证和测试使用最新划分。训练、验证的初始记忆条件不同，其准确率不能解释为纯粹的数据集泛化差异。由于最新验证／测试案例可能与原记忆构建集重叠，本实验也不能宣称是严格无重叠的 held-out 记忆评估。

## 3. 评分与停止规则

单故障在有组件真值时要求 component、system_level、fault_type 全部正确；无组件真值时要求 system_level 和 fault_type 正确。双故障采用一对一匹配后的 root-cause exact set，并在最终测试汇总中另报 F1。

对每个配置 `(R, ε)`，从第一轮重新扫描已保存轨迹：

```text
low_gain = delta_hat < ε
当前轮出现 low_gain 即提前停止，不要求 top-1 不变
same_top1 与连续低收益计数仅保留为轨迹分析字段
达到 R 时按轮数预算停止
```

回放评分取停止轮次的 workspace top-1。训练／验证回放用于选参；最终测试则重新执行完整非强制在线流程并包含最终裁决，不把回放分数当作在线准确率。

## 4. 网格设计与选择规则

完整训练网格为：

```text
R ∈ {1, 2, 3, 4, 5}
ε ∈ {0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25,
     0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00}
```

合计 `5 × 20 = 100` 组。ε 不局限于 0.30 以内：`delta_hat` 是归一化收益，合法阈值范围为 `[0,1]`；扩展到 1.00 可检查更高阈值导致的提前停止，避免把搜索边界误当作最优点。ε=0 对应严格 `delta_hat < 0` 不触发低收益停止，ε=1 则允许除恰好满收益外的低收益计数。

训练阶段先完成全部 100 组，再按预先实现的候选准入规则得到 22 个验证候选。最终只在训练允许候选中最大化训练＋验证的单故障 exact accuracy，保留所有严格并列最高者用于测试。本次只有一个最高配置，无并列。

该“最优”仅指所声明离散网格、轨迹和联合准确率目标下的最优，不是连续参数空间的全局最优证明。

## 5. 联合网格结果

| 配置 | 训练单故障 | 验证单故障 | 联合单故障 | 联合均轮数 |
|---|---:|---:|---:|---:|
| **R=4，ε=0.075** | **35／81** | **0／16** | **35／97＝36.08%** | 3.693 |
| R=2，ε=0 | 32／81 | 0／16 | 32／97＝32.99% | 2.000 |
| R=2，ε=0.300 | 32／81 | 0／16 | 32／97＝32.99% | 2.000 |
| R=3，ε=0.175 | 32／81 | 0／16 | 32／97＝32.99% | 2.564 |

训练集最高正确数从两轮配置的 32 增至四轮配置的 35，说明第四轮在训练轨迹上新增净正确案例；验证轨迹没有新增正确案例。该结果支持按当前目标选择 `(4, 0.075)`，但不支持宣称验证集提升或统计显著性。

其余固定参数没有调优：`max_steps=6`、`max_team_size=3` 是与基线对齐的控制变量；`tau=0.8` 和连续低收益次数 2 保持算法原设定。

## 6. TTA、token 与诊断轮数

选定配置的回放轮数与当前测试在线效率如下。测试仍有 2 例失败、12 例未完成，因此测试行是 41 个已完成单故障案例的临时统计，不是最终 55 例结果。

| 数据／口径 | 单故障准确率 | 平均诊断轮数 | 平均 TTA（秒） | 平均输入 token／题 | 平均输出 token／题 | 平均总 token／题 |
|---|---:|---:|---:|---:|---:|---:|
| 训练：停止轮 top-1 回放 | 35／81＝43.21% | 3.679 | 不适用 | 不适用 | 不适用 | 不适用 |
| 验证：停止轮 top-1 回放 | 0／16＝0.00% | 3.875 | 不适用 | 不适用 | 不适用 | 不适用 |
| 测试：真实在线，当前 41 例 | 32／41＝78.05% | 3.390 | 728.64 | 304,995.73 | 62,548.88 | **367,544.61** |

训练／验证回放没有保存可将最终裁决和每次模型调用无歧义切分到停止前缀的时间戳，因此不把完整五轮成本伪装成选定配置的在线成本。其实际**强制五轮轨迹生成成本**另列如下，仅用于复现实验开销：

| 轨迹生成 | 轮数 | 平均 TTA（秒） | 平均输入 token／题 | 平均输出 token／题 | 平均总 token／题 |
|---|---:|---:|---:|---:|---:|
| 训练 81 个单故障 | 5.000 | 984.98 | 454,240.77 | 74,023.06 | 528,263.83 |
| 最新验证 16 个单故障 | 5.000 | 1,133.47 | 567,029.19 | 99,772.94 | 666,802.13 |

当前测试在线结果按可观测性分层：

| 分层 | 正确数 | 平均轮数 | 平均 TTA（秒） | 平均总 token／题 |
|---|---:|---:|---:|---:|
| full，21 例 | 16／21＝76.19% | 3.333 | 697.82 | 368,006.14 |
| no_trace，20 例 | 16／20＝80.00% | 3.450 | 760.99 | 367,060.00 |

测试当前停止轮数分布为：2 轮 8 例、3 轮 9 例、4 轮 24 例。最终 55 例完成后，`accuracy_summary.json` 会使用同一套字段重新生成最终统计。

## 7. 复现入口与产物

```bash
# 原训练集真实五轮轨迹（按冻结原计划）
venv/bin/python scripts/run_extended_round_traces.py --split train \
  --plan-root aiopslab/data/results/paper_experiments/extended_round_traces/plan_snapshot/train \
  --expected-cases 85 \
  --output-root aiopslab/data/results/paper_experiments/extended_round_traces/train/qwen3.8-flash

# 最新验证集真实五轮轨迹
venv/bin/python scripts/run_extended_round_traces.py --split validation \
  --plan-root aiopslab/data/results/paper_experiments/extended_round_traces/plan_snapshot/latest/validation \
  --expected-cases 16 \
  --output-root aiopslab/data/results/paper_experiments/extended_round_traces/validation_latest/qwen3.8-flash

# 训练 100 组网格及训练允许候选
venv/bin/python scripts/tune_extended_stop_hyperparameters.py --split train

# 最新验证集候选回放
venv/bin/python scripts/tune_extended_stop_hyperparameters.py --split validation \
  --candidates aiopslab/data/results/paper_experiments/hyperparameter_tuning_extended/train/selection.json

# 训练＋验证联合准确率选参
venv/bin/python scripts/select_joint_accuracy_configuration.py \
  --results aiopslab/data/results/paper_experiments/hyperparameter_tuning_extended

# 冻结配置后的最新测试集真实在线运行
venv/bin/python scripts/run_online_stop_evaluation.py --split test \
  --plan-root aiopslab/data/results/paper_experiments/extended_round_traces/plan_snapshot/latest/test \
  --expected-cases 55 --epsilon 0.075 --max-rounds 4 \
  --output-root aiopslab/data/results/paper_experiments/test_online/latest/qwen3.8-flash_epsilon0.075_rounds4

# 测试完整结束后汇总准确率和效率
venv/bin/python scripts/summarize_online_accuracy.py \
  --status aiopslab/data/results/paper_experiments/test_online/latest/qwen3.8-flash_epsilon0.075_rounds4/status.json \
  --expected-cases 55

# 运行中生成明确标记为 complete=false 的临时统计
venv/bin/python scripts/summarize_online_accuracy.py \
  --status aiopslab/data/results/paper_experiments/test_online/latest/qwen3.8-flash_epsilon0.075_rounds4/status.json \
  --expected-cases 55 --allow-incomplete

# 强制五轮轨迹生成成本（不是选定配置的在线成本）
venv/bin/python scripts/summarize_trace_costs.py \
  --status aiopslab/data/results/paper_experiments/extended_round_traces/train/qwen3.8-flash/status.json \
  --expected-cases 85
venv/bin/python scripts/summarize_trace_costs.py \
  --status aiopslab/data/results/paper_experiments/extended_round_traces/validation_latest/qwen3.8-flash/status.json \
  --expected-cases 16
```

关键产物：

- `hyperparameter_tuning_extended/train/grid_results.{json,csv,md}`：100 组训练网格。
- `hyperparameter_tuning_extended/train/selection.json`：22 个验证候选。
- `hyperparameter_tuning_extended/validation/grid_results.{json,csv,md}`：最新验证回放。
- `hyperparameter_tuning_extended/joint_selection.json`：联合选择规则和完整排序。
- `test_online/latest/qwen3.8-flash_epsilon0.075_rounds4/status.json`：测试真实运行状态。
- `test_online/latest/qwen3.8-flash_epsilon0.075_rounds4/accuracy_summary.json`：完成后的最终准确率汇总。
