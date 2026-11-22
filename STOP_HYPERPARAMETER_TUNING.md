# Ours 边际收益停止阈值与最大轮数：训练／验证实验论证

## 1. 最终结论

将 **ours** 的默认配置调整为：

```json
{
  "max_rounds": 2,
  "max_steps": 6,
  "max_team_size": 3,
  "stop_rule": "delta",
  "epsilon": 0.125,
  "tau": 0.8,
  "force_rounds": false
}
```

实验真正支持的是 **`max_rounds=2` 的预算—准确率折中**。`epsilon=0.125` 是预先声明的“等效平台中点”约定，不是被独立识别出的唯一最优值：当前停止规则要求同一 top-1 连续两轮低收益才停止，而第二轮会先检查轮数上限，所以在 `max_rounds=2` 下，所扫描的所有 ε 都得到完全相同的停止点。也就是说，两轮配置下边际收益规则实际不触发提前退出。

**vanilla_mas 仍默认固定三轮**，没有用 ours 的调参结果改变基线预算。

## 2. 数据、真实运行与信息隔离

| 数据 | 案例数 | 运行方式 | 用途 |
|---|---:|---|---|
| 训练集 | 85：81 单故障＋4 双故障 | 已有 qwen3.8-flash 真实强制三轮轨迹 | 33 组网格扫描与候选选择 |
| 验证集轨迹 | 28：27 单故障＋1 双故障 | 新生成 qwen3.8-flash 真实强制三轮轨迹 | 仅评估训练阶段允许的 20 组候选 |
| 验证集在线确认 | 同一 28 例 | 新生成真实非强制两轮完整流程，执行最终裁决 | 确认选定配置的端到端表现 |

- 验证集两轮完整在线运行：**28／28 成功，0 失败**；所有案例实际运行两轮。
- 验证集强制三轮运行：**28／28 成功，0 失败**。
- 每个验证案例独立复制同一份 85 案例训练记忆，禁止案例间串写。
- 冻结训练记忆 `memory.json` 在验证运行前后的 SHA-256 均为 `a4902bf9f46abb1eed94173aed906f28e96c11b5f5b8188e9300d7bb776e8b3b`。
- 测试集没有用于加载轨迹、网格搜索、候选选择或在线确认。验证集参与了最终选择，因此后续测试集只能用于冻结配置后的最终评估。

## 3. 评分与回放定义

### 单故障

有组件真值时，component、system_level、fault_type 全部正确才记为 exact diagnosis；真值不含组件时，只要求 system_level 和 fault_type 正确。数据中有 6 个训练案例、2 个验证案例属于后者。评分口径修正前后，最终候选没有变化。

### 双故障

使用一对一最优匹配后的 root-cause exact set 作为主指标，同时报告集合 F1。训练只有 4 例、验证只有 1 例，因此双故障结果只作描述，不主导参数选择。

### 已观测前缀回放

对每个 episode 重新扫描：

```text
low_gain = delta_hat < epsilon
streak = 同一 top-1 时累加低收益次数；top-1 改变或收益不低时重置
streak >= 2 时停止；达到 max_rounds 时按预算停止
```

没有复用旧 `epsilon=0.175` 下保存的 `low_gain_streak`。训练 170 个、验证 56 个已保存 Stop/Adjust 判断的候选身份、`same_top1` 和连续低收益计数均被重新计算，**不一致数为 0**。

回放评分使用该轮 workspace top-1；双故障使用该轮按原 `tau=0.8` 得到的根因集合。它精确重建停止谓词，但不重新执行最终裁决，也不会生成停止后的另一条轨迹。因此另外进行了真实非强制在线确认。

## 4. 预先声明的搜索空间与选择规则

搜索空间：

```text
max_rounds ∈ {1, 2, 3}
epsilon ∈ {0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30}
```

另用观测到的 `delta_hat` 边界做精确敏感性检查，但不从这些边界中事后挑选主推荐值。

训练阶段先找最高单故障 exact accuracy，计算 `SE=sqrt(p(1-p)/81)`，保留距最佳准确率不超过 1 SE 的配置；然后优先平均轮数更少，再优先正确率更高，最后取等效 ε 平台中点。另保留“纯准确率最高”配置，避免稳健简化规则掩盖准确率收益。

验证阶段只允许默认配置、训练纯准确率候选、训练稳健候选参与最终选择；其余训练入围配置只做敏感性分析。三者中再次使用验证集 1 SE 规则，再优先较少轮数。配对 bootstrap 使用 20,000 次重采样、episode 为重采样单位、seed `20261122`；准确率对照同时给出精确 McNemar 检验。

### 4.1 离散优化问题

令 `θ=(R,ε)`，搜索集合为上述 33 个格点。对配置 θ 定义：

- `A(θ)`：单故障 exact diagnosis accuracy，越大越好；
- `R(θ)`：平均诊断轮数，越小越好；
- `T(θ)`：平均前缀工具调用数，越小越好。

不人为设定“一个正确案例值多少轮”的效用权重，而采用统计非劣约束下的多目标选择：

```text
p* = maxθ A(θ)
SE* = sqrt(p* (1-p*) / 81)
Θeligible = {θ : A(θ) >= p* - SE*}
θrobust = arg minθ∈Θeligible R(θ)，再最大化 A(θ)，最后取等效平台中点
```

### 4.2 Pareto 支配与穷举算法

若配置 θᵢ 的准确率不低于 θⱼ，且轮数、工具调用均不高于 θⱼ，并至少一项严格更好，则 θᵢ **Pareto 支配** θⱼ。Pareto 前沿是不被任何其他格点支配的配置集合。

```text
Algorithm 1: Exhaustive constrained grid search
Input: observed three-round training trajectories Dtrain, grid Θ
1  for each θ=(R,ε) in Θ do
2      for each episode x in Dtrain do
3          rescan candidate identity and delta_hat from round 1
4          reconstruct the first stopping round under strict delta_hat < ε
5          score exact diagnosis and prefix tool calls at that round
6      compute A(θ), R(θ), T(θ)
7  compute p*, SE*, and the eligible one-SE set
8  compute the non-dominated Pareto set
9  select the minimum-cost eligible equivalence plateau
10 nominate robust, pure-accuracy, and original-default configurations
11 evaluate only nominated configurations on Dvalidation
12 confirm the selected representative with real non-forced online runs
```

该算法对离散网格是穷举的，没有局部搜索的初值或局部极小值问题；其“最优”结论限定在所声明的网格与目标上。

### 4.3 Pareto 前沿结果

- 训练网格有 **23 个 Pareto 配置**；它们表示不同的准确率—预算折中，而不是 23 个同样推荐的默认值。
- 原默认 `(R=3,ε=0.175)` **不在训练 Pareto 前沿上**。`(R=3,ε=0.300)` 相对它准确率由 31／81 提高到 32／81，同时平均轮数由 2.556 降至 2.333、工具调用由 38.65 降至 35.86，构成严格支配。
- 两轮代表配置也在训练 Pareto 前沿上；它用 1 个正确案例的净差换取比纯准确率候选更少的轮数与工具调用，且该准确率差处于预注册 1 SE 非劣范围内。
- 验证网格的 Pareto 前沿恰好是 **11 个两轮配置**。它们与原默认及纯准确率候选准确率完全相同、成本更低，因此验证集中所有三轮入围配置均被两轮等价类支配。

![训练与验证网格的 Pareto 前沿](aiopslab/data/results/paper_experiments/hyperparameter_tuning/stop_configuration_pareto.png)

### 4.4 最优等价类而非虚假的唯一解

根据全部 episode 的停止轮数、逐案正确性和工具调用签名，而不是仅按汇总均值分组：

```text
Θ*two-round = {(R=2, ε) : ε ∈ 本实验的 11 个网格值}
```

该等价类的 11 个成员在训练轨迹上行为完全相同；`ε=0.125` 是排序后网格的中位数代表。训练网格总共只有 12 种不同的逐案行为，验证候选只有 8 种，说明许多数值不同的 ε 实际属于同一个停止策略。

### 4.5 重采样下的选参稳定性

不是只对最终准确率差做 bootstrap，而是在每次重采样中**重新执行完整的 1 SE → 最小轮数 → 最高准确率 → 平台中点选择**，记录选出的配置。除 episode bootstrap 外，还按原生 `problem_id` 做案例聚类 bootstrap：每次抽中一个原生案例时，其全部增强 episode 一起进入，避免把同一故障的增强版本当作完全独立证据。

| 重采样方法 | 选两轮的概率 | 选三轮的概率 | 选一轮的概率 | 恰好选中 `(2,0.125)` 代表的概率 |
|---|---:|---:|---:|---:|
| Episode bootstrap，20,000 次 | **92.69%** | 6.265% | 1.045% | **92.69%** |
| 原生案例聚类 bootstrap，20,000 次 | **91.87%** | 2.755% | 5.375% | **91.87%** |

三轮被选中时主要落在 `(3,0.300)`：episode bootstrap 为 6.11%，聚类 bootstrap 为 2.57%。这说明纯准确率候选确实是主要竞争方案，但在重复选参中明显少于两轮方案。

这些频率是**当前网格和数据扰动下的选择稳定性**，不是“配置在真实总体中以 92% 概率全局最优”的贝叶斯概率，也不替代后续独立测试集评估。

## 5. 训练集网格结果

| 配置 | 单故障 exact | 单故障均轮数 | 单故障均工具调用 | 相对默认准确率差 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|
| 一轮封顶（ε 不影响结果） | 22／81 = 27.2% | 1.000 | 21.01 | `[-0.185, -0.037]` | 0.0117 |
| 稳健候选：ε=0.125，两轮 | 31／81 = 38.3% | 2.000 | 32.19 | `[-0.049, +0.049]` | 1.000 |
| 原默认：ε=0.175，三轮 | 31／81 = 38.3% | 2.556 | 38.65 | 对照 | 对照 |
| 纯准确率候选：ε=0.300，三轮 | **32／81 = 39.5%** | 2.333 | 35.86 | `[0.000, +0.037]` | 1.000 |

训练集论证：

1. **一轮不够**：相对原默认有显著准确率损失。
2. **第二轮最有价值**：一轮到两轮新增 9 个正确案例，没有损失案例。
3. **第三轮收益小且依赖 ε**：原默认相对两轮封顶没有净增正确案例；逐案为 2 例改善、2 例退化。纯准确率候选多挽回 1 例，但训练网格内没有显示其相对默认的显著准确率差异。
4. 稳健候选相对原默认平均轮数减少 **21.7%**、工具调用减少 **16.7%**；正确数相同，但不是所有逐案标签都相同。

## 6. 验证集候选与敏感性

| 配置 | 单故障 exact | 单故障均轮数 | 单故障均工具调用 | full | no_trace |
|---|---:|---:|---:|---:|---:|
| 稳健候选：ε=0.125，两轮 | 14／27 = 51.9% | 2.000 | 30.30 | 8／13 | 6／14 |
| 纯准确率候选：ε=0.300，三轮 | 14／27 = 51.9% | 2.296 | 33.37 | 8／13 | 6／14 |
| 原默认：ε=0.175，三轮 | 14／27 = 51.9% | 2.481 | 35.78 | 8／13 | 6／14 |

- 三个入围配置的**逐案单故障 top-1 正确性完全相同**，不是只有正确数碰巧相同。
- 全部 20 个允许进入验证的候选都得到同一组 14／27 正确案例。在本验证轨迹中，第三轮没有改变任何单故障 top-1 的正确性。
- 稳健候选相对原默认平均轮数减少 **19.4%**、工具调用减少 **15.3%**。
- 稳健候选与原默认的配对准确率差为 0，McNemar `p=1.0`；轮数差 bootstrap 95% CI 为 `[-0.667, -0.296]`。
- 纯准确率候选也没有准确率收益，轮数差 95% CI 为 `[-0.333, -0.037]`。
- 训练集共有 139 个不同观测 `delta_hat`；加入边界代表值后，三轮出现 60 种停止轮次组合。这说明三轮下停止点确实对 ε 敏感，而验证集没有支持用第三轮换取单故障准确率。

这里的 `[0,0]` 验证准确率差 CI 是因为所有配对回放标签完全一致，并不表示未来数据上差异必然严格为零。

## 7. 真实非强制在线确认

选定 `epsilon=0.125, max_rounds=2` 后，重新执行 28 例完整流程，不使用 `--force-rounds`。下表的三轮对照也来自真实 `result.json`，包含最终裁决，不是 top-1 回放分数。

| 验证集完整流程 | 单故障 exact | 均轮数 | 均工具调用 | 均 LLM 调用 | TTA 中位数 | full | no_trace |
|---|---:|---:|---:|---:|---:|---:|---:|
| 新默认：两轮在线 | 17／27 = 63.0% | 2.000 | 29.26 | 28.85 | 504.8 秒 | 10／13 | 7／14 |
| 强制三轮完整流程 | 19／27 = 70.4% | 3.000 | 40.85 | 41.11 | 746.0 秒 | 12／13 | 7／14 |

- 两轮相对三轮工具调用减少 **28.4%**，LLM 调用减少 **29.8%**；TTA 中位数减少约 32.3%，但墙上时间只作次要描述。
- 准确率低 2 例：配对差 `-0.074`，bootstrap 95% CI `[-0.222, +0.074]`；两轮独有正确 1 例、三轮独有正确 3 例，精确 McNemar `p=0.625`。
- 这是两次独立随机 LLM 运行，仅按 episode 配对；结果**没有检出显著准确率差异，但不构成严格等价证明**。小样本置信区间仍允许三轮最高约 22.2 个百分点的优势。
- 两轮在线结果相对其 top-1 回放的 14／27 提高到 17／27；9 个案例的最终裁决改变了 top-1 标签，说明不能仅用回放绝对分数代表线上完整流程。
- 所有两轮在线案例均因轮数预算结束，提前停止计数为 0，符合第二轮先检查 `max_rounds` 的代码语义。

### 在线失败案例

两轮在线单故障未完全正确的 10 例：

```text
assign_nonexistent_node_user--timing-transient--r002
redeploy_without_pv--timing-delayed--r002
redeploy_without_pv--workload-steady_high--r002
target_port_post_storage--timing-transient--r002
target_port_text--baseline--r001
target_port_user--timing-transient--r002
user_unregistered_mongodb_geo--timing-delayed--r001
user_unregistered_mongodb_rate--workload-burst--r002
wrong_bin_usage_profile--workload-burst--r001
wrong_bin_usage_profile--workload-burst--r002
```

这些是诊断未完全正确的案例，不是运行失败；28 个在线运行本身全部成功。

## 8. 双故障结果与限制

| 配置 | 训练 exact / F1 | 验证 exact / F1 |
|---|---:|---:|
| ε=0.125，两轮 | 1／4 / 0.417 | 0／1 / 0.500 |
| ε=0.175，三轮 | 2／4 / 0.667 | 0／1 / 0.500 |
| ε=0.300，三轮 | 1／4 / 0.417 | 0／1 / 0.500 |

验证集低 ε（0 至 0.05）且三轮的唯一双故障案例达到 exact=1、F1=1，与训练稳健简化方向并不一致。由于训练 4 例、验证 1 例，不能据此可靠选择双故障专属阈值，也没有事后增加新策略。当前两轮默认值主要应解释为小样本单故障主指标下的预算折中；双故障仍需扩充样本后单独调参。

## 9. 哪些参数没有被宣称为“最优”

- `max_steps=6`、`max_team_size=3`：与 vanilla_mas 对齐的固定控制变量，本轮没有 sweep。
- `tau=0.8`：同时参与记忆校准、证据和双故障根因集合生成；固定轨迹回放不能精确重算改变 τ 后的流程，本轮没有调 τ。
- 连续低收益次数 2：保持原算法结构，没有扫描。
- `max_rounds>3`：没有真实四轮及以上轨迹，因此结论只覆盖 1～3 轮搜索空间，不能证明四轮没有收益。
- `epsilon=0.125`：两轮下与所有测试 ε 等效；若未来把轮数上限改为 3，必须重新调 ε，不能沿用“0.125 唯一最优”的说法。

## 10. 复现入口与产物

```bash
# 训练网格
venv/bin/python scripts/tune_stop_hyperparameters.py --split train

# Pareto 前沿、最优等价类与两种 bootstrap 选参稳定性
venv/bin/python scripts/optimize_stop_configuration.py

# 顺序生成验证集真实三轮轨迹
venv/bin/python scripts/run_validation_memory_replay.py

# 只评估训练允许的候选，并按预注册规则选出最终配置
venv/bin/python scripts/tune_stop_hyperparameters.py \
  --split validation \
  --candidates aiopslab/data/results/paper_experiments/hyperparameter_tuning/train/selection.json
venv/bin/python scripts/finalize_stop_hyperparameters.py

# 真实非强制在线确认
venv/bin/python scripts/run_validation_online_confirmation.py \
  --epsilon 0.125 --max-rounds 2 \
  --output-root aiopslab/data/results/paper_experiments/validation_online/qwen3.8-flash_epsilon0.125_rounds2

# 在线汇总
venv/bin/python scripts/summarize_online_stop_confirmation.py \
  --status aiopslab/data/results/paper_experiments/validation_online/qwen3.8-flash_epsilon0.125_rounds2/status.json \
  --results aiopslab/data/results/paper_experiments/hyperparameter_tuning
```

关键产物目录：`aiopslab/data/results/paper_experiments/hyperparameter_tuning/`。

- `selection_protocol.json`：搜索空间、固定控制变量、选择规则。
- `optimization_analysis.json`：Pareto 前沿、逐案最优等价类和两种 bootstrap 选择频率。
- `optimization_grid.csv`：33 个格点的训练／验证指标、Pareto 标记和等价类编号。
- `stop_configuration_pareto.png`：训练与验证的准确率—轮数 Pareto 图。
- `train/grid_results.{json,csv,md}`、`train/selection.json`：训练网格和候选。
- `train/delta_boundary_sensitivity.json`：观测收益边界敏感性。
- `validation/grid_results.{json,csv,md}`：验证候选对照。
- `final_selection.json`：验证阶段最终选择。
- `online_summary.json`、`online_per_case.json`：真实在线确认与逐案结果。
- `train/per_case_replay.json`、`validation/per_case_replay.json`：所有回放停止点和工具调用。
- `train/trajectory_inventory.json`、`validation/trajectory_inventory.json`：真实轨迹来源和文件哈希清单。
