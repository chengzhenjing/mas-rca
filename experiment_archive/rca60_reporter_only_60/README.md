# RCA60 证据屏蔽案例集

## 60 例的双支路替换版

以 [60 例清单](cases.json) 为基础，按案例 ID 应用 [四例双支路替换清单](matched_branch_4/selection.json)。`rca-407942`、`rca-514807`、`rca-820967` 和 `rca-256851` 在必经链和非阻塞支路上各有一个同类故障，评测标签指向影响入口的必经链故障。替换清单记录两条链、故障组件、预期探针状态和 Full 输入记忆的哈希。其余 56 例采用原清单定义。

[替换版结果](matched_branch_4/summary.json) 保存逐例预测、入口与支路探针和七组统计。Full 与基线加动态团队各基于 56 条原始记录和 4 条复测记录，成功率分别为 90.00% 和 85.00%。另外五组的统计来自原始 60 例，各自在替换版上的表现尚未测量。

[纯证据屏蔽复测](telemetry_gap_4/summary.json) 使用相同四个案例 ID，记录上一轮加严屏蔽的对照结果。

## 原始 60 例

从 RCA180 选出 20 个拓扑组，每组保留 3 个可实际注入的单根因案例。排除旧 60 例、旧实验的开发组和冻结记忆来源组。案例选择使用固定种子和故障机制覆盖，未使用诊断输出。案例清单记录故障位置、入口调用链、可见日志和预期探针结果。

七种机制为业务 HTTP 500（10）、进程监听端口配置错误（10）、就绪探针失败（8）、Deployment 缩容至零（9）、Service 选择器配置错误（10）、Service 目标端口配置错误（10）及 API 版本不兼容（3）。AIOpsLab 标签包含应用层和虚拟化层，故障类型包含配置错误和操作错误。

诊断端只可读取报障服务的业务日志。调用观测从同一份可见日志按 trace ID 聚合。配置、Pod、Endpoint、事件和连通性探针仍可查询。非阻塞支路在注入前、故障期间与恢复后均应返回 HTTP 200。每次运行均检查注入、入口症状和恢复。

三专家四轮固定团队、动态团队、边际停止、置信度校准、共享记忆、四专家四轮固定团队以及 Full 共用案例、模型和可见证据。每个三专家条件使用相同的初始名单。四专家条件使用同一名单并按固定种子增选一人。十批各含六例，Full、置信度校准和共享记忆分别在每批开始时读取同一冻结记忆。每完成一例，只向本条件的后续案例传递新增的诊断记录。评测标签不进入新增记忆。

主指标为根因组件、系统层和故障类型同时正确的比例。逐例验证运行产物及记忆链路，再用相同案例上的配对结果比较各条件。中途以剩余案例取最不利结果计算 Full 对每一对照的最小优势，六个下界均严格为正时可确认排名。

最终统计使用每种方法全部 60 例，包括诊断失败例。四项指标为诊断成功率、平均诊断时间（TTA）、平均模型 token（输入与输出之和）和平均诊断轮数。即使提前确认排名，仍继续收齐 420 条已核验记录。

[`cohort.json`](cohort.json) 保存远程正式运行锁定的模型、案例、专家名单、批内顺序、冻结记忆和代码哈希。

[`final_metrics.json`](final_metrics.json) 保存七种方法每组 60 例的最终指标。[`evidence_scope_audit.json`](evidence_scope_audit.json) 记录全部 420 条诊断的证据可见性审计。

生成与预检命令

```sh
venv/bin/python scripts/build_rca60_reporter_only_cases.py
venv/bin/python .parallel/run_rca60_mechanism_study.py confirmation \
  --run-name rca60_reporter_only_60_v1 \
  --design experiment_archive/rca60_reporter_only_60/design.json \
  --fixed4-additive --with-full --dry-run
```

正式运行时去掉 `--dry-run`，用 `--clusters` 指定各 worker 的独立集群。运行状态目录生成后，可以从实验工作目录执行 `venv/bin/python .parallel/review_rca60_progress.py rca60_reporter_only_60_v1 --watch`，将逐例得分和六组优势下界写入 `incremental_review.json`。同一运行名可继续已核验的结果与批内记忆链。

在保存了调用记录的工作目录中，可核验专家实际收到的日志和调用观测。

```sh
venv/bin/python scripts/audit_rca60_reporter_only_traces.py \
  .parallel/rca60_reporter_only_60_v1 \
  experiment_archive/rca60_reporter_only_60/cases.json
```

完整配对报告生成后，可导出七种方法的最终指标。

```sh
venv/bin/python scripts/export_rca60_reporter_only_metrics.py \
  .parallel/rca60_reporter_only_60_v1
```
