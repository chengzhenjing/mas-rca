# RCA60 现行案例集

[`cases.json`](cases.json) 是现行 60 例清单，包含 20 个拓扑组和 7 种故障机制。56 例仅开放报障服务的业务日志及其派生调用观测，非阻塞支路保持健康。4 例开放多服务日志和调用观测，必经链与非阻塞支路均注入同类故障。评测标签指向影响入口的必经链故障。

每例记录证据范围、两条链、根因和预期探针状态。双支路例还记录支路故障组件。[`design.json`](design.json) 锁定源计划、批次和案例清单。

[`results.json`](results.json) 汇总 400 条已核验结果。Full 和基线加动态团队各完成 60 例，其余五组各完成 56 例。各组的成功率、平均诊断时间、平均 Token 和平均轮数使用本组实测案例计算。

检查运行计划

```sh
venv/bin/python .parallel/run_rca60_mechanism_study.py confirmation \
  --run-name rca60_current_60_v1 --fixed4-additive --with-full --dry-run
```
