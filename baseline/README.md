# AIOpsLab 诊断对比

使用 `python -m paper_experiments.run` 运行。原生案例可用 `--problem` 指定，冻结的扩展案例可用 `--episode-id` 和 `--plan` 指定。

| 方法 | 运行参数 |
| --- | --- |
| 三专家固定四轮 | `--method vanilla_mas --max-team-size 3` |
| 四专家固定四轮 | `--method vanilla_mas --max-team-size 4` |
| + 动态团队 | `--method vanilla_mas --ablation vanilla_dynamic_team` |
| + 边际停止 | `--method vanilla_mas --ablation vanilla_marginal_stop` |
| + 置信度校准 | `--method vanilla_mas --ablation vanilla_calibration` |
| + 共享记忆 | `--method vanilla_mas --ablation vanilla_memory --memory-snapshot <目录>` |
| Full | `--method ours --ablation full` |
| Full 冻结团队 | `--method ours --ablation static_initial` |
| mABC-style | `--method mabc_style` |
| 官方 FLASH | `--method flash` |
| 官方 ReAct | `--method react` |

Full 冻结团队和 Full 共用诊断实现，冻结组关闭轮间调队。同接口配对的结果、输入核验及 mABC-style 适配见[对比实验归档](../experiment_archive/team_comparison_133/README.md)。既有固定团队、消融和官方客户端结果见[官方基线归档](../experiment_archive/official_baselines_133/README.md)。
