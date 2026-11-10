"""Baseline 目录：与多智能体诊断框架对比的基线实现。

基线列表:
  b0_ablation_all_experts.py  — 消融: 全部专家 + 关闭所有特性 (memory/calibration/adjust)
  b1_react.py                 — AIOpsLab 官方 ReAct 单智能体基线 (适配 qwen/deepseek)
  b2_stratus.py               — STRATUS 外部多智能体基线 (runner + 结果适配器)
  b3_aoi_runtime.py           — AOI Runtime 外部多智能体基线 (runner + 结果适配器)
  b4_flash.py                 — AIOpsLab 官方 FLASH 工作流基线 (适配 qwen/deepseek)

所有基线的输出都写到 aiopslab/data/results/diagnosis_runs/<baseline_name>/<timestamp>/，
与主诊断框架的输出结构一致，便于统一对比。
"""
