# RCA60 matched-branch evaluation

The accepted dataset contains 60 cases in five batches of 12. It extends the first batch committed in `89b29df`. The locked case list and design were committed in `c4dd5d3`.

`cases.json` records the cases in dataset order. `cohort.json` records the evaluation order within each batch, initial expert rosters, and the source and memory hashes. `frozen_memory_sources.json` lists the nine separate incidents used to build the frozen snapshot.

`summary.json` and `case_results.json` preserve the final score for all 420 case-and-condition pairs run with `qwen3.8-flash`. Full diagnosed 42 of 60 cases exactly. The final summary retains the SHA-256 of the original server report.

The executable design remains in `scenario_augmentation/rca60/case_sets/matched_branch_60/`. It uses the source plan in `scenario_augmentation/rca60/generated/plan.yaml` and the frozen snapshot at `memory_snapshots/rca60_mechanism_archive_v1/`.
