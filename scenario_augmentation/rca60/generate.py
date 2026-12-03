"""Generate or reproducibility-check the standalone RCA60 dataset."""

from __future__ import annotations

import argparse
import filecmp
import json
import tempfile
from pathlib import Path

import yaml

from .design import DEFAULT_OUTPUT, DEFAULT_SOURCE, build_dataset, dump_generated, parse_design, validate_dataset
from .manifests import DEFAULT_IMAGE, dump_manifests, manifest_for_episode, validate_manifest


def generate(source: Path, output: Path, image: str = DEFAULT_IMAGE) -> dict:
    rows = parse_design(source)
    plan = build_dataset(rows, source)
    summary = validate_dataset(plan, rows)
    for row in plan["episodes"]:
        validate_manifest(manifest_for_episode(row, image), row)
    dump_generated(plan, output)
    dump_manifests(plan, output, image)
    return summary


def compare_trees(expected: Path, actual: Path) -> None:
    expected_files = sorted(path.relative_to(expected) for path in expected.rglob("*") if path.is_file())
    actual_files = sorted(path.relative_to(actual) for path in actual.rglob("*") if path.is_file())
    if expected_files != actual_files:
        raise ValueError(f"生成文件集合不一致：期望 {expected_files}，当前 {actual_files}")
    changed = [str(path) for path in expected_files if not filecmp.cmp(expected / path, actual / path, shallow=False)]
    if changed:
        raise ValueError("生成文件不是最新或可复现结果：" + ", ".join(changed))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--check", action="store_true", help="只校验，不修改当前生成目录")
    args = parser.parse_args()
    try:
        if args.check:
            saved_plan = yaml.safe_load((args.output / "plan.yaml").read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory(prefix="rca60-check-") as folder:
                summary = generate(args.source, Path(folder), args.image)
                compare_trees(Path(folder), args.output)
            validate_dataset(saved_plan)
        else:
            summary = generate(args.source, args.output, args.image)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        parser.exit(1, f"RCA60 生成／校验失败：{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
