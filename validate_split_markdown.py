"""Check the displayed Markdown table against the currently saved split plans."""
import re
from pathlib import Path

import yaml

from create_split_augmentation_markdown import double_augmentation, single_augmentation


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "scenario_augmentation/splits"
TABLE = ROOT / "aiopslab_case_splits_ground_truth.md"
SPLIT_ORDER = (("train", "训练集"), ("validation", "验证集"), ("test", "测试集"))
ROW = re.compile(r"^\| (\d+) \| `([^`]+)` \| (原生|增强) \| ([^|]+?) \| (.*) \|$")


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main():
    lines = TABLE.read_text(encoding="utf-8").splitlines()
    headings = {}
    for _, title in SPLIT_ORDER:
        matches = [
            (index, int(match.group(1))) for index, line in enumerate(lines)
            if (match := re.fullmatch(rf"## {title}（(\d+) 个）", line))
        ]
        assert len(matches) == 1, f"Missing or duplicate heading for {title}"
        headings[title] = matches[0]
    checked = 0
    seen = set()
    details = {}
    for split_index, (split, title) in enumerate(SPLIT_ORDER):
        directory = SPLITS / split
        single = load(directory / "single_fault_plan.yaml")["episodes"]
        double = load(directory / "double_fault_plan.yaml")["episodes"]
        expected = []
        for episode in single:
            kind, description = single_augmentation(episode)
            expected.append((episode["episode_id"], kind, episode["observability"]["name"], description))
        for episode in double:
            kind, description = double_augmentation(episode)
            expected.append((episode["episode_id"], kind, "full", description))
        start, heading_count = headings[title]
        assert heading_count == len(expected), f"{title} heading count differs from plans"
        end = headings[SPLIT_ORDER[split_index + 1][1]][0] if split_index + 1 < len(SPLIT_ORDER) else len(lines)
        actual = []
        for line in lines[start:end]:
            match = ROW.match(line)
            if match:
                actual.append((match.group(2), match.group(3), match.group(4).strip(), match.group(5)))
        assert actual == expected, f"{title} differs from current plans"
        for episode_id, *_ in actual:
            assert episode_id not in seen, episode_id
            seen.add(episode_id)
        checked += len(actual)
        details[title] = len(actual)
    assert checked == 142
    print(f"Markdown exactly matches current split plans for all {checked} episodes: {details}")
    print("Episode IDs, split membership, native/augmented labels, observability, and augmentation descriptions all match.")


if __name__ == "__main__":
    main()
