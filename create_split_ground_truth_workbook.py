"""Build a styled workbook listing every split episode and its exact ground truth."""
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
import yaml


ROOT = Path(__file__).resolve().parent
SPLITS = ROOT / "scenario_augmentation/splits"
OUTPUT = ROOT / "aiopslab_case_splits_ground_truth.xlsx"
SPLIT_ORDER = (("train", "训练集"), ("validation", "验证集"), ("test", "测试集"))
HEADERS = [
    "序号", "集合", "Episode ID", "故障数", "观测条件", "Case ID／双故障组成",
    "Native／Primary Problem ID", "Repeat", "GT1 Namespace", "GT1 Kind", "GT1 Name",
    "GT1 System Level", "GT1 Fault Type", "GT2 Namespace", "GT2 Kind", "GT2 Name",
    "GT2 System Level", "GT2 Fault Type", "实测结果", "分配原因", "Ground Truth 摘要",
]
ACCENT = "2457A6"
HEADER_FILL = PatternFill("solid", fgColor=ACCENT)
TITLE_FILL = PatternFill("solid", fgColor="EAF0F8")
ALT_FILL = PatternFill("solid", fgColor="F6F8FB")
GREEN_FILL = PatternFill("solid", fgColor="E4F3E8")
RED_FILL = PatternFill("solid", fgColor="FCE8E6")
YELLOW_FILL = PatternFill("solid", fgColor="FFF4CE")
THIN_GREY = Side(style="thin", color="D9DEE7")


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def gt_text(fault):
    component = fault["component"]
    return (
        f"{component['namespace']} | {component['kind']}/{component['name']} | "
        f"{fault['system_level']} | {fault['fault_type']}"
    )


def single_faults(episode):
    truth = episode["ground_truth"]
    return [{
        "namespace": truth["namespace"],
        "component": truth["component"],
        "system_level": truth["system_level"],
        "fault_type": truth["fault_type"],
    }]


def double_faults(episode):
    return [
        {
            "namespace": fault["namespace"],
            "component": fault["component"],
            "system_level": fault["system_level"],
            "fault_type": fault["fault_type"],
        }
        for fault in episode["faults"]
    ]


def episode_row(index, split_cn, manifest_item, episode):
    double = manifest_item["fault_count"] == 2
    faults = double_faults(episode) if double else single_faults(episode)
    first = faults[0]
    second = faults[1] if len(faults) == 2 else None
    case_id = " + ".join(manifest_item["fault_case_ids"]) if double else manifest_item["case_id"]
    problem_id = manifest_item["primary_problem_id"] if double else manifest_item["native_problem_id"]
    observability = "native/full" if double else manifest_item["observability"]
    return [
        index, split_cn, episode["episode_id"], len(faults), observability, case_id, problem_id,
        manifest_item["repeat"], first["namespace"], first["component"]["kind"],
        first["component"]["name"], first["system_level"], first["fault_type"],
        second["namespace"] if second else "", second["component"]["kind"] if second else "",
        second["component"]["name"] if second else "", second["system_level"] if second else "",
        second["fault_type"] if second else "", manifest_item["measured_outcome"],
        manifest_item["selection_reason"], "\n".join(gt_text(fault) for fault in faults),
    ]


def style_data_sheet(ws, row_count, table_name, tab_color):
    ws.sheet_view.showGridLines = False
    ws.sheet_properties.tabColor = tab_color
    ws.merge_cells("A1:U1")
    ws["A1"] = f"{ws.title}：案例与 Ground Truth"
    ws["A1"].font = Font(name="Microsoft YaHei", size=16, bold=True, color="17365D")
    ws["A1"].fill = TITLE_FILL
    ws["A1"].alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 30
    ws.merge_cells("A2:U2")
    ws["A2"] = f"共 {row_count} 个 episode；GT1／GT2 分别对应第一个／第二个根因。"
    ws["A2"].font = Font(name="Microsoft YaHei", size=10, color="5B6573")
    for column, header in enumerate(HEADERS, 1):
        cell = ws.cell(3, column, header)
        cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = Border(bottom=THIN_GREY)
    ws.row_dimensions[3].height = 34
    widths = {
        "A": 8, "B": 10, "C": 55, "D": 9, "E": 13, "F": 43, "G": 49, "H": 9,
        "I": 25, "J": 14, "K": 27, "L": 19, "M": 25, "N": 25, "O": 14, "P": 27,
        "Q": 19, "R": 25, "S": 28, "T": 48, "U": 95,
    }
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    for row in range(4, row_count + 4):
        ws.row_dimensions[row].height = 36 if ws.cell(row, 4).value == 2 else 24
        for column in range(1, len(HEADERS) + 1):
            cell = ws.cell(row, column)
            cell.font = Font(name="Microsoft YaHei", size=10)
            cell.alignment = Alignment(
                vertical="center", wrap_text=column in {6, 7, 20, 21},
                horizontal="center" if column in {1, 2, 4, 5, 8} else "left",
            )
            if row % 2 == 0:
                cell.fill = ALT_FILL
            cell.border = Border(bottom=Side(style="hair", color="E8EBF0"))
    last_row = row_count + 3
    table = Table(displayName=table_name, ref=f"A3:U{last_row}")
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False,
        showRowStripes=False, showColumnStripes=False,
    )
    ws.add_table(table)
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:U{last_row}"
    ws.conditional_formatting.add(
        f"S4:S{last_row}", FormulaRule(formula=["S4=\"ours_advantage\""], fill=GREEN_FILL)
    )
    ws.conditional_formatting.add(
        f"S4:S{last_row}", FormulaRule(formula=["S4=\"ours_failure_for_memory\""], fill=RED_FILL)
    )
    ws.conditional_formatting.add(
        f"S4:S{last_row}", FormulaRule(formula=["S4=\"unscored\""], fill=YELLOW_FILL)
    )
    ws.sheet_view.zoomScale = 80


def main():
    workbook = Workbook()
    overview = workbook.active
    overview.title = "总览"
    all_rows = {}
    for split, split_cn in SPLIT_ORDER:
        directory = SPLITS / split
        manifest = __import__("json").loads((directory / "manifest.json").read_text(encoding="utf-8"))
        single = {row["episode_id"]: row for row in load_yaml(directory / "single_fault_plan.yaml")["episodes"]}
        double = {row["episode_id"]: row for row in load_yaml(directory / "double_fault_plan.yaml")["episodes"]}
        rows = []
        for index, item in enumerate(manifest["episodes"], 1):
            episode = double[item["episode_id"]] if item["fault_count"] == 2 else single[item["episode_id"]]
            rows.append(episode_row(index, split_cn, item, episode))
        assert len(rows) == manifest["total_cases"]
        all_rows[split] = rows
        ws = workbook.create_sheet(split_cn)
        for row in rows:
            ws.append(row)
        # Rows were appended before the styled title/header; move them to row 4.
        ws.insert_rows(1, 3)
        style_data_sheet(
            ws, len(rows), {"train": "TrainCases", "validation": "ValidationCases", "test": "TestCases"}[split],
            {"train": "4472C4", "validation": "ED7D31", "test": "70AD47"}[split],
        )

    overview.sheet_view.showGridLines = False
    overview.merge_cells("A1:F1")
    overview["A1"] = "AIOpsLab 案例划分与 Ground Truth"
    overview["A1"].font = Font(name="Microsoft YaHei", size=18, bold=True, color="17365D")
    overview["A1"].fill = TITLE_FILL
    overview.row_dimensions[1].height = 34
    overview.merge_cells("A2:F2")
    overview["A2"] = "136 个单故障 + 6 个双故障；定向 60%／20%／20% 划分；三个集合无重叠。"
    overview["A2"].font = Font(name="Microsoft YaHei", size=11, color="5B6573")
    summary_headers = ["集合", "单故障", "双故障", "总计", "已实测 ours 优势", "实际比例"]
    for column, value in enumerate(summary_headers, 1):
        cell = overview.cell(4, column, value)
        cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")
    for row, (split, split_cn) in enumerate(SPLIT_ORDER, 5):
        overview.cell(row, 1, split_cn)
        overview.cell(row, 2, f"=COUNTIF('{split_cn}'!$D$4:$D$1000,1)")
        overview.cell(row, 3, f"=COUNTIF('{split_cn}'!$D$4:$D$1000,2)")
        overview.cell(row, 4, f"=COUNTA('{split_cn}'!$C$4:$C$1000)")
        overview.cell(row, 5, f"=COUNTIF('{split_cn}'!$S$4:$S$1000,\"ours_advantage\")")
        overview.cell(row, 6, f"=D{row}/$D$8")
        overview.cell(row, 6).number_format = "0.00%"
    overview.cell(8, 1, "合计")
    for column in range(2, 6):
        letter = get_column_letter(column)
        overview.cell(8, column, f"=SUM({letter}5:{letter}7)")
    overview.cell(8, 6, "=D8/D8")
    overview.cell(8, 6).number_format = "0.00%"
    for row in range(5, 9):
        for column in range(1, 7):
            cell = overview.cell(row, column)
            cell.font = Font(name="Microsoft YaHei", bold=row == 8)
            cell.alignment = Alignment(horizontal="center")
            cell.border = Border(bottom=THIN_GREY)
    overview["A11"] = "工作表"
    overview["B11"] = "内容"
    overview["A12"] = "训练集"
    overview["B12"] = "85 个 episode，含 7 个记忆校准优先案例"
    overview["A13"] = "验证集"
    overview["B13"] = "28 个 episode"
    overview["A14"] = "测试集"
    overview["B14"] = "29 个 episode，含 13 组优势案例的 full/no_trace"
    overview["A16"] = "注意"
    overview["B16"] = "这是定向优化划分，不应当作无偏泛化评估集。"
    overview["A18"] = "数据来源"
    overview["B18"] = str(SPLITS.resolve())
    overview["A19"] = "原始单故障计划"
    overview["B19"] = str((ROOT / "scenario_augmentation/expanded_plan.yaml").resolve())
    overview["A20"] = "原始双故障计划"
    overview["B20"] = str((ROOT / "scenario_augmentation/parallel_fault_plan.yaml").resolve())
    for row in (11, 18):
        for cell in overview[row]:
            if cell.value:
                cell.font = Font(name="Microsoft YaHei", bold=True, color="17365D")
    overview.column_dimensions["A"].width = 24
    overview.column_dimensions["B"].width = 105
    for column in ("C", "D", "E", "F"):
        overview.column_dimensions[column].width = 20
    overview.freeze_panes = "A4"
    workbook.save(OUTPUT)

    # Independent structural and label checks on the saved workbook.
    check = load_workbook(OUTPUT, data_only=False)
    expected_counts = {"训练集": 85, "验证集": 28, "测试集": 29}
    seen = set()
    for sheet_name, expected in expected_counts.items():
        ws = check[sheet_name]
        assert ws.max_row == expected + 3, (sheet_name, ws.max_row)
        for row in ws.iter_rows(min_row=4, max_row=ws.max_row, values_only=True):
            episode_id = row[2]
            assert episode_id not in seen
            seen.add(episode_id)
            assert row[8] and row[9] and row[10] and row[11] and row[12]
            assert row[20]
            if row[3] == 2:
                assert row[13] and row[14] and row[15] and row[16] and row[17]
                assert "\n" in row[20]
            else:
                assert row[3] == 1
    assert len(seen) == 142
    print(f"Created {OUTPUT}")
    print("Validated 142 unique episodes: train=85, validation=28, test=29; all ground-truth fields complete.")


if __name__ == "__main__":
    main()
