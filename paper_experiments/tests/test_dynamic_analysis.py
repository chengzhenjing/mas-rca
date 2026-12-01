from paper_experiments.common import config_for
from scenario_augmentation.dynamic_single.analyze_dynamic import analyze_case, summarize_cases


TRUTH = {
    "component": {"namespace": "ns", "kind": "Deployment", "name": "user-service"},
    "system_level": "Operating System",
    "fault_type": "Network/Storage Issue",
}


def answer(correct=True):
    return {
        "component": dict(TRUTH["component"]) if correct else {"namespace": "ns", "kind": "Deployment", "name": "other"},
        "system_level": TRUTH["system_level"] if correct else "Application",
        "fault_type": TRUTH["fault_type"] if correct else "Code Defect",
        "agents": ["logs_expert"] if not correct else ["logs_expert", "config_expert"],
        "evidence": [{"agents": ["config_expert"]}] if correct else [],
    }


def result(correct=True):
    return {
        "success": correct, "system_level_correct": correct, "fault_type_correct": correct,
        "component_correct": correct, "pair_at_1": correct,
        "ground_truth": TRUTH, "prediction": answer(correct),
        "config": {"max_team_size": 3}, "error": None,
    }


def test_scan_rules_keep_broadcast_scan_without_forcing_channel_experts():
    config = config_for("no_memory", v2=False, scan_rules=True)
    assert config.channel_experts is False
    assert config.broadcast_scan is True
    assert config.scan_signature_rules is True


def test_first_correct_answer_after_team_change_is_counted_as_contribution():
    trace = {
        "team_selection": {"method": "llm", "roles": ["logs_expert"]},
        "rounds": [
            {"round": 1, "team": ["logs_expert"], "answer": answer(False), "decision": {"action": "adjust"}},
            {"round": 2, "team": ["logs_expert", "config_expert"], "answer": answer(True), "decision": {"action": "stop"}},
        ],
    }
    case = analyze_case(
        trace, result(True), suite="native", episode_id="case", vanilla_result=result(False),
    )
    contribution = case["dynamic_contribution"]
    assert case["requested_adjustments"] == case["actual_team_changes"] == 1
    assert contribution["first_pair_round"] == 2
    assert contribution["pair_first_emergence_after_team_change"] is True
    assert contribution["pair_attribution"] == "first_correct_after_team_change"
    assert contribution["contributing_added_roles"] == ["config_expert"]
    assert contribution["contributing_roles_in_final_answer"] == ["config_expert"]
    assert case["dynamic_pair_contribution_and_vanilla_wrong"] is True
    summary = summarize_cases([case])
    assert summary["pair_first_emergence_after_team_change"] == 1
    assert summary["dynamic_pair_contribution_and_vanilla_wrong"] == 1


def test_correct_answer_before_adjustment_is_not_misattributed():
    trace = {
        "team_selection": {"method": "llm", "roles": ["logs_expert"]},
        "rounds": [
            {"round": 1, "team": ["logs_expert"], "answer": answer(True), "decision": {"action": "adjust"}},
            {"round": 2, "team": ["config_expert"], "answer": answer(True), "decision": {"action": "stop"}},
        ],
    }
    case = analyze_case(trace, result(True), suite="chaos", episode_id="case")
    contribution = case["dynamic_contribution"]
    assert case["actual_team_changes"] == 1
    assert contribution["first_pair_round"] == 1
    assert contribution["pair_first_emergence_after_team_change"] is False
    assert contribution["pair_attribution"] == "correct_before_any_adjustment"
