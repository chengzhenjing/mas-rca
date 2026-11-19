from paper_experiments.common import ground_truth_for


def test_target_port_truth_uses_the_misconfigured_service_resource():
    expected_names = {
        "k8s_target_port-misconfig-analysis-1": "user-service",
        "k8s_target_port-misconfig-analysis-2": "text-service",
        "k8s_target_port-misconfig-analysis-3": "post-storage-service",
    }
    for problem_id, name in expected_names.items():
        component = ground_truth_for(problem_id)["component"]
        assert component == {
            "namespace": "test-social-network",
            "kind": "Service",
            "name": name,
        }


def test_other_component_truths_keep_the_deployment_default():
    component = ground_truth_for("scale_pod_zero_social_net-analysis-1")["component"]
    assert component["kind"] == "Deployment"
    assert component["name"] == "user-service"
