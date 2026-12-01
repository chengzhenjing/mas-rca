"""Thirty-seven single-version investigations with complementary expert evidence."""

PROTOCOL = "selected_single_fault_test_v1"

TICKETS = {
    "publish": ("调查发帖请求从入口到并行 RPC 的处理过程。", [
        "nginx-thrift", "compose-post-service", "text-service", "unique-id-service",
        "user-service", "media-service",
    ]),
    "timeline": ("调查首页时间线的读写链路及其依赖。", [
        "nginx-thrift", "home-timeline-service", "home-timeline-redis",
        "social-graph-service", "post-storage-service",
    ]),
    "text": ("调查发帖文本、链接和提及信息的处理链路。", [
        "compose-post-service", "text-service", "url-shorten-service", "user-mention-service",
    ]),
    "user": ("调查发帖时用户信息查询经过的调用方、服务与存储。", [
        "compose-post-service", "user-service", "user-mongodb", "user-memcached",
    ]),
}


def _port_case(scope, hypothesis, alternative):
    return {
        "scope": scope,
        "category": "evidence_chain",
        "hypothesis_a": hypothesis,
        "hypothesis_b": alternative,
        "evidence_chain": ["logs", "traces", "config", "runtime"],
        "chain_description": "连接失败 → 后端不可达 → Service 与实际监听端口对照",
        "cross_check": "比较 Service.targetPort、Endpoints 端口与业务容器实际监听端口。",
        "required_cross_check_roles": ["config_expert", "runtime_state_expert"],
    }


def _scale_case(scope, hypothesis, alternative):
    return {
        "scope": scope,
        "category": "cross_layer_symptom",
        "hypothesis": hypothesis,
        "alternative": alternative,
        "evidence_chain": ["logs", "traces", "config", "k8s_events"],
        "chain_description": "服务无后端 → 期望副本为零 → 控制器缩容事件",
        "cross_check": "对照 Deployment 期望副本、实际 Pod／Endpoints 和缩放事件。",
        "required_cross_check_roles": ["config_expert", "k8s_events_expert"],
    }


def _node_case(scope, hypothesis, alternative):
    return {
        "scope": scope,
        "category": "competing_hypothesis",
        "hypothesis_a": hypothesis,
        "hypothesis_b": alternative,
        "evidence_chain": ["logs", "traces", "k8s_events", "config"],
        "chain_description": "服务不可用 → Pod Pending → FailedScheduling 与节点约束对照",
        "cross_check": "用当前 Pod 的 FailedScheduling 原因核对 Deployment 节点约束和副本意图。",
        "required_cross_check_roles": ["config_expert", "k8s_events_expert"],
    }


SELECTED_INVESTIGATIONS = {
    "rc02_scale_zero": _scale_case(
        "timeline", "时间线服务的控制器缩容", "运行中副本未通过就绪检查",
    ),
    "rc09_port_vs_listen": _port_case(
        "text", "文本 Service 转发端口错误", "文本进程未正常监听",
    ),
    "rc17_port_chain": _port_case(
        "text", "缩链服务的目标端口错误", "文本服务在处理链接时失败",
    ),
    "rc23_auth_chain": {
        "scope": "user",
        "category": "evidence_chain",
        "hypothesis_a": "用户数据库权限被撤销",
        "hypothesis_b": "应用 Secret 中的凭据配置错误",
        "evidence_chain": ["logs (app)", "config", "logs (db)"],
        "chain_description": "401 → 凭据正确 → 数据库权限缺失",
        "cross_check": "对照应用认证失败、Secret 凭据与 MongoDB 权限日志。",
        "required_cross_check_roles": ["config_expert", "logs_expert"],
    },
    "rc24_port_compose": _port_case(
        "publish", "入口到发帖 RPC 的服务映射错误", "发帖进程未监听",
    ),
    "rc28_scale_uniqueid": _scale_case(
        "publish", "ID 服务缩容导致无后端", "Service 选择器未匹配现存副本",
    ),
    "rc29_node_compose": _node_case(
        "publish", "发帖 Pod 的节点约束无法满足", "控制器主动缩容",
    ),
    "rc30_port_user": _port_case(
        "user", "用户 Service 的目标端口错误", "用户服务进程未监听",
    ),
    "rc31_port_post_storage": _port_case(
        "timeline", "帖子存储 Service 的转发端口错误", "帖子存储进程异常",
    ),
    "rc32_port_nginx": _port_case(
        "publish", "入口 Service 的目标端口配置错误", "入口代理进程未监听",
    ),
    "rc33_port_user_memcached": _port_case(
        "user", "用户缓存 Service 的端口映射错误", "缓存进程异常或数据未命中",
    ),
    "rc34_port_user_mongodb": _port_case(
        "user", "用户数据库 Service 的目标端口错误", "数据库认证或权限异常",
    ),
    "rc39_node_text": _node_case(
        "text", "文本 Pod 的节点约束无法满足", "文本 Service 端口映射错误",
    ),
}

TICKETS.update({
    "user_timeline": ("调查用户时间线的读取链路及其缓存与存储依赖。", [
        "nginx-thrift", "user-timeline-service", "user-timeline-redis",
        "user-timeline-mongodb", "social-graph-service", "post-storage-service",
    ]),
    "media": ("调查媒体上传、处理与存储的调用链路。", [
        "nginx-thrift", "media-frontend", "media-service", "media-mongodb", "media-memcached",
    ]),
})

# Seventeen additional component transfers of mechanisms with clear cross-checks.
SELECTED_INVESTIGATIONS.update({
    "rc40_port_social_graph_mongodb": _port_case(
        "timeline", "社交图数据库 Service 的目标端口错误", "社交图数据库认证或查询异常",
    ),
    "rc41_port_social_graph_redis": _port_case(
        "timeline", "社交图缓存 Service 的端口映射错误", "社交图缓存数据不一致",
    ),
    "rc42_port_home_timeline_redis": _port_case(
        "timeline", "首页时间线缓存 Service 的目标端口错误", "时间线缓存数据缺失",
    ),
    "rc43_port_post_storage_mongodb": _port_case(
        "timeline", "帖子数据库 Service 的端口映射错误", "帖子数据库查询或认证异常",
    ),
    "rc44_port_user_timeline": _port_case(
        "user_timeline", "用户时间线 Service 的目标端口错误", "用户时间线进程未监听",
    ),
    "rc45_port_user_timeline_redis": _port_case(
        "user_timeline", "用户时间线缓存 Service 的端口映射错误", "用户时间线缓存数据缺失",
    ),
    "rc46_port_user_timeline_mongodb": _port_case(
        "user_timeline", "用户时间线数据库 Service 的端口错误", "用户时间线数据库查询异常",
    ),
    "rc47_port_url_shorten_mongodb": _port_case(
        "text", "缩链数据库 Service 的目标端口错误", "缩链数据库认证或权限异常",
    ),
    "rc48_port_media_mongodb": _port_case(
        "media", "媒体数据库 Service 的端口映射错误", "媒体数据库读写异常",
    ),
    "rc49_scale_text": _scale_case(
        "text", "文本服务被控制器缩容到零", "文本服务有副本但未就绪",
    ),
    "rc57_port_social_graph": _port_case(
        "timeline", "社交图 Service 的目标端口错误", "社交图数据库查询异常",
    ),
    "rc58_port_home_timeline": _port_case(
        "timeline", "首页时间线 Service 的转发端口错误", "首页时间线进程未正常监听",
    ),
    "rc59_port_media_memcached": _port_case(
        "media", "媒体缓存 Service 的端口映射错误", "媒体缓存进程异常或数据未命中",
    ),
    "rc60_port_unique_id": _port_case(
        "publish", "ID 服务 Service 的目标端口错误", "ID 生成进程异常或返回重复值",
    ),
    "rc61_port_media_frontend": _port_case(
        "media", "媒体入口 Service 的转发端口错误", "媒体入口代理进程未正常监听",
    ),
    "rc62_scale_url_shorten": _scale_case(
        "text", "缩链服务期望副本被调为零", "缩链 Service 选择器或后端进程异常",
    ),
    "rc63_node_home_timeline": _node_case(
        "timeline", "首页时间线 Pod 的节点约束无法满足", "首页时间线缓存或存储依赖异常",
    ),
    "rc64_node_social_graph": _node_case(
        "timeline", "社交图 Pod 的节点约束无法满足", "社交图数据库或缓存连接异常",
    ),
    "rc65_node_user_timeline": _node_case(
        "user_timeline", "用户时间线 Pod 的节点约束无法满足", "用户时间线缓存或数据库异常",
    ),
    "rc52_scale_user_timeline": _scale_case(
        "user_timeline", "用户时间线服务期望副本被调为零", "用户时间线缓存不可用",
    ),
    "rc53_scale_media_frontend": _scale_case(
        "media", "媒体入口服务被控制器缩容到零", "媒体后端处理进程异常",
    ),
    "rc54_node_media": _node_case(
        "media", "媒体 Pod 的节点约束无法满足", "媒体 Service 端口映射错误",
    ),
    "rc55_node_url_shorten": _node_case(
        "text", "缩链 Pod 的节点约束无法满足", "缩链数据库连接异常",
    ),
    "rc56_node_post_storage": _node_case(
        "timeline", "帖子存储 Pod 的节点约束无法满足", "帖子数据库连接异常",
    ),
})

# This port case explicitly contrasts Service mapping with process listening.
SELECTED_INVESTIGATIONS["rc09_port_vs_listen"]["category"] = "competing_hypothesis"


def get_investigation(root_cause_id: str):
    """Return the public ticket and evaluator-only investigation design."""
    if root_cause_id not in SELECTED_INVESTIGATIONS:
        raise ValueError(f"Unknown root cause: {root_cause_id}")
    case = SELECTED_INVESTIGATIONS[root_cause_id]
    intake, services = TICKETS[case["scope"]]
    public_info = {
        "protocol": PROTOCOL,
        "intake": intake,
        "reporting_service": services[0],
        "services": sorted(services),
    }
    design_info = {
        key: value for key, value in case.items()
        if key not in {"scope", "category"}
    }
    design_info["root_cause_id"] = root_cause_id
    return public_info, design_info
