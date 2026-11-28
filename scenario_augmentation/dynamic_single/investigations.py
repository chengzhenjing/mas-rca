"""Public intake tickets and evaluator-only differential diagnoses for the 26 cases."""

PROTOCOL = "scoped_observability_v2"

# Reuse the same intake across different causes on the same business path.
# The names describe investigation scope, not observed failures or injected targets.
TICKETS = {
    "publish": ("调查发帖请求从入口到并行 RPC 的处理过程。", [
        "nginx-thrift", "compose-post-service", "text-service", "unique-id-service", "user-service", "media-service"]),
    "timeline": ("调查首页时间线的读写链路及其依赖。", [
        "nginx-thrift", "home-timeline-service", "home-timeline-redis", "social-graph-service", "post-storage-service"]),
    "text": ("调查发帖文本、链接和提及信息的处理链路。", [
        "compose-post-service", "text-service", "url-shorten-service", "user-mention-service"]),
    "user": ("调查发帖时用户信息查询经过的调用方、服务与存储。", [
        "compose-post-service", "user-service", "user-mongodb", "user-memcached"]),
}

# For each case the alternatives are plausible explanations to distinguish;
# they are private evaluation annotations, never statements about live telemetry.
CASES = {
    "port_compose": ("publish", "入口到发帖 RPC 的服务映射错误", "发帖进程未监听"),
    "port_hometimeline": ("timeline", "时间线 Service 转发端口错误", "依赖 Redis 的处理阻塞"),
    "port_uniqueid": ("publish", "ID 服务的端口映射不匹配", "ID 生成进程不可用"),
    "port_urlshorten": ("text", "缩链服务的目标端口错误", "文本服务在处理链接时失败"),
    "port_media": ("publish", "媒体服务的端口映射错误", "媒体处理进程异常"),
    "port_socialgraph": ("timeline", "社交图服务映射与监听不符", "时间线写入时的关注关系查询失败于业务层"),
    "port_usermention": ("text", "提及服务的转发端口错误", "文本服务解析提及时出错"),
    "scale_compose": ("publish", "发帖服务期望副本被调为零", "有期望副本但无法调度"),
    "scale_hometimeline": ("timeline", "时间线服务的控制器缩容", "运行中副本未通过就绪检查"),
    "scale_uniqueid": ("publish", "ID 服务缩容导致无后端", "Service 选择器没有匹配到现存副本"),
    "node_compose": ("publish", "发帖 Pod 的节点约束无法满足", "控制器主动缩容"),
    "node_hometimeline": ("timeline", "时间线 Pod 的节点约束无法满足", "节点 CPU 或内存不足"),
    "node_uniqueid": ("publish", "ID 服务配置了无法匹配的节点", "容器已分配节点但启动失败"),
    "netdelay_user": ("user", "用户服务网络路径增加延迟", "用户进程受 CPU 压力影响"),
    "netloss_hometimeline": ("timeline", "时间线服务网络路径丢包", "Redis 处理慢导致超时"),
    "partition_compose_text": ("publish", "发帖端到文本端的单向路径不可达", "文本服务在所有调用方看来都不可用"),
    "corrupt_text": ("text", "文本服务所在网络路径报文损坏", "文本处理进程产生无效响应"),
    "duplicate_redis": ("timeline", "Redis 所在网络路径重复报文", "时间线调用方在业务层重试"),
    "cpustress_user": ("user", "用户容器出现额外耗 CPU 的进程", "查询存储等待时间增加"),
    "memstress_poststorage": ("timeline", "帖子存储容器出现额外的内存占用进程", "存储服务自身负载增长"),
    "cpustress_compose": ("user", "发帖容器有额外耗 CPU 的进程", "并行 RPC 的下游分支变慢"),
    "timeskew_user_plus": ("user", "用户服务的应用时钟相对参考时钟偏移", "跨服务真实调用延迟"),
    "timeskew_uniqueid_minus": ("publish", "ID 服务的应用时钟相对参考时钟偏移", "追踪导出乱序"),
    "dns_compose_text": ("publish", "发帖端对目标名称的解析异常", "文本服务没有可用后端"),
    "dns_user_mongo": ("user", "用户服务侧解析 MongoDB 名称失败", "MongoDB 未就绪"),
    "dns_hometimeline_redis": ("timeline", "时间线服务侧解析 Redis 名称失败", "Redis 服务端不可用"),
}

# Observable cross-checks. These describe what to compare, never fixture outputs.
CHECKS = {
    "misconfig_k8s": ("config_expert", "runtime_state_expert",
        "比较 Service.port/targetPort 与 Endpoints 端口，再对照业务 Pod 的实际监听端口。"),
    "scale_pods_to_zero": ("config_expert", "k8s_events_expert",
        "对照控制器期望副本、实际 Pod/Endpoints 与对应 Deployment 的缩放事件。"),
    "assign_to_non_existent_node": ("config_expert", "k8s_events_expert",
        "用当前 Pod 的 FailedScheduling 原因核对 Deployment 的节点约束和副本意图。"),
    "delay": ("traces_topology_expert", "runtime_state_expert",
        "比较慢调用边与对照服务的耗时，核对对应 Pod 上已协调的队列规则。"),
    "loss": ("logs_expert", "runtime_state_expert",
        "对照调用超时或重试与受影响端的丢包规则，比较相邻健康端。"),
    "partition": ("traces_topology_expert", "runtime_state_expert",
        "定位有向调用边，从调用方和对照方分别探测同一目标，并检查两端 Pod 的过滤方向。"),
    "corrupt": ("logs_expert", "runtime_state_expert",
        "区分应用错误与传输异常，将业务日志同目标和对照 Pod 的报文损坏规则核对。"),
    "duplicate": ("traces_topology_expert", "runtime_state_expert",
        "比较调用重试、Redis 可达性与两端 Pod 上是否存在报文重复规则。"),
    "cpu": ("metrics_resource_expert", "runtime_state_expert",
        "对照目标和同路径组件的 CPU 用量采样，再检查进程清单，区分业务进程与额外负载。"),
    "memory": ("metrics_resource_expert", "runtime_state_expert",
        "比较目标与对照容器内存占用，再核对额外进程及其 RSS。"),
    "time_offset": ("logs_expert", "runtime_state_expert",
        "比较应用日志内嵌时间与容器日志采集时间，再比较目标和参考容器的墙钟。新 exec 的时钟不能单独证明应用进程偏移。"),
    "error": ("traces_topology_expert", "runtime_state_expert",
        "在调用方及对照 Pod 查询同一服务名，同时核对目标端的 Endpoints，区分解析位置与被查询服务。"),
}


def investigation(case_id, mechanism):
    path, hypothesis, alternative = CASES[case_id]
    intake, services = TICKETS[path]
    first, second, check = CHECKS[mechanism]
    public = {"protocol": PROTOCOL, "intake": intake, "reporting_service": services[0], "services": sorted(services)}
    private = {
        "competing_hypotheses": [hypothesis, alternative],
        "cross_check_roles": [first, second],
        "cross_check": check,
    }
    return public, private
