#!/usr/bin/env python3
"""
简单测试脚本 - 运行一个 AIOpsLab 检测问题
"""

import asyncio
from aiopslab.orchestrator import Orchestrator
from rich.console import Console
from aiopslab.paths import RESULTS_DIR

console = Console()

class SimpleAgent:
    """简单的测试 agent，自动回答 'Yes'"""

    def __init__(self):
        self.problem_desc = None
        self.instructions = None
        self.apis = None
        self.step = 0

    def init_context(self, problem_desc: str, instructions: str, apis: dict):
        """初始化 agent 上下文"""
        self.problem_desc = problem_desc
        self.instructions = instructions
        self.apis = apis
        console.print("[bold green]Agent initialized![/bold green]")
        console.print(f"Problem: {problem_desc[:100]}...")

    async def get_action(self, observation: str) -> str:
        """获取下一个动作"""
        self.step += 1
        console.print(f"\n[bold blue]Step {self.step}[/bold blue]")
        console.print(f"Observation: {observation[:200]}...")

        # 简单策略：直接提交 "Yes"
        if self.step == 1:
            action = 'submit("Yes")'
            console.print(f"[bold yellow]Action: {action}[/bold yellow]")
            return f"Action:\n```\n{action}\n```"

        return "Action:\n```\nsubmit('Yes')\n```"


async def main():
    console.print("[bold cyan]🚀 Starting AIOpsLab Test[/bold cyan]\n")

    # 创建 orchestrator 和 agent
    orch = Orchestrator()
    agent = SimpleAgent()
    orch.register_agent(agent, name="simple-test-agent")

    # 选择一个简单的检测问题
    problem_id = "k8s_target_port-misconfig-detection-1"
    console.print(f"[bold]Problem ID:[/bold] {problem_id}\n")

    try:
        # 初始化问题
        console.print("[yellow]Initializing problem...[/yellow]")
        problem_desc, instructs, apis = orch.init_problem(problem_id)
        agent.init_context(problem_desc, instructs, apis)

        # 运行问题（最多 5 步）
        console.print("\n[yellow]Starting problem execution...[/yellow]")
        await orch.start_problem(max_steps=5)

        # 打印结果
        console.print("\n[bold green]✓ Test completed![/bold green]")
        console.print(f"\nSession ID: {orch.session.session_id}")
        console.print(f"Results: {orch.session.results}")

        # 保存结果
        result_path = RESULTS_DIR / f"{orch.session.session_id}_{orch.session.start_time}.json"
        assert result_path.is_file(), f"Missing result file: {result_path}"
        assert orch.session.results.get("Detection Accuracy") == "Correct", orch.session.results
        console.print(f"\nResults saved to: {result_path}")

    except Exception as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    exit(exit_code)
