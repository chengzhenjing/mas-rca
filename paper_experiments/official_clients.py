"""Unmodified upstream AIOpsLab text clients with a shared model transport."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

from .common import ROOT

REVISION = "576c3f080c7ae2459a972afd4a2f8d5f01828430"
SOURCE_SHA256 = {
    "flash": "3d49611f9993bd5b1bb7248f9e718534926883d63f5e59110a58a38c4a91d946",
    "react": "e9c52d63d4792666ba23e1d205e124fedb95a116c5e6823a0e1c3675696a4a01",
}
SOURCE_DIR = ROOT / ".parallel" / f"official_clients_{REVISION[:12]}"


def source_path(method: str) -> Path:
    expected = SOURCE_SHA256[method]
    vendored = ROOT / "clients" / f"{method}.py"
    if vendored.is_file() and hashlib.sha256(vendored.read_bytes()).hexdigest() == expected:
        return vendored
    target = SOURCE_DIR / f"{method}.py"
    if not target.is_file():
        url = f"https://raw.githubusercontent.com/microsoft/AIOpsLab/{REVISION}/clients/{method}.py"
        with urlopen(url, timeout=20) as response:
            source = response.read()
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Upstream {method} file hash mismatch")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Each process may initialize the pin independently.
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            handle.write(source)
            staged = Path(handle.name)
        staged.replace(target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Cached upstream {method} file hash mismatch")
    return target


class _Transport:
    def __init__(self, llm, loop, stage):
        self.llm = llm
        self.loop = loop
        self.stage = stage

    def run(self, messages):
        # The client's synchronous transport runs in a worker thread.
        response = asyncio.run_coroutine_threadsafe(
            self.llm.text(self.stage, messages, max_tokens=4096), self.loop,
        ).result()
        return [response]


class OfficialClient:
    def __init__(self, method, llm):
        spec = importlib.util.spec_from_file_location(f"_official_aiopslab_{method}", source_path(method))
        module = importlib.util.module_from_spec(spec)
        # FLASH also instantiates its default GPT transport while importing.
        with patch("clients.utils.llm.GPTClient", return_value=None):
            spec.loader.exec_module(module)
            self.agent = module.FlashAgent() if method == "flash" else module.Agent()
        loop = asyncio.get_running_loop()
        self.agent.llm = _Transport(llm, loop, method)
        if method == "flash":
            self.agent.hindsight_builder.llm = _Transport(llm, loop, "flash_hindsight")

    def init_context(self, description, instructions, apis):
        self.agent.init_context(description, instructions, apis)

    async def get_action(self, observation):
        return await asyncio.to_thread(lambda: asyncio.run(self.agent.get_action(observation)))
