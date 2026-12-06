"""Minimal Amber-style orchestrator client calling SpecProof over MCP async jobs.

Demonstrates how a procurement coordinator delegates long-running evaluations without hitting
60s MCP client timeouts:
1. health() check
2. start_leveling() -> returns job_id immediately
3. poll get_job_status() -> stage, percent, elapsed seconds, provider calls
4. get_job_result() -> fetch persisted report JSON and inspect findings
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_client_server_memory_streams


@asynccontextmanager
async def _open_session(transport: str, env: dict[str, str]):
    if transport == "stdio":
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "specproof.mcp_server", "--transport", "stdio"],
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
        return

    # In-process SDK memory transport (reliable on Windows without orphaned stdio subprocesses)
    for k, v in env.items():
        os.environ[k] = v
    from specproof.mcp_server import mcp

    low_srv = getattr(mcp, "_lowlevel_server", None) or getattr(mcp, "_mcp_server")
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                low_srv.run,
                server_read,
                server_write,
                low_srv.create_initialization_options(),
            )
            try:
                async with ClientSession(client_read, client_write) as session:
                    await session.initialize()
                    yield session
            finally:
                tg.cancel_scope.cancel()


async def run_demo(
    transport: str = "auto",
    max_requirements: int = 2,
    pin_provider: str | None = None,
    use_mock: bool = False,
    poll_interval: float = 1.0,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = repo_root / "data" / "synthetic" / "demo_spec_mv_switchgear.pdf"
    bids = [
        repo_root / "data" / "synthetic" / "bid_northwind_synthetic.pdf",
        repo_root / "data" / "synthetic" / "bid_meridian_synthetic.pdf",
        repo_root / "data" / "synthetic" / "bid_arcguard_synthetic.pdf",
    ]
    if not spec.exists():
        raise FileNotFoundError("Run `python data/synthetic/generate_fixtures.py` first.")

    env = dict(os.environ)
    if use_mock or not any(
        env.get(k) for k in ("NVIDIA_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY")
    ):
        print("Running Amber MCP demo with LLM_PROVIDERS=mock.")
        env["LLM_PROVIDERS"] = "mock"

    eff_transport = ("memory" if sys.platform == "win32" else "stdio") if transport == "auto" else transport

    async with _open_session(eff_transport, env) as session:
        health_res = await session.call_tool("health")
        print("Health:", health_res.content[0].text)

        start_args = {
            "spec_path": str(spec),
            "bid_paths": [str(b) for b in bids],
            "project_context": {
                "need_by_date": "2027-07-01",
                "assumed_award_date": "2027-01-15",
            },
            "compliance_options": {
                "max_requirements": max_requirements,
                "use_dense": False,
            },
        }
        if pin_provider:
            start_args["pin_provider"] = pin_provider

        start_res = await session.call_tool("start_leveling", arguments=start_args)
        job_meta = json.loads(start_res.content[0].text)
        job_id = job_meta["job_id"]
        print("Started async leveling job:", json.dumps(job_meta))

        while True:
            st_res = await session.call_tool("get_job_status", arguments={"job_id": job_id})
            st = json.loads(st_res.content[0].text)
            print(
                f"Poll status: state={st['status']} percent={st['percent']}% "
                f"elapsed={st['elapsed_seconds']}s calls={st['provider_calls']} stage={st['stage']}"
            )
            if st["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(poll_interval)

        if st["status"] == "failed":
            raise RuntimeError(f"MCP job failed: {st.get('error')}")

        res_msg = await session.call_tool("get_job_result", arguments={"job_id": job_id})
        lvl_data = json.loads(res_msg.content[0].text)
        pretty = json.dumps(lvl_data, indent=2)
        first_60 = "\n".join(pretty.splitlines()[:60])
        print("--- FINAL JOB STATUS / CALLS / TOKENS ---")
        print(json.dumps(st, indent=2))
        print("--- FIRST 60 LINES OF LEVELING RESULT JSON ---")
        print(first_60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpecProof MCP Async Job Demo Client")
    parser.add_argument("--transport", choices=["auto", "memory", "stdio"], default="auto")
    parser.add_argument("--max-requirements", type=int, default=2)
    parser.add_argument("--pin-provider", type=str, default=None)
    parser.add_argument("--mock", action="store_true", help="Use offline mock LLM for fast <90s smoke check.")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()
    asyncio.run(
        asyncio.wait_for(
            run_demo(
                transport=args.transport,
                max_requirements=args.max_requirements,
                pin_provider=args.pin_provider,
                use_mock=args.mock,
                poll_interval=args.poll_interval,
            ),
            timeout=args.timeout,
        )
    )
