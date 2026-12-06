"""MCP tests: direct in-process tool + job tests on Windows (avoiding socketpair/stdio hangs), in-memory/stdio on POSIX."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from specproof.mcp_server import (
    explain_finding,
    get_job_result,
    get_job_status,
    health,
    list_requirements,
    mcp,
    start_compliance,
    start_leveling,
)
from specproof.schemas import ComplianceOptions, ProjectContext


def _run_sync_coro(coro):
    """Drive socket-free MCP coroutines cleanly on Windows without ProactorEventLoop socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


@pytest.mark.timeout(30)
def test_mcp_direct_tools_and_async_jobs(tmp_path: Path, monkeypatch) -> None:
    spec_file = tmp_path / "mini_spec.txt"
    spec_file.write_text(
        "PART 2 - PRODUCTS\n"
        "2.1 SWITCHGEAR\n"
        "A. Main bus continuous current shall be 2000 A.\n",
        encoding="utf-8",
    )
    bid1 = tmp_path / "bid1.txt"
    bid1.write_text(
        "VENDOR: Alpha Power\nBase Bid Price: $400,000 USD.\nLead Time: 14 weeks from order.\n"
        "Quote valid until 2027-06-01.\nMain bus continuous current rating is 2000 A.\n",
        encoding="utf-8",
    )
    bid2 = tmp_path / "bid2.txt"
    bid2.write_text(
        "VENDOR: Beta Grid\nBase Bid Price: $415,000 USD.\nLead Time: 16 weeks from order.\n"
        "Quote valid until 2027-06-01.\nMain bus continuous current rating is 2000 A.\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("LLM_PROVIDERS", "mock")
    monkeypatch.setenv("SPECPROOF_TRACE_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("SPECPROOF_DENSE", "0")

    tools = _run_sync_coro(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert {
        "health",
        "list_requirements",
        "check_spec_compliance",
        "level_bids",
        "start_leveling",
        "start_compliance",
        "get_job_status",
        "get_job_result",
        "explain_finding",
    }.issubset(tool_names)

    h_json = _run_sync_coro(health())
    assert h_json["status"] == "ok"
    assert h_json["schema_version"] == "1.0"

    req_res = _run_sync_coro(list_requirements(spec_path=str(spec_file), max_requirements=10))
    assert len(req_res.requirements) == 1
    assert req_res.requirements[0].mandatory is True

    # Async compliance job -> poll status -> fetch result
    sc_meta = _run_sync_coro(
        start_compliance(
            spec_path=str(spec_file),
            supplier_path=str(bid1),
            options=ComplianceOptions(max_requirements=2, use_dense=False),
        )
    )
    comp_job_id = sc_meta["job_id"]
    assert sc_meta["status"] == "queued"

    st: dict = {}
    for _ in range(150):
        st = _run_sync_coro(get_job_status(comp_job_id))
        assert {"stage", "percent", "elapsed_seconds", "provider_calls"}.issubset(st.keys())
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed"
    comp_json = _run_sync_coro(get_job_result(comp_job_id))
    assert "requirements" in comp_json and "summary" in comp_json
    assert (tmp_path / "runs" / "jobs" / comp_job_id / "result.json").exists()

    # Explain finding against persisted result
    rep_file = tmp_path / "runs" / "jobs" / comp_job_id / "result.json"
    exp = _run_sync_coro(explain_finding(str(rep_file), "R-001"))
    assert exp["query_id"] == "R-001"
    assert len(exp["matches"]) >= 1

    # Async leveling job -> poll status -> fetch result
    sl_meta = _run_sync_coro(
        start_leveling(
            project_context=ProjectContext(need_by_date="2027-07-01", assumed_award_date="2027-01-15"),
            spec_path=str(spec_file),
            bid_paths=[str(bid1), str(bid2)],
            compliance_options=ComplianceOptions(max_requirements=2, use_dense=False),
        )
    )
    lvl_job_id = sl_meta["job_id"]
    for _ in range(200):
        st = _run_sync_coro(get_job_status(lvl_job_id))
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)
    assert st["status"] == "completed"
    lvl_json = _run_sync_coro(get_job_result(lvl_job_id))
    assert "recommendation" in lvl_json and "scope_matrix" in lvl_json
    assert (tmp_path / "runs" / "jobs" / lvl_job_id / "result.json").exists()


if sys.platform != "win32":
    @pytest.mark.timeout(30)
    @pytest.mark.asyncio
    async def test_mcp_stdio_posix_smoke(tmp_path: Path) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        env = dict(os.environ)
        env["LLM_PROVIDERS"] = "mock"
        env["SPECPROOF_TRACE_DIR"] = str(tmp_path / "runs")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "specproof.mcp_server", "--transport", "stdio"],
            env=env,
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                h_res = await session.call_tool("health")
                assert json.loads(h_res.content[0].text)["status"] == "ok"
