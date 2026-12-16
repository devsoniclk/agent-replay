"""Tests for agent_replay.mcp_server."""

import tempfile
from pathlib import Path
from agent_replay.mcp_server import AgentReplayMCPServer


def test_mcp_server_full_dispatch_flow():
    server = AgentReplayMCPServer()

    # 1. Create recording
    r1 = server.create_recording(agent_name="mcp_bot", framework="crewai")
    assert r1["status"] == "success"
    rec_id = r1["recording_id"]

    # 2. Record steps
    s1 = server.record_step(rec_id, step_type="user_input", content="Fetch data")
    assert s1["status"] == "success"
    assert s1["step_index"] == 0

    s2 = server.record_step(
        rec_id,
        step_type="tool_call",
        tool_name="fetch_url",
        tool_args={"url": "https://api.github.com"},
    )
    assert s2["status"] == "success"

    # 3. Export flight
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = str(Path(tmpdir) / "test.flight")
        exp = server.export_flight(rec_id, out_file)
        assert exp["status"] == "success"
        assert Path(out_file).exists()

        # 4. Load flight in debugger
        loaded = server.load_flight(out_file)
        assert loaded["status"] == "success"
        assert loaded["total_steps"] == 2

        # 5. Time travel
        tt_forward = server.time_travel(rec_id, action="forward")
        assert tt_forward["status"] == "success"
        assert tt_forward["cursor"] == 0

        tt_end = server.time_travel(rec_id, action="end")
        assert tt_end["status"] == "success"
        assert tt_end["cursor"] == 1

        # 6. Fork counterfactual
        fork_res = server.fork_counterfactual(
            base_recording_id=rec_id,
            at_step=0,
            branch_name="alt_branch",
            override_tool_result={"mocked": True},
        )
        assert fork_res["status"] == "success"

        # 7. Verify determinism
        ver = server.verify_determinism(rec_id)
        assert ver["status"] == "success"
        assert ver["verification"]["is_deterministic"] is True

        # 8. Render HTML
        html_out = str(Path(tmpdir) / "dossier.html")
        rend = server.render_html(rec_id, html_out)
        assert rend["status"] == "success"
        assert Path(html_out).exists()


def _run_lines(monkeypatch, messages):
    import io
    import json

    server = AgentReplayMCPServer()
    out = io.StringIO()
    text = "".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages)
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    monkeypatch.setattr("sys.stdout", out)
    server.run_stdio_jsonrpc()
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_mcp_handshake_and_tools_list(monkeypatch):
    responses = _run_lines(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        ],
    )
    # Before this change, initialize got "Method not found" and the
    # notification got a reply with a null id.
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[0]["result"]["serverInfo"]["name"] == "agent-replay"
    assert responses[1]["result"] == {}
    tools = responses[2]["result"]["tools"]
    assert len(tools) == 9
    for tool in tools:
        assert tool["inputSchema"]["type"] == "object"
    by_name = {t["name"]: t for t in tools}
    assert by_name["agentreplay_export_flight"]["inputSchema"]["required"] == [
        "recording_id",
        "output_path",
    ]


def test_mcp_tools_call_results_and_errors(monkeypatch):
    import json

    create, missing_arg, not_found, unknown, parse = _run_lines(
        monkeypatch,
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "agentreplay_create_recording",
                    "arguments": {"agent_name": "bot", "session_id": "s-1"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "agentreplay_export_flight", "arguments": {}},
            },
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "agentreplay_verify_determinism",
                    "arguments": {"recording_id": "nope"},
                },
            },
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}},
            "{not json",
        ],
    )
    result = create["result"]
    assert result["isError"] is False
    assert result["structuredContent"]["session_id"] == "s-1"
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    # A missing argument used to come back as an error with a null id.
    assert missing_arg["id"] == 2
    assert missing_arg["result"]["isError"] is True
    assert "recording_id" in missing_arg["result"]["content"][0]["text"]
    assert not_found["result"]["isError"] is True
    assert unknown["error"]["code"] == -32602
    assert parse["error"]["code"] == -32700
