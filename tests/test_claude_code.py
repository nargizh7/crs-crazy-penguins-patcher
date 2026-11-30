import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agents import claude_code


def test_probe_model_requires_a_real_read_tool_round_trip(monkeypatch) -> None:
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["input"] = kwargs.get("input", "")
        return type(
            "Result",
            (),
            {"returncode": 0, "stdout": "PATCHER_PROBE_OK", "stderr": ""},
        )()

    monkeypatch.setattr(claude_code.subprocess, "run", fake_run)

    assert claude_code.probe_model("deepseek", timeout_seconds=10) == ""
    assert captured["cmd"][captured["cmd"].index("--tools") + 1] == "Read"
    assert captured["cmd"][captured["cmd"].index("--allowedTools") + 1] == "Read"
    assert "/etc/hostname" in captured["input"]


def test_run_does_not_pass_debug_file_flag(monkeypatch, tmp_path: Path) -> None:
    source_dir = tmp_path / "src"
    source_dir.mkdir()
    pov_dir = tmp_path / "povs"
    pov_dir.mkdir()
    (pov_dir / "pov_0.blob").write_bytes(b"pov")
    bug_dir = tmp_path / "bugs"
    bug_dir.mkdir()
    diff_dir = tmp_path / "diffs"
    diff_dir.mkdir()
    seed_dir = tmp_path / "seeds"
    seed_dir.mkdir()
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    monkeypatch.setattr(
        claude_code,
        "_load_prompt_templates",
        lambda: {
            "agents_md": "{workflow_section}\n{pov_section}\n{bug_candidate_section}\n{seed_section}\n{pre_submit_section}\n{diff_section}",
            "workflow_pov": "workflow",
            "workflow_static": "workflow",
            "pov_present": "{pov_list}",
            "bug_candidates_present": "{bug_candidate_list}",
            "diff_present": "{diff_list}",
            "seed_present": "{seed_list}",
            "pre_submit": "{pov_line}{diff_line}",
        },
    )
    monkeypatch.setattr(claude_code, "AGENT_TIMEOUT", 0)
    monkeypatch.setattr(claude_code, "_snapshot_patch_state", lambda patches_dir: {})
    monkeypatch.setattr(claude_code, "_changed_patches", lambda before, patches_dir: [])
    monkeypatch.setattr(
        claude_code.subprocess,
        "run",
        lambda *args, **kwargs: type("R", (), {"returncode": 0, "stderr": b""})(),
    )

    popen_calls: list[list[str]] = []

    class FakeStdin:
        def __init__(self) -> None:
            self.buffer = ""

        def write(self, data: str) -> None:
            self.buffer += data

        def close(self) -> None:
            return None

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            popen_calls.append(list(cmd))
            self.stdin = FakeStdin()
            self.returncode = 0
            self.pid = 12345

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(claude_code.subprocess, "Popen", FakePopen)

    produced = claude_code.run(
        source_dir,
        pov_dir,
        bug_dir,
        diff_dir,
        seed_dir,
        "fuzz_parse_buffer_section",
        patches_dir,
        work_dir,
    )

    assert produced is False
    assert len(popen_calls) == 1
    cmd = popen_calls[0]
    assert cmd[:2] == ["claude", "-p"]
    assert "--verbose" in cmd
    assert "--dangerously-skip-permissions" in cmd
    assert "--append-system-prompt" in cmd
    assert "--debug-file" not in cmd


def _auth_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    import os
    for var in (
        "CLAUDE_CODE_OAUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)


def test_litellm_proxy_clears_leaked_oauth_token(monkeypatch, tmp_path: Path) -> None:
    import os
    _auth_env(monkeypatch, tmp_path)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "leaked-personal-token")
    source_dir = tmp_path / "src"
    source_dir.mkdir()

    claude_code.setup(
        source_dir,
        {"llm_api_url": "http://litellm.oss-crs:4000", "llm_api_key": "organizer-key"},
    )

    assert os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "") == ""
    assert os.environ["ANTHROPIC_BASE_URL"] == "http://litellm.oss-crs:4000"
    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "organizer-key"
    assert os.environ["ANTHROPIC_API_KEY"] == ""


def test_litellm_proxy_used_when_no_oauth_token(monkeypatch, tmp_path: Path) -> None:
    import os
    _auth_env(monkeypatch, tmp_path)
    source_dir = tmp_path / "src"
    source_dir.mkdir()

    claude_code.setup(
        source_dir,
        {"llm_api_url": "http://litellm.oss-crs:4000", "llm_api_key": "organizer-key"},
    )

    assert os.environ["ANTHROPIC_BASE_URL"] == "http://litellm.oss-crs:4000"
    assert os.environ["ANTHROPIC_AUTH_TOKEN"] == "organizer-key"


def test_oauth_mode_keeps_token_when_no_proxy_configured(monkeypatch, tmp_path: Path) -> None:
    import os
    _auth_env(monkeypatch, tmp_path)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "intended-oauth-token")
    source_dir = tmp_path / "src"
    source_dir.mkdir()

    claude_code.setup(source_dir, {"llm_api_url": "", "llm_api_key": ""})

    assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "intended-oauth-token"
    assert "ANTHROPIC_BASE_URL" not in os.environ


def _capture_run_cmd(
    monkeypatch,
    tmp_path: Path,
    *,
    prompt_sink: list[str] | None = None,
    **run_kwargs,
) -> list[str]:
    """Run claude_code.run with a fully mocked CLI and return the launched argv."""
    for name in ("src", "povs", "bugs", "diffs", "seeds", "patches", "work"):
        (tmp_path / name).mkdir(exist_ok=True)

    monkeypatch.setattr(
        claude_code,
        "_load_prompt_templates",
        lambda: {
            "agents_md": "{workflow_section}\n{pov_section}\n{bug_candidate_section}\n{seed_section}\n{pre_submit_section}\n{diff_section}\n{repair_context_section}",
            "workflow_pov": "workflow",
            "workflow_static": "workflow",
            "pov_present": "{pov_list}",
            "bug_candidates_present": "{bug_candidate_list}",
            "diff_present": "{diff_list}",
            "seed_present": "{seed_list}",
            "pre_submit": "{pov_line}{diff_line}",
        },
    )
    monkeypatch.setattr(claude_code, "AGENT_TIMEOUT", 0)
    monkeypatch.setattr(claude_code, "_snapshot_patch_state", lambda patches_dir: {})
    monkeypatch.setattr(claude_code, "_changed_patches", lambda before, patches_dir: [])
    monkeypatch.setattr(
        claude_code.subprocess,
        "run",
        lambda *args, **kwargs: type("R", (), {"returncode": 0, "stderr": b""})(),
    )

    popen_calls: list[list[str]] = []

    class FakeStdin:
        def write(self, data: str) -> None:
            if prompt_sink is not None:
                prompt_sink.append(data)

        def close(self) -> None:
            return None

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            popen_calls.append(list(cmd))
            self.stdin = FakeStdin()
            self.returncode = 0
            self.pid = 12345

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(claude_code.subprocess, "Popen", FakePopen)

    claude_code.run(
        tmp_path / "src",
        tmp_path / "povs",
        tmp_path / "bugs",
        tmp_path / "diffs",
        tmp_path / "seeds",
        "fuzz_harness",
        tmp_path / "patches",
        tmp_path / "work",
        **run_kwargs,
    )
    assert len(popen_calls) == 1
    return popen_calls[0]


def test_run_passes_model_flag_when_set(monkeypatch, tmp_path: Path) -> None:
    cmd = _capture_run_cmd(monkeypatch, tmp_path, model="deepseek/deepseek-v4.1-flash")
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "deepseek/deepseek-v4.1-flash"


def test_run_omits_model_flag_when_unset(monkeypatch, tmp_path: Path) -> None:
    cmd = _capture_run_cmd(monkeypatch, tmp_path)
    assert "--model" not in cmd


def test_run_exposes_prepared_repair_context_and_clean_source(monkeypatch, tmp_path: Path) -> None:
    context = tmp_path / "repair-context.json"
    context.write_text('{"schema_version": 1}\n')
    clean_source = tmp_path / "prepared-clean-source"
    clean_source.mkdir()
    prompts: list[str] = []

    _capture_run_cmd(
        monkeypatch,
        tmp_path,
        prompt_sink=prompts,
        repair_context_path=context,
        clean_source_dir=clean_source,
    )

    assert len(prompts) == 1
    assert str(context) in prompts[0]
    assert str(clean_source) in prompts[0]
    claude_md = (tmp_path / "src" / "CLAUDE.md").read_text()
    assert "Prepared Repair Context" in claude_md
    assert str(context) in claude_md
    assert "Do not download a second copy" in claude_md


def test_run_falls_back_to_source_download_when_preparation_failed(monkeypatch, tmp_path: Path) -> None:
    context = tmp_path / "repair-context.json"
    context.write_text('{"schema_version": 1}\n')

    _capture_run_cmd(
        monkeypatch,
        tmp_path,
        repair_context_path=context,
        clean_source_dir=None,
    )

    claude_md = (tmp_path / "src" / "CLAUDE.md").read_text()
    assert "prepared clean source is unavailable" in claude_md
    assert "Download `target-source`" in claude_md
    assert "Do not download a second copy" not in claude_md
