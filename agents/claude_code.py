"""
Claude Code agent for autonomous vulnerability patching.

Implements the agent interface (setup / run) using Claude Code CLI
in agentic mode. Claude Code reads CLAUDE.md for workflow instructions,
then autonomously: analyzes evidence -> edits source -> builds via libCRS
-> tests via libCRS -> iterates -> writes final .diff to patches_dir.
"""

import json
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger("agent.claude_code")


# 0 = no timeout (run until budget is exhausted)
try:
    AGENT_TIMEOUT = int(os.environ.get("AGENT_TIMEOUT", "0"))
except ValueError:
    AGENT_TIMEOUT = 0
if AGENT_TIMEOUT < 0:
    AGENT_TIMEOUT = 0

_TEMPLATE_PATH = Path(__file__).with_suffix(".md")
_SECTIONS_DIR = _TEMPLATE_PATH.with_name("sections")


def _write_model_usage(work_dir: Path, stdout_log: Path, model: str | None) -> None:
    """Record this attempt's token usage the same way the Finder does.

    Claude Code `--output-format stream-json` ends with a `result` event that
    carries cumulative `usage` and `total_cost_usd`. We parse that event from
    the stdout stream and append one record — using the Finder's cost_ledger
    schema (fresh_tokens / cache_read_tokens / cache_write_tokens /
    reported_cost) — to `work_dir/state/model_usage.jsonl`. `work_dir` is the
    agent log dir registered in patcher.py, so this lands at
    `log_dir/agent/state/model_usage.jsonl`, exactly where the evidence
    collector's glob already looks. Never raises: a logging miss must not fail
    a patch attempt.
    """
    try:
        if not stdout_log.is_file():
            return
        usage: dict = {}
        cost = 0.0
        is_error = False
        for raw in stdout_log.read_text(errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            # The final `result` event holds cumulative usage; prefer it.
            if event.get("type") == "result":
                usage = event.get("usage") or usage
                cost = float(event.get("total_cost_usd") or cost or 0)
                is_error = bool(event.get("is_error", False))
            # Fallback: accumulate per-message usage if no result event appears.
            elif not usage and isinstance(event.get("message"), dict):
                msg_usage = event["message"].get("usage")
                if isinstance(msg_usage, dict):
                    usage = msg_usage
        fresh = int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
        record = {
            "timestamp": time.time(),
            "worker_id": "patcher",
            "task_type": "patch",
            "model": str(model or os.environ.get("ANTHROPIC_MODEL", "default")),
            "fresh_tokens": fresh,
            "cache_read_tokens": int(usage.get("cache_read_input_tokens", 0) or 0),
            "cache_write_tokens": int(usage.get("cache_creation_input_tokens", 0) or 0),
            "reported_cost": float(cost or 0),
            "estimated_litellm_cost": 0.0,
            "refusal": False,
            "success": not is_error,
        }
        state_dir = work_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        with (state_dir / "model_usage.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
            stream.flush()
    except Exception as exc:  # pragma: no cover - best-effort accounting
        logger.warning("Could not record patcher model usage: %s", exc)


def _load_section(section_name: str) -> str:
    section_path = _SECTIONS_DIR / section_name
    return section_path.read_text()


def _load_prompt_templates() -> dict[str, str]:
    return {
        "agents_md": _TEMPLATE_PATH.read_text(),
        "workflow_pov": _load_section("workflow_pov.md"),
        "workflow_static": _load_section("workflow_static.md"),
        "pov_present": _load_section("pov_present.md"),
        "bug_candidates_present": _load_section("bug_candidates_present.md"),
        "pre_submit": _load_section("pre_submit.md"),
        "diff_present": _load_section("diff_present.md"),
        "seed_present": _load_section("seed_present.md"),
    }


def _md_inline(value: str) -> str:
    """Return a markdown-safe inline code span."""
    ticks = 1
    while "`" * ticks in value:
        ticks += 1
    fence = "`" * ticks
    return f"{fence}{value}{fence}"


def _snapshot_patch_state(patches_dir: Path) -> dict[str, tuple[int, int]]:
    """Capture patch file state by name -> (mtime_ns, size)."""
    state: dict[str, tuple[int, int]] = {}
    for p in patches_dir.glob("*.diff"):
        try:
            st = p.stat()
        except OSError:
            continue
        state[p.name] = (st.st_mtime_ns, st.st_size)
    return state


def _changed_patches(
    before: dict[str, tuple[int, int]], patches_dir: Path
) -> list[str]:
    """Return sorted patch names that are new or modified since snapshot."""
    now = _snapshot_patch_state(patches_dir)
    return sorted(name for name, state in now.items() if before.get(name) != state)


def _list_input_files(input_dir: Path, *, non_empty_only: bool = False) -> list[Path]:
    files = sorted(f for f in input_dir.rglob("*") if f.is_file() and not f.name.startswith("."))
    if not non_empty_only:
        return files
    return [f for f in files if f.read_text(errors="replace").strip()]


def setup(source_dir: Path, config: dict) -> None:
    """One-time agent configuration.

    - Sets Claude-specific env vars (ANTHROPIC_BASE_URL, AUTH_TOKEN, IS_SANDBOX)
    - Writes .claude.json config
    - Writes CLAUDE.md into source_dir with libCRS tool docs + workflow
    """
    try:
        ver = subprocess.run(
            ["claude", "--version"], capture_output=True, text=True, timeout=10,
        )
        logger.info("Claude Code CLI version: %s", ver.stdout.strip() or ver.stderr.strip())
    except Exception as e:
        logger.warning("Failed to get Claude Code version: %s", e)

    llm_api_url = config.get("llm_api_url", "")
    llm_api_key = config.get("llm_api_key", "")

    os.environ["IS_SANDBOX"] = "1"

    oauth_token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
    if llm_api_url and llm_api_key:
        # A proxy is configured (LiteLLM in front of the organizer key), which
        # only happens in --auth-mode litellm. The proxy takes precedence and any
        # CLAUDE_CODE_OAUTH_TOKEN that leaked into the container (compose
        # passthrough, docker .env auto-load, a stray host export) is cleared, so
        # the patcher cannot silently fall back to a personal Anthropic account.
        # Patches are the dominant scoring term, so a flattered $0-metered OAuth
        # run hides how the patcher performs on the competition path.
        if oauth_token:
            logger.warning(
                "CLAUDE_CODE_OAUTH_TOKEN is set but an LLM proxy is configured; "
                "ignoring the OAuth token so the patcher uses the proxy (organizer key)"
            )
            os.environ.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
        os.environ["ANTHROPIC_BASE_URL"] = llm_api_url
        os.environ["ANTHROPIC_AUTH_TOKEN"] = llm_api_key
        os.environ["ANTHROPIC_API_KEY"] = ""
        logger.info("Claude Code configured with LiteLLM proxy: %s", llm_api_url)
        logger.info("ANTHROPIC_MODEL: %s", os.environ.get("ANTHROPIC_MODEL", "(default)"))
        logger.info("CLAUDE_CODE_SUBAGENT_MODEL: %s", os.environ.get("CLAUDE_CODE_SUBAGENT_MODEL", "(default)"))
        logger.info("ANTHROPIC_DEFAULT_OPUS_MODEL: %s", os.environ.get("ANTHROPIC_DEFAULT_OPUS_MODEL", "(default)"))
        logger.info("ANTHROPIC_DEFAULT_SONNET_MODEL: %s", os.environ.get("ANTHROPIC_DEFAULT_SONNET_MODEL", "(default)"))
        logger.info("ANTHROPIC_DEFAULT_HAIKU_MODEL: %s", os.environ.get("ANTHROPIC_DEFAULT_HAIKU_MODEL", "(default)"))
    elif oauth_token:
        logger.info("CLAUDE_CODE_OAUTH_TOKEN found, using OAuth authentication (no LLM proxy configured)")
    else:
        logger.warning("No LLM API URL/key set, Claude Code may not work")

    # Write Claude JSON config
    claude_config = {
        "numStartups": 0,
        "autoUpdaterStatus": "disabled",
        "userID": "-",
        "hasCompletedOnboarding": True,
        "lastOnboardingVersion": "1.0.0",
        "projects": {
            str(source_dir): {
                "hasTrustDialogAccepted": True,
                "hasCompletedProjectOnboarding": True,
            }
        },
    }
    claude_json = Path.home() / ".claude.json"
    claude_json.write_text(json.dumps(claude_config))
    claude_json.chmod(0o600)
    logger.info("Wrote Claude config to %s", claude_json)

    # Global gitignore so runtime instructions never leak into patches.
    global_gitignore = Path.home() / ".gitignore"
    existing = ""
    if global_gitignore.exists():
        existing = global_gitignore.read_text(errors="replace")
    lines = [line.rstrip("\n") for line in existing.splitlines()]
    if "CLAUDE.md" not in lines:
        lines.append("CLAUDE.md")
    global_gitignore.write_text("\n".join(lines).rstrip("\n") + "\n")
    try:
        git_cfg = subprocess.run(
            ["git", "config", "--global", "core.excludesFile", str(global_gitignore)],
            capture_output=True,
        )
        if git_cfg.returncode != 0:
            logger.warning(
                "Failed to set global git excludesFile: %s",
                git_cfg.stderr.decode(errors="replace") if isinstance(git_cfg.stderr, bytes) else git_cfg.stderr,
            )
    except OSError as e:
        logger.warning("Failed to run git config for excludesFile: %s", e)

    logger.info("Agent setup complete")


def _write_agent_status(work_dir: Path, **fields) -> None:
    """Persist raw run facts so the launcher's model-health classifier can decide
    whether a model is unreachable (skip it) or merely produced no patch."""
    try:
        state_dir = work_dir / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "agent-result.json").write_text(json.dumps(fields, sort_keys=True))
    except OSError as error:
        logger.warning("Could not write agent status: %s", error)


def _read_tail(path: Path, max_chars: int) -> str:
    try:
        return Path(path).read_text(errors="replace")[-max_chars:]
    except OSError:
        return ""


def probe_model(model: str, *, timeout_seconds: float, cancel_event: threading.Event | None = None) -> str:
    """Short liveness probe for one model.

    Returns '' when the model answers or the verdict is ambiguous (fail-safe:
    treat as healthy), or a cooling class ('endpoint_down' | 'protocol_error' |
    'rate_limited' | 'refusal') on a DEFINITIVE provider failure. Never raises.
    """
    from patcher_core.health import classify_error

    if cancel_event is not None and cancel_event.is_set():
        return ""
    cmd = [
        "claude", "-p", "--dangerously-skip-permissions", "--model", model,
        "--tools", "Read", "--allowedTools", "Read", "--max-turns", "3",
    ]
    env = os.environ.copy()
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = model
    try:
        proc = subprocess.run(
            cmd,
            input=(
                "Use the Read tool exactly once to read /etc/hostname. After "
                "receiving its result, reply with the single token "
                "PATCHER_PROBE_OK and nothing else."
            ),
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_seconds)),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return "endpoint_down"  # no response within the probe window -> unreachable
    except OSError:
        return ""  # cannot even launch the CLI -> cannot prove the model is down
    if proc.returncode == 0 and "PATCHER_PROBE_OK" in (proc.stdout or ""):
        return ""
    # Nonzero / unexpected output: only cool on a recognized failure class;
    # anything else is ambiguous and stays healthy.
    return classify_error((proc.stderr or "") + "\n" + (proc.stdout or ""))


def run(
    source_dir: Path,
    pov_dir: Path,
    bug_candidate_dir: Path,
    diff_dir: Path,
    seed_dir: Path,
    harness: str,
    patches_dir: Path,
    work_dir: Path,
    *,
    language: str = "c",
    sanitizer: str = "address",
    timeout_seconds: float | None = None,
    retry_feedback_path: Path | None = None,
    cancel_event: threading.Event | None = None,
    model: str | None = None,
    repair_context_path: Path | None = None,
    clean_source_dir: Path | None = None,
) -> bool:
    """Launch Claude Code in agentic mode to autonomously fix the vulnerability.

    The input directories contain boot-time evidence fetched by the patcher.
    This function discovers any files it wants from those directories, then
    writes available evidence and CLAUDE.md (with concrete paths).
    Claude Code autonomously analyzes, edits, builds, tests, iterates, and
    writes the final .diff to patches_dir. In gated mode this is an isolated
    candidate directory; only the launcher can promote it for submission.

    Returns True if a patch file was produced in patches_dir.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        templates = _load_prompt_templates()
    except OSError as e:
        logger.error("Failed to load prompt template(s): %s", e)
        return False

    povs = _list_input_files(pov_dir)
    bug_candidates = _list_input_files(bug_candidate_dir)
    diffs = _list_input_files(diff_dir, non_empty_only=True)
    seeds = _list_input_files(seed_dir)

    pov_sections = []
    for pov_path in povs:
        pov_sections.append(
            f"- POV: {_md_inline(str(pov_path))}\n"
            f"  Reproduce/Test: {_md_inline(f'libCRS run-pov {pov_path} <response_dir> --harness {harness} [--rebuild-id <rebuild_id>]')}"
        )

    prepared_source = clean_source_dir or (work_dir / "clean-src")
    fmt_vars = dict(source_dir=source_dir, work_dir=work_dir)
    if pov_sections:
        pov_list = "\n".join(pov_sections)
        pov_section = templates["pov_present"].format(
            pov_count=len(povs),
            pov_list=pov_list,
        )
        workflow_section = templates["workflow_pov"].format(**fmt_vars)
        pre_submit_pov = "- [ ] `retcode` = 0 for EVERY provided POV variant\n"
    else:
        pov_section = ""
        workflow_section = templates["workflow_static"].format(**fmt_vars)
        pre_submit_pov = ""

    bug_candidate_list = "\n".join(f"- {_md_inline(str(p))}" for p in bug_candidates)
    if bug_candidate_list:
        bug_candidate_section = templates["bug_candidates_present"].format(
            bug_candidate_list=bug_candidate_list
        )
    else:
        bug_candidate_section = ""

    diff_list = "\n".join(f"- {_md_inline(str(p))}" for p in diffs)
    if diff_list:
        diff_section = templates["diff_present"].format(diff_list=diff_list)
    else:
        diff_section = ""

    seed_list = "\n".join(f"- {_md_inline(str(p))}" for p in seeds)
    if seed_list:
        seed_section = templates["seed_present"].format(seed_list=seed_list)
    else:
        seed_section = ""

    if diffs:
        diff_validation_hint = (
            "- [ ] Patch considers the provided diff context when relevant\n"
        )
    else:
        diff_validation_hint = ""

    pre_submit_section = templates["pre_submit"].format(
        pov_line=pre_submit_pov,
        diff_line=diff_validation_hint,
    )

    if repair_context_path is not None:
        if clean_source_dir is not None:
            source_instruction = (
                f"Prepared clean target source: {_md_inline(str(prepared_source))}. "
                "Use this tree for edits and diff generation. Do not download a second copy."
            )
        else:
            source_instruction = (
                f"A prepared clean source is unavailable. Download `target-source` to "
                f"{_md_inline(str(prepared_source))} before editing."
            )
        repair_context_section = (
            "## Prepared Repair Context\n\n"
            f"The launcher already reproduced the supplied POV(s). Read "
            f"{_md_inline(str(repair_context_path))} first. It contains a bounded "
            "sanitizer summary, project stack frames, and nearby source when available. "
            "Treat the crash location as a starting point, not proof of root cause.\n\n"
            f"{source_instruction} "
            "Do not replay the original unpatched POV merely to rediscover facts already "
            "present in the packet; replay it only if the packet is missing, ambiguous, "
            "or conflicts with the source.\n"
        )
    else:
        repair_context_section = ""

    claude_md = templates["agents_md"].format(
        language=language,
        sanitizer=sanitizer,
        source_dir=source_dir,
        work_dir=work_dir,
        harness=harness,
        patches_dir=patches_dir,
        workflow_section=workflow_section,
        pov_section=pov_section,
        bug_candidate_section=bug_candidate_section,
        seed_section=seed_section,
        pre_submit_section=pre_submit_section,
        diff_section=diff_section,
        repair_context_section=repair_context_section,
    )
    (source_dir / "CLAUDE.md").write_text(claude_md)

    target = os.environ.get("OSS_CRS_TARGET", source_dir.name)

    prompt_lines = [
        f"Fix the {sanitizer} vulnerability in project {_md_inline(target)} (harness: {_md_inline(harness)}).",
        "",
        "Available evidence:",
        f"- POV variants: {len(povs)}",
        f"- Bug-candidate files: {len(bug_candidates)}",
        f"- Diff files: {len(diffs)}",
        f"- Seed files: {len(seeds)}",
    ]
    if repair_context_path is not None:
        prompt_lines.append(f"- Prepared repair context: {_md_inline(str(repair_context_path))}")
        if clean_source_dir is not None:
            prompt_lines.append(f"- Prepared clean target source: {_md_inline(str(prepared_source))}")
    if povs:
        pov_files = " ".join(_md_inline(str(p)) for p in povs)
        prompt_lines.append(f"- POV files: {pov_files}")
    if bug_candidates:
        bug_files = " ".join(_md_inline(str(p)) for p in bug_candidates)
        prompt_lines.append(f"- Bug-candidate report files: {bug_files}")
    if diffs:
        diff_files = " ".join(_md_inline(str(p)) for p in diffs)
        prompt_lines.append(f"- Diff files: {diff_files}")
    if seeds:
        seed_files = " ".join(_md_inline(str(p)) for p in seeds)
        prompt_lines.append(f"- Seed files: {seed_files}")
    prompt_lines.extend(
        [
            "",
            "Read CLAUDE.md for workflow, tools, and submission instructions.",
            "Start with the prepared repair context when present, confirm the source condition, and produce the smallest candidate supported by the evidence.",
        ]
    )
    if retry_feedback_path is not None:
        prompt_lines.extend(
            [
                "",
                f"A previous candidate failed deterministic verification. Read the structured feedback at {_md_inline(str(retry_feedback_path))} and address that failure before producing a new candidate.",
            ]
        )
    prompt = "\n".join(prompt_lines)

    stdout_log = work_dir / "claude_stdout.log"
    stderr_log = work_dir / "claude_stderr.log"

    system_prompt = (
        f"You are an expert security engineer and software developer fixing a {sanitizer} vulnerability in `{target}` ({language}). "
        "Read and follow CLAUDE.md."
    )

    cmd = [
        "claude",
        "-p",
        "--verbose",
        "--dangerously-skip-permissions",
        "--output-format", "stream-json",
        "--append-system-prompt", system_prompt,
    ]
    # Per-attempt model override (patcher fallback rotation). Overrides
    # ANTHROPIC_MODEL for this invocation so a later attempt can try a different
    # model when the previous one refused, rate-limited, or produced a failing
    # patch. When unset, Claude Code uses its ANTHROPIC_MODEL env default.
    if model:
        cmd += ["--model", model]
        logger.info("Claude Code model override: %s", model)

    existing_patches = _snapshot_patch_state(patches_dir)

    started = time.monotonic()
    timed_out = False
    cancelled = False
    try:
        with open(stdout_log, "w") as out_f, open(stderr_log, "w") as err_f:
            child_env = os.environ.copy()
            if model:
                child_env["CLAUDE_CODE_SUBAGENT_MODEL"] = model
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=out_f,
                stderr=err_f,
                text=True,
                cwd=source_dir,
                env=child_env,
                start_new_session=True,
            )
            try:
                proc.stdin.write(prompt)
                proc.stdin.close()
                chosen_timeout = timeout_seconds if timeout_seconds is not None else (AGENT_TIMEOUT or None)
                wait_deadline = time.monotonic() + chosen_timeout if chosen_timeout is not None else None
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise subprocess.TimeoutExpired(cmd, chosen_timeout or 0)
                    poll_timeout = 0.5
                    if wait_deadline is not None:
                        remaining = wait_deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd, chosen_timeout)
                        poll_timeout = min(poll_timeout, remaining)
                    try:
                        proc.wait(timeout=poll_timeout)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                logger.info("Claude Code exit code: %d", proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                cancelled = bool(cancel_event is not None and cancel_event.is_set())
                reason = "cancelled" if cancelled else "timed out"
                logger.warning("Claude Code %s (%ss), killing process tree", reason, chosen_timeout)
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    time.sleep(2)
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
    except Exception as e:
        logger.error("Error running Claude Code: %s", e)
        _write_agent_status(
            work_dir, produced=False, exit_code=None, timed_out=timed_out,
            cancelled=cancelled, elapsed_seconds=round(time.monotonic() - started, 3),
            model=model, stderr_tail=str(e)[-4000:], stdout_tail="",
        )
        return False

    subprocess.run(
        ["chmod", "-R", "og+rX", str(Path.home() / ".claude")],
        capture_output=True,
    )

    # Record token usage the same way the Finder does, so the ledger's P tok
    # column is populated from collected evidence instead of showing 0.
    _write_model_usage(work_dir, stdout_log, model)

    exit_code = proc.returncode
    if exit_code != 0:
        logger.warning("Claude Code failed (rc=%d), see %s", exit_code, stderr_log)

    changed_patches = _changed_patches(existing_patches, patches_dir)
    produced = bool(changed_patches)
    # Raw facts for the launcher's model-health classifier (endpoint_down /
    # protocol_error / rate_limited / refusal vs. a plain "answered but no patch").
    _write_agent_status(
        work_dir, produced=produced, exit_code=exit_code, timed_out=timed_out,
        cancelled=cancelled, elapsed_seconds=round(time.monotonic() - started, 3),
        model=model, stderr_tail=_read_tail(stderr_log, 4000),
        stdout_tail=_read_tail(stdout_log, 4000),
    )
    if produced:
        logger.info(
            "Agent produced %d updated/new patch(es): %s",
            len(changed_patches),
            changed_patches,
        )
        return True

    logger.info("Agent did not produce a patch")
    return False
