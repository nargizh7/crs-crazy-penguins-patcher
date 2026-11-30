import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from patcher_core.candidates import inspect_candidate
from patcher_core.evidence import EvidenceStore, GateResult
from patcher_core.limits import BudgetExpired, Deadline, RunCancelled
from patcher_core.policy import PolicyConfig, validate_patch
from patcher_core.promotion import SubmitOnce, promote
from patcher_core.runtime import GatedRuntime, RuntimeConfig
from patcher_core.verifier import VerificationConfig, Verifier


def make_repo(root: Path) -> tuple[Path, bytes]:
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "example.c").write_text("int value = 1;\n")
    subprocess.run(["git", "add", "example.c"], cwd=root, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "initial"],
        cwd=root,
        check=True,
    )
    (root / "example.c").write_text("int value = 2;\n")
    patch = subprocess.run(["git", "diff", "--binary"], cwd=root, check=True, capture_output=True).stdout
    subprocess.run(["git", "checkout", "--", "example.c"], cwd=root, check=True)
    return root, patch


def candidate_file(root: Path, data: bytes) -> Path:
    path = root / "candidate.diff"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_evidence_store_writes_atomic_state_and_history(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    store.transition("collecting", count=1)
    store.transition("verified", digest="abc")

    assert json.loads(store.state_path.read_text())["state"] == "verified"
    events = [json.loads(line) for line in store.events_path.read_text().splitlines()]
    assert [event["state"] for event in events] == ["collecting", "verified"]
    assert store.state_path.stat().st_mode & 0o777 == 0o644


def test_deadline_caps_operations_and_expires() -> None:
    clock_value = [10.0]
    deadline = Deadline(5, clock=lambda: clock_value[0])
    assert deadline.timeout(30) == 5
    clock_value[0] = 15.0
    with pytest.raises(BudgetExpired):
        deadline.check()


def test_deadline_observes_cancellation() -> None:
    deadline = Deadline(5)
    deadline.cancel()
    with pytest.raises(RunCancelled):
        deadline.check()


def test_candidate_rejects_symlink_empty_and_size_limit(tmp_path: Path) -> None:
    empty = candidate_file(tmp_path, b"")
    with pytest.raises(ValueError, match="empty"):
        inspect_candidate(empty, 100)
    empty.write_bytes(b"12345")
    with pytest.raises(ValueError, match="exceeds"):
        inspect_candidate(empty, 4)
    link = tmp_path / "linked.diff"
    link.symlink_to(empty)
    with pytest.raises(ValueError, match="non-symlink"):
        inspect_candidate(link, 100)


def test_candidate_discovery_rejects_multiple_outputs(tmp_path: Path) -> None:
    from patcher_core.candidates import wait_for_candidate

    candidate_file(tmp_path, b"one\n")
    (tmp_path / "second.diff").write_bytes(b"two\n")
    with pytest.raises(ValueError, match="more than one"):
        wait_for_candidate(tmp_path, max_bytes=100, timeout_seconds=0.1)


def test_policy_accepts_applicable_text_patch(tmp_path: Path) -> None:
    repo, patch = make_repo(tmp_path / "repo")
    candidate = inspect_candidate(candidate_file(tmp_path, patch), 4096)

    result = validate_patch(candidate, repo, PolicyConfig(), timeout_seconds=5)

    assert result.passed
    assert result.details["paths"] == ["example.c"]
    assert result.details["changed_lines"] == 2


def test_policy_parses_rename_paths(tmp_path: Path) -> None:
    repo, _ = make_repo(tmp_path / "repo")
    subprocess.run(["git", "mv", "example.c", "renamed.c"], cwd=repo, check=True)
    patch = subprocess.run(["git", "diff", "--cached"], cwd=repo, check=True, capture_output=True).stdout
    subprocess.run(["git", "reset", "--hard", "-q", "HEAD"], cwd=repo, check=True)
    candidate = inspect_candidate(candidate_file(tmp_path, patch), 4096)
    result = validate_patch(candidate, repo, PolicyConfig(), timeout_seconds=5)
    assert result.passed
    assert result.details["paths"] == ["example.c", "renamed.c"]


def test_policy_rejects_rename_from_protected_path(tmp_path: Path) -> None:
    repo, _ = make_repo(tmp_path / "repo")
    protected = repo / ".aixcc"
    protected.mkdir()
    (protected / "reference.txt").write_text("secret\n")
    subprocess.run(["git", "add", ".aixcc/reference.txt"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "protected"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "mv", ".aixcc/reference.txt", "reference.txt"], cwd=repo, check=True)
    patch = subprocess.run(["git", "diff", "--cached"], cwd=repo, check=True, capture_output=True).stdout
    subprocess.run(["git", "reset", "--hard", "-q", "HEAD"], cwd=repo, check=True)
    candidate = inspect_candidate(candidate_file(tmp_path, patch), 4096)
    result = validate_patch(candidate, repo, PolicyConfig(), timeout_seconds=5)
    assert not result.passed
    assert result.reason == "patch contains disallowed paths"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"not a patch\n", "malformed"),
        (b"diff --git a/image b/image\nGIT binary patch\nliteral 1\nA\n", "binary"),
    ],
)
def test_policy_rejects_malformed_and_binary_patches(tmp_path: Path, data: bytes, reason: str) -> None:
    repo, _ = make_repo(tmp_path / "repo")
    candidate = inspect_candidate(candidate_file(tmp_path, data), 4096)
    result = validate_patch(candidate, repo, PolicyConfig(), timeout_seconds=5)
    assert not result.passed
    assert reason in result.reason


def test_policy_enforces_path_and_line_limits(tmp_path: Path) -> None:
    repo, patch = make_repo(tmp_path / "repo")
    candidate = inspect_candidate(candidate_file(tmp_path, patch), 4096)

    denied = validate_patch(
        candidate,
        repo,
        PolicyConfig(allowed_paths=("src/**",)),
        timeout_seconds=5,
    )
    line_limited = validate_patch(
        candidate,
        repo,
        PolicyConfig(max_changed_lines=1),
        timeout_seconds=5,
    )

    assert denied.reason == "patch contains disallowed paths"
    assert line_limited.reason == "changed-line limit exceeded"


def test_policy_rejects_path_traversal(tmp_path: Path) -> None:
    repo, _ = make_repo(tmp_path / "repo")
    traversal = (
        b"diff --git a/../../escape.c b/../../escape.c\n"
        b"new file mode 100644\n--- /dev/null\n+++ b/../../escape.c\n"
        b"@@ -0,0 +1 @@\n+escaped\n"
    )
    candidate = inspect_candidate(candidate_file(tmp_path, traversal), 4096)
    result = validate_patch(candidate, repo, PolicyConfig(), timeout_seconds=5)
    assert not result.passed
    assert result.reason in {"patch contains disallowed paths", "git rejected malformed patch"}


def test_promotion_preserves_digest_and_submit_once(tmp_path: Path) -> None:
    path = candidate_file(tmp_path, b"patch bytes\n")
    candidate = inspect_candidate(path, 100)
    promoted = promote(candidate, tmp_path / "patches")
    calls = []
    submitter = SubmitOnce()
    submitter.submit(lambda data_type, item: calls.append((data_type, item)), "patch", promoted)

    assert promoted.read_bytes() == path.read_bytes()
    assert calls == [("patch", promoted)]
    with pytest.raises(RuntimeError, match="already attempted"):
        submitter.submit(lambda *_: None, "patch", promoted)


def test_promotion_rejects_post_verification_mutation(tmp_path: Path) -> None:
    path = candidate_file(tmp_path, b"original\n")
    candidate = inspect_candidate(path, 100)
    path.write_bytes(b"mutated\n")
    with pytest.raises(ValueError, match="mutated"):
        promote(candidate, tmp_path / "patches")


class ResponseRunner:
    def __init__(
        self,
        *,
        omit_test_retcode: bool = False,
        no_suite: bool = False,
        sanitizer_after_patch: bool = False,
        missing_rebuild_id: bool = False,
        reproduction_sanitizer: bool = True,
        mismatch_reproduction_status: bool = False,
    ) -> None:
        self.omit_test_retcode = omit_test_retcode
        self.no_suite = no_suite
        self.sanitizer_after_patch = sanitizer_after_patch
        self.missing_rebuild_id = missing_rebuild_id
        self.reproduction_sanitizer = reproduction_sanitizer
        self.mismatch_reproduction_status = mismatch_reproduction_status

    def __call__(self, command, timeout):
        response_dir = Path(command[3])
        action = command[1]
        if action == "apply-patch-build":
            (response_dir / "retcode").write_text("0\n")
            if not self.missing_rebuild_id:
                (response_dir / "rebuild_id").write_text("build-123\n")
        elif action == "run-pov":
            patched = "--rebuild-id" in command
            (response_dir / "retcode").write_text("0\n" if patched else "1\n")
            if not patched and self.reproduction_sanitizer:
                (response_dir / "stderr.log").write_text(
                    "ERROR: AddressSanitizer: heap-buffer-overflow\n"
                )
            if self.sanitizer_after_patch and patched:
                (response_dir / "stderr.log").write_text("ERROR: AddressSanitizer: heap-buffer-overflow\n")
        elif action == "apply-patch-test":
            if not self.omit_test_retcode:
                (response_dir / "retcode").write_text("0\n")
            if self.no_suite:
                (response_dir / "stdout.log").write_text("test.sh not found; skipping tests\n")
        returncode = 0
        if action == "run-pov" and "--rebuild-id" not in command:
            returncode = 0 if self.mismatch_reproduction_status else 1
        return subprocess.CompletedProcess(command, returncode, stdout=b"", stderr=b"")


def make_verifier(tmp_path: Path, runner) -> Verifier:
    return Verifier(
        root=tmp_path / "verification",
        harness="harness",
        deadline=Deadline(30),
        config=VerificationConfig(5, 5, 5),
        runner=runner,
    )


def test_verifier_reproduces_then_builds_replays_and_tests(tmp_path: Path) -> None:
    candidate = inspect_candidate(candidate_file(tmp_path, b"patch\n"), 100)
    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(tmp_path, ResponseRunner())

    assert verifier.reproduce([pov]).passed
    result = verifier.verify(candidate, [pov], "first")

    assert result.passed
    assert result.details["build"]["rebuild_id"] == "build-123"
    assert result.details["test_status"] == "passed"


def test_verifier_reproduction_requires_matching_client_status(tmp_path: Path) -> None:
    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(
        tmp_path,
        ResponseRunner(mismatch_reproduction_status=True),
    )

    result = verifier.reproduce([pov])

    assert not result.passed
    assert result.reason == "incomplete PoV reproduction result"


def test_verifier_reproduction_requires_sanitizer_crash(tmp_path: Path) -> None:
    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(
        tmp_path,
        ResponseRunner(reproduction_sanitizer=False),
    )

    result = verifier.reproduce([pov])

    assert not result.passed
    assert "without a relevant sanitizer crash" in result.reason


def test_verifier_reproduction_evidence_is_bounded(tmp_path: Path) -> None:
    class LargeLogRunner(ResponseRunner):
        def __call__(self, command, timeout):
            result = super().__call__(command, timeout)
            if command[1] == "run-pov" and "--rebuild-id" not in command:
                response_dir = Path(command[3])
                (response_dir / "stderr.log").write_text(
                    "x" * 20_000 + "\nERROR: AddressSanitizer: heap-buffer-overflow\n"
                )
            return result

    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(tmp_path, LargeLogRunner())

    result = verifier.reproduce([pov])

    assert result.passed
    stderr = result.details["responses"][0]["stderr"]
    assert len(stderr) <= 12_000
    assert "AddressSanitizer" in stderr


def test_verifier_reproduction_timeout_fails_closed(tmp_path: Path) -> None:
    def timeout_runner(command, timeout):
        raise subprocess.TimeoutExpired(command, timeout, stderr=b"partial output")

    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(tmp_path, timeout_runner)

    result = verifier.reproduce([pov])

    assert not result.passed
    assert result.reason == "incomplete PoV reproduction result"
    assert result.details["responses"][0]["process_returncode"] == 124
    assert result.details["responses"][0]["retcode"] is None


def test_verifier_requires_test_retcode_or_explicit_no_suite(tmp_path: Path) -> None:
    first = inspect_candidate(candidate_file(tmp_path / "first", b"patch\n"), 100)
    missing = make_verifier(tmp_path / "missing", ResponseRunner(omit_test_retcode=True))
    result = missing.verify(first, [], "pass")
    assert not result.passed
    assert result.stage == "tests"

    second = inspect_candidate(candidate_file(tmp_path / "second", b"patch\n"), 100)
    skipped = make_verifier(
        tmp_path / "skipped",
        ResponseRunner(omit_test_retcode=True, no_suite=True),
    )
    skipped_result = skipped.verify(second, [], "pass")
    assert skipped_result.passed
    assert skipped_result.details["test_status"] == "skipped_no_suite"


def test_verifier_rejects_sanitizer_signature_even_with_zero_retcode(tmp_path: Path) -> None:
    candidate = inspect_candidate(candidate_file(tmp_path, b"patch\n"), 100)
    pov = tmp_path / "pov"
    pov.write_bytes(b"input")
    verifier = make_verifier(tmp_path, ResponseRunner(sanitizer_after_patch=True))
    result = verifier.verify(candidate, [pov], "pass")
    assert not result.passed
    assert result.stage == "pov"


def test_verifier_requires_rebuild_id(tmp_path: Path) -> None:
    candidate = inspect_candidate(candidate_file(tmp_path, b"patch\n"), 100)
    verifier = make_verifier(tmp_path, ResponseRunner(missing_rebuild_id=True))
    result = verifier.verify(candidate, [], "pass")
    assert not result.passed
    assert result.stage == "build"


class CandidateAgent:
    def __init__(self, patches: list[bytes]) -> None:
        self.patches = patches
        self.calls = []

    def run(
        self,
        source_dir,
        pov_dir,
        bug_candidate_dir,
        diff_dir,
        seed_dir,
        harness,
        patches_dir,
        work_dir,
        *,
        language="c",
        sanitizer="address",
        timeout_seconds=None,
        retry_feedback_path=None,
    ):
        self.calls.append((patches_dir, retry_feedback_path))
        (patches_dir / "candidate.diff").write_bytes(self.patches[len(self.calls) - 1])
        return True


class AlwaysPassVerifier:
    def reproduce(self, povs):
        return GateResult("reproduction", True, "reproduced", {})

    def verify(self, candidate, povs, pass_name):
        return GateResult("verification", True, f"{pass_name} passed", {})


def make_runtime(tmp_path: Path, agent: CandidateAgent, patch: bytes) -> tuple[GatedRuntime, list]:
    source = tmp_path / "fuzz-source"
    source.mkdir(parents=True)
    clean, _ = make_repo(tmp_path / "clean")
    submitted = []
    crs = SimpleNamespace(submit=lambda kind, path: submitted.append((kind, path)))
    runtime = GatedRuntime(
        crs=crs,
        patch_data_type="patch",
        agent=agent,
        source_dir=source,
        work_dir=tmp_path / "work",
        patches_dir=tmp_path / "official-patches",
        pov_dir=tmp_path / "povs",
        bug_candidate_dir=tmp_path / "bugs",
        diff_dir=tmp_path / "diffs",
        seed_dir=tmp_path / "seeds",
        harness="harness",
        language="c",
        sanitizer="address",
        config=RuntimeConfig(
            run_budget_seconds=30,
            agent_attempt_seconds=5,
            verification_reserve_seconds=1,
            max_attempts=len(agent.patches),
            candidate_wait_seconds=1,
            allow_no_pov=True,
            verification=VerificationConfig(5, 5, 5),
        ),
        reset_source=lambda _: None,
    )
    for directory in (runtime.pov_dir, runtime.bug_candidate_dir, runtime.diff_dir, runtime.seed_dir):
        directory.mkdir()
    runtime.verifier = AlwaysPassVerifier()
    runtime._download_clean_source = lambda attempt_root: (
        clean,
        GateResult("source", True, "downloaded", {}),
    )
    return runtime, submitted


def test_runtime_isolates_candidate_verifies_twice_promotes_and_submits(tmp_path: Path) -> None:
    _, patch = make_repo(tmp_path / "patch-origin")
    agent = CandidateAgent([patch])
    runtime, submitted = make_runtime(tmp_path / "runtime", agent, patch)

    assert runtime.run()
    assert len(submitted) == 1
    assert submitted[0][1].parent == runtime.patches_dir
    assert agent.calls[0][0] != runtime.patches_dir
    assert runtime.evidence.state_path.exists()
    assert json.loads(runtime.evidence.state_path.read_text())["state"] == "submitted"


def test_runtime_retries_with_structured_feedback(tmp_path: Path) -> None:
    _, patch = make_repo(tmp_path / "patch-origin")
    agent = CandidateAgent([b"not a patch\n", patch])
    runtime, submitted = make_runtime(tmp_path / "runtime", agent, patch)

    assert runtime.run()
    assert len(agent.calls) == 2
    feedback = agent.calls[1][1]
    assert feedback is not None
    assert json.loads(feedback.read_text())["stage"] == "policy"
    assert len(submitted) == 1


def test_runtime_fails_closed_without_pov_by_default(tmp_path: Path) -> None:
    _, patch = make_repo(tmp_path / "patch-origin")
    agent = CandidateAgent([patch])
    runtime, submitted = make_runtime(tmp_path / "runtime", agent, patch)
    object.__setattr__(runtime.config, "allow_no_pov", False)

    assert not runtime.run()
    assert agent.calls == []
    assert submitted == []
    assert json.loads(runtime.evidence.state_path.read_text())["state"] == "unresolved"


def test_runtime_records_cancellation_without_submission(tmp_path: Path) -> None:
    _, patch = make_repo(tmp_path / "patch-origin")
    agent = CandidateAgent([patch])
    runtime, submitted = make_runtime(tmp_path / "runtime", agent, patch)
    runtime.cancel()
    assert not runtime.run()
    assert submitted == []
    assert json.loads(runtime.evidence.state_path.read_text())["state"] == "cancelled"


def test_patcher_models_rotate_across_attempts(tmp_path: Path) -> None:
    from dataclasses import replace

    class ModelAgent:
        def __init__(self) -> None:
            self.patches = [b"a", b"b", b"c"]

        def run(self, source_dir, pov_dir, bug_candidate_dir, diff_dir, seed_dir,
                harness, patches_dir, work_dir, *, model=None, **_kw):
            return True

    runtime, _ = make_runtime(tmp_path, ModelAgent(), b"patch")
    runtime.config = replace(runtime.config, models=("primary-model", "fallback-model"))

    k1 = runtime._agent_kwargs(tmp_path / "c1", tmp_path / "w1", None, attempt=1)
    k2 = runtime._agent_kwargs(tmp_path / "c2", tmp_path / "w2", None, attempt=2)
    k3 = runtime._agent_kwargs(tmp_path / "c3", tmp_path / "w3", None, attempt=3)

    # Attempt 1 -> cheap primary; later attempts stay on the stronger fallback.
    assert k1["model"] == "primary-model"
    assert k2["model"] == "fallback-model"
    assert k3["model"] == "fallback-model"


def test_patcher_bounds_first_cheap_attempt_and_preserves_later_timeout(tmp_path: Path) -> None:
    from dataclasses import replace

    class ModelAgent:
        patches = [b"one", b"two"]

        def run(self, source_dir, pov_dir, bug_candidate_dir, diff_dir, seed_dir,
                harness, patches_dir, work_dir, *, model=None, timeout_seconds=None, **_kw):
            return True

    runtime, _ = make_runtime(tmp_path, ModelAgent(), b"patch")
    runtime.config = replace(runtime.config, models=("cheap", "strong"),
                             cheap_attempt_seconds=7, agent_attempt_seconds=19,
                             verification_reserve_seconds=1)
    first = runtime._agent_kwargs(tmp_path / "c1", tmp_path / "w1", None, attempt=1)
    second = runtime._agent_kwargs(tmp_path / "c2", tmp_path / "w2", None, attempt=2)
    assert first["timeout_seconds"] <= 7
    assert second["timeout_seconds"] > first["timeout_seconds"]


def test_patcher_feedback_has_machine_readable_reason_and_candidate(tmp_path: Path) -> None:
    agent = CandidateAgent([b"patch"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    candidate = type("Candidate", (), {"path": tmp_path / "bad.diff",
        "sha256": "abc", "size": 3})()
    path = runtime._write_feedback(tmp_path, GateResult("pov", False, "crash survived", {}), candidate)
    payload = json.loads(path.read_text())
    assert payload["reason_code"] == "pov_not_neutralized"
    assert payload["candidate"]["sha256"] == "abc"


def test_patcher_no_model_override_when_models_unset(tmp_path: Path) -> None:
    from dataclasses import replace

    class ModelAgent:
        def __init__(self) -> None:
            self.patches = [b"a"]

        def run(self, source_dir, pov_dir, bug_candidate_dir, diff_dir, seed_dir,
                harness, patches_dir, work_dir, *, model=None, **_kw):
            return True

    runtime, _ = make_runtime(tmp_path, ModelAgent(), b"patch")
    runtime.config = replace(runtime.config, models=())

    kwargs = runtime._agent_kwargs(tmp_path / "c1", tmp_path / "w1", None, attempt=1)

    # No configured models -> no override, so Claude Code keeps its env default.
    assert "model" not in kwargs


def test_runtime_passes_prepared_context_to_compatible_agent(tmp_path: Path) -> None:
    class ContextAgent:
        def __init__(self) -> None:
            self.patches = [b"patch"]

        def run(self, source_dir, pov_dir, bug_candidate_dir, diff_dir, seed_dir,
                harness, patches_dir, work_dir, *, repair_context_path=None,
                clean_source_dir=None, **_kw):
            return True

    runtime, _ = make_runtime(tmp_path, ContextAgent(), b"patch")
    context = tmp_path / "repair-context.json"
    clean_source = tmp_path / "clean-source"
    clean_source.mkdir()

    kwargs = runtime._agent_kwargs(
        tmp_path / "candidates",
        tmp_path / "agent-work",
        None,
        repair_context_path=context,
        clean_source_dir=clean_source,
    )

    assert kwargs["repair_context_path"] == context
    assert kwargs["clean_source_dir"] == clean_source


def test_dynamic_verification_reserve_uses_observed_gate_time(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"patch"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(
        runtime.config,
        verification_reserve_seconds=10,
        verification_reserve_multiplier_percent=125,
    )
    observed = GateResult(
        "verification",
        False,
        "failed",
        {
            "build": {"elapsed_seconds": 100},
            "povs": [{"elapsed_seconds": 20}],
            "tests": {"elapsed_seconds": 80},
        },
    )

    runtime._observe_verification(observed)

    # Two clean verification passes plus a 25% safety margin.
    assert runtime._verification_reserve() == 500


def test_patcher_canary_marks_dead_model_and_attempt_skips_it(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(
        runtime.config, models=("deepseek", "glm-5.3", "glm-5.1"), probe_seconds=1
    )

    def fake_probe(model, *, timeout_seconds, cancel_event=None):
        return "endpoint_down" if model == "glm-5.3" else ""

    runtime.model_probe = fake_probe
    runtime._run_model_canary()

    assert not runtime.model_health.is_healthy("glm-5.3")
    assert runtime.model_health.is_healthy("deepseek")
    # glm-5.3 is skipped entirely: no real generation attempt is wasted on it.
    assert runtime._model_for_attempt(1) == "deepseek"
    assert runtime._model_for_attempt(2) == "glm-5.1"
    assert runtime._model_for_attempt(3) == "glm-5.1"


def test_patcher_model_selection_never_returns_none_when_all_cooling(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(runtime.config, models=("deepseek", "glm-5.3"))
    runtime.model_health.record("deepseek", "endpoint_down")
    runtime.model_health.record("glm-5.3", "endpoint_down")

    # Degrade to a real model (soonest to recover) rather than returning None.
    assert runtime._model_for_attempt(1) in {"deepseek", "glm-5.3"}


def test_patcher_records_endpoint_down_from_agent_status(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(runtime.config, models=("deepseek", "glm-5.3"))
    work = tmp_path / "agent"
    (work / "state").mkdir(parents=True)
    (work / "state" / "agent-result.json").write_text(
        json.dumps({"produced": False, "timed_out": False,
                    "stderr_tail": "API Error: 500 internal server error"})
    )

    outcome = runtime._record_attempt_health("glm-5.3", work, produced=False)
    assert outcome == "endpoint_down"
    assert not runtime.model_health.is_healthy("glm-5.3")


def test_patcher_canary_skips_probes_when_budget_is_reserved(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    # A probe budget larger than the whole run budget must never be spent.
    runtime.config = replace(
        runtime.config, models=("deepseek", "glm-5.3"), probe_seconds=10_000
    )
    called = []
    runtime.model_probe = lambda model, **_kw: called.append(model) or ""
    runtime._run_model_canary()
    assert called == []


def test_patcher_canary_skips_single_model(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(runtime.config, models=("deepseek",), probe_seconds=1)
    called = []
    runtime.model_probe = lambda model, **_kw: called.append(model) or ""

    runtime._run_model_canary()

    assert called == []


def test_patcher_canary_is_noop_without_a_probe(tmp_path: Path) -> None:
    from dataclasses import replace

    agent = CandidateAgent([b"x"])
    runtime, _ = make_runtime(tmp_path, agent, b"patch")
    runtime.config = replace(runtime.config, models=("deepseek", "glm-5.3"))
    # No probe wired -> canary is a safe no-op (legacy behaviour preserved).
    runtime._run_model_canary()
    assert runtime.model_health.is_healthy("deepseek")
    assert runtime.model_health.is_healthy("glm-5.3")
