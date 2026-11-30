"""
Template agent module.

Copy this file to create a new agent. Implement setup() and run()
following the interface below, then set CRS_AGENT=<your_module_name>.
"""

import threading
from pathlib import Path


def setup(source_dir: Path, config: dict) -> None:
    """One-time agent configuration.

    Called once at startup with the source directory and an agent-specific
    config dict (for example: API URL/key, model token, or agent home dir).
    """
    raise NotImplementedError("Implement setup() for your agent")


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
    repair_context_path: Path | None = None,
    clean_source_dir: Path | None = None,
) -> bool:
    """Run the agent autonomously.

    pov_dir, bug_candidate_dir, diff_dir, and seed_dir are boot-time input
    directories. Any of them may be empty. The agent should inspect and load
    whatever files it needs from those paths.
    sanitizer is typically one of: address, undefined.

    The agent should:
    1. Analyze available evidence (reproduce POVs and/or inspect bug-candidate reports)
    2. Edit source files to fix the vulnerability
    3. Build and test using libCRS commands
    4. Write exactly one candidate .diff file to patches_dir
    5. Verify the patch against all available validation signals

    Returns True if the agent believes it produced a patch.
    In gated mode, patches_dir is private attempt storage. The orchestrator
    independently verifies and promotes accepted bytes to the official directory.
    timeout_seconds, retry_feedback_path, and cancel_event are optional gated-mode
    controls; custom agents should honor them when supplied.
    repair_context_path is an optional launcher-generated JSON summary of the
    reproduced crash. clean_source_dir is the prepared canonical source tree
    used to create the candidate when available.
    """
    raise NotImplementedError("Implement run() for your agent")
