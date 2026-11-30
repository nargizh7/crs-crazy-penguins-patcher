import json
from pathlib import Path

from patcher_core.evidence import GateResult
from patcher_core.repair_context import (
    RepairContextConfig,
    build_repair_context,
    parse_crash_log,
    resolve_source_path,
    write_repair_context,
)


def _source_tree(root: Path) -> Path:
    source = root / "source"
    target = source / "src" / "parser.c"
    target.parent.mkdir(parents=True)
    target.write_text("".join(f"line {index}\n" for index in range(1, 61)))
    return source


def test_parse_crash_log_extracts_project_frame_and_bounded_source(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    log = """ERROR: AddressSanitizer: heap-buffer-overflow on address 0x123
READ of size 4 at 0x123 thread T0
    #0 0x1 in parse_record /src/project/src/parser.c:30:7
    #1 0x2 in __asan_memcpy /src/llvm-project/compiler-rt/asan.c:99:3
SUMMARY: AddressSanitizer: heap-buffer-overflow /src/project/src/parser.c:30:7 in parse_record
"""

    parsed = parse_crash_log(
        log,
        source_root=source,
        config=RepairContextConfig(source_context_lines=2, max_source_chars=1000),
    )

    assert parsed["sanitizer"].lower() == "addresssanitizer"
    assert parsed["failure"].startswith("heap-buffer-overflow")
    assert parsed["access"] == {"operation": "READ", "size": 4}
    assert parsed["best_project_frame"]["file"] == "src/parser.c"
    assert parsed["best_project_frame"]["function"] == "parse_record"
    assert parsed["source_excerpt"]["start_line"] == 28
    assert parsed["source_excerpt"]["end_line"] == 32
    assert "30: line 30" in parsed["source_excerpt"]["text"]


def test_source_resolution_rejects_traversal_outside_and_symlink_escape(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    outside = tmp_path / "outside.c"
    outside.write_text("secret\n")
    (source / "escape.c").symlink_to(outside)

    assert resolve_source_path("../../outside.c", source) is None
    assert resolve_source_path("/etc/outside.c", source) is None
    assert resolve_source_path("/src/project/escape.c", source) is None


def test_parse_crash_log_fails_open_for_malformed_output(tmp_path: Path) -> None:
    parsed = parse_crash_log(
        "not a sanitizer report\x00",
        source_root=_source_tree(tmp_path),
        config=RepairContextConfig(max_log_chars=20),
    )

    assert parsed["sanitizer"] == "unknown"
    assert parsed["failure"] == "unknown"
    assert parsed["project_frames"] == []
    assert parsed["source_excerpt"] is None


def test_parse_ubsan_runtime_error_without_named_banner(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    parsed = parse_crash_log(
        "/src/project/src/parser.c:12:4: runtime error: signed integer overflow\n",
        source_root=source,
        config=RepairContextConfig(),
    )

    assert parsed["sanitizer"] == "UndefinedBehaviorSanitizer"
    assert parsed["failure"] == "signed integer overflow"
    assert parsed["best_project_frame"]["file"] == "src/parser.c"
    assert parsed["best_project_frame"]["line"] == 12


def test_build_and_atomically_write_repair_context(tmp_path: Path) -> None:
    source = _source_tree(tmp_path)
    pov = tmp_path / "cpv_0"
    pov.write_bytes(b"proof bytes")
    reproduction = GateResult(
        "reproduction",
        True,
        "all PoVs reproduce on the original build",
        {
            "responses": [
                {
                    "process_returncode": 1,
                    "retcode": 1,
                    "stdout": "",
                    "stderr": (
                        "ERROR: AddressSanitizer: heap-buffer-overflow\n"
                        "#0 0x1 in parse_record /src/project/src/parser.c:30:7\n"
                    ),
                }
            ]
        },
    )
    context = build_repair_context(
        [pov],
        reproduction,
        source_root=source,
        source_status={"available": True, "path": str(source)},
        config=RepairContextConfig(),
    )
    output = tmp_path / "evidence" / "repair-context.json"

    write_repair_context(output, context)

    saved = json.loads(output.read_text())
    assert saved["schema_version"] == 1
    assert saved["povs"][0]["name"] == "cpv_0"
    assert len(saved["povs"][0]["sha256"]) == 64
    assert saved["povs"][0]["crash"]["best_project_frame"]["file"] == "src/parser.c"
    assert output.stat().st_mode & 0o777 == 0o644
    assert not list(output.parent.glob(".repair-context.json.*"))
