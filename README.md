# Crazy Penguins Patcher CRS

Bug-fixing CRS from the Crazy Penguins team (CRC@CSAW 2026 Finals). It
generates source patches that fix memory bugs in C/C++ targets, using validated
PoVs from a Finder as input.

Built on the **Claude Code CLI** as the agent runtime (it plans, reads source,
edits files, and runs tools). The `final` configuration routes the agent to
**DeepSeek V4.1 Flash** through a LiteLLM proxy.

## Repository layout

- [`oss-crs/crs.yaml`](oss-crs/crs.yaml) — component manifest (type, build
  phases, resources) that OSS-CRS reads.
- [`patcher.py`](patcher.py) — entrypoint.
- [`patcher_core/`](patcher_core) — engine: `runtime.py` is the attempt loop,
  `health.py` is the model canary, `verifier.py` runs the build, PoV, and test
  gates, and `repair_context.py`, `candidates.py`, `promotion.py`, and
  `policy.py` support them.
- [`agents/`](agents) — patch-agent prompt and its prompt sections.
- [`tests/`](tests) — unit and integration tests.

## Usage with OSS-CRS

This CRS is registered in the
[OSS-CRS registry](https://github.com/ossf/oss-crs). To use it, reference
`crs-crazy-penguins-patcher` in your compose file:

```yaml
crs-crazy-penguins-patcher:
  cpuset: "0-11"
  memory: "64G"
```

Then run:

```bash
uv run oss-crs prepare --compose-file <compose-file>
uv run oss-crs build-target --compose-file <compose-file> --fuzz-proj-path <fuzz-proj-path>
uv run oss-crs run --compose-file <compose-file> --fuzz-proj-path <fuzz-proj-path> --target-harness <harness>
```

See the [OSS-CRS documentation](https://github.com/ossf/oss-crs) for details.
