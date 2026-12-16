# <img src="https://raw.githubusercontent.com/nargizh7/crazy_penguins/main/crazy-penguin.png" alt="Crazy Penguin" height="48"> Crazy Penguins Patcher CRS  <img src="https://raw.githubusercontent.com/nargizh7/crazy_penguins/main/crazy-penguin.png" alt="Crazy Penguin" height="48">

<p align="center">
  <img src="https://raw.githubusercontent.com/nargizh7/crazy_penguins/main/crazy-penguin-dance.gif" alt="Crazy Penguin dancing" width="180">
</p>

Bug-fixing CRS from the Crazy Penguins team (CRC@CSAW 2026 Finals). It
generates source patches that fix memory bugs in **C/C++** and **JVM** targets,
using validated PoVs from a Finder as input. It is the standalone copy of
the Patcher from the `final` branch of
[crazy_penguins](https://github.com/nargizh7/crazy_penguins/tree/final).

Every patch attempt uses `deepseek/deepseek-v4.1-flash` through a LiteLLM proxy.

## Branches and repositories

| Where | What it is |
| --- | --- |
| [crazy_penguins `main`](https://github.com/nargizh7/crazy_penguins/tree/main) | Full CRS, default branch; same code as `final`. |
| [crazy_penguins `final`](https://github.com/nargizh7/crazy_penguins/tree/final) | Final-round submission (source of this repo). |
| [crazy_penguins `qualification`](https://github.com/nargizh7/crazy_penguins/tree/qualification) | Qualification-round submission. |
| [crs-crazy-penguins-finder](https://github.com/nargizh7/crs-crazy-penguins-finder) | Standalone Finder. |
| [crs-crazy-penguins-patcher](https://github.com/nargizh7/crs-crazy-penguins-patcher) | Standalone Patcher. |
| [ossf/oss-crs#549](https://github.com/ossf/oss-crs/pull/549) | Pull request adding both to the OSS-CRS registry. |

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

This CRS is submitted to the OSS-CRS registry in
[ossf/oss-crs#549](https://github.com/ossf/oss-crs/pull/549) (open, not yet merged). To use it, reference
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
