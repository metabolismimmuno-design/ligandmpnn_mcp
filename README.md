# ligandmpnn_mcp

FastMCP server wrapping `~/biomodals/modal_ligandmpnn.py`
(LigandMPNN / ProteinMPNN / SolubleMPNN sequence design on Modal).

Companion to [`chai1_mcp`](../chai1_mcp/) — same 5-tool shape, same Modal
SDK `Function.spawn()` flow, same fcntl-locked JSON job cache.

**Design spec**: `~/.claude/docs/specs/2026-04-11-ligandmpnn-mcp-schema.md`.

## What it gives you

Sequence design without the CLI-flag manual. Common traps pre-blocked by
Pydantic validators:

- `--sampling_temp` → use `temperature` instead (one-liner fix)
- CIF input → explicit error with PDBIO conversion hint
- `vhh_framework_mode="strict"` without `cdr_positions` → schema-layer reject
  (no Modal GPU wasted)
- `extra_params_str` containing flags already controlled by first-class
  parameters → `EXTRA_PARAMS_OVERLAP` with specific flag named
- Shell metacharacters in escape-hatch params → `EXTRA_PARAMS_UNSAFE`

Output parsing built in: `seqs/*.fa` parsed into ranked designs with
`overall_confidence` / `seq_rec`, designed-chain sequence already split out
from the `:`-separated body.

## Tools

| Tool | Summary |
|---|---|
| `ligandmpnn_design` | Submit a design job. Returns `job_id` immediately; does not block. |
| `ligandmpnn_get_status` | Poll job state. Promotes pending→running→completed/failed by polling Modal. |
| `ligandmpnn_get_result` | Fetch files + parsed designs ranked by `overall_confidence`. First call persists `top_overall_confidence` and `num_designs` to the job cache. |
| `ligandmpnn_cancel` | Cancel a running job via `FunctionCall.cancel()`. |
| `ligandmpnn_list_jobs` | Newest-first list with state filter and limit. |

## Setup

```bash
# 1. Create venv and install deps
cd ~/claude-project/ProteinMCP/tool-mcps/ligandmpnn_mcp
bash quick_setup.sh

# 2. Deploy LigandMPNN to Modal (once per account)
modal deploy ~/biomodals/modal_ligandmpnn.py

# 3. Register with Claude Code (quick_setup.sh prints this line at the end)
claude mcp add ligandmpnn -- \
  $(pwd)/env/bin/python $(pwd)/src/server.py
```

Alternative: `pmcp install ligandmpnn_mcp` (once the entry is in
`src/mcp/configs/mcps.yaml`).

## Example: HSV-1 nanobody strict FR design

```python
ligandmpnn_design(
    output_dir="/abs/path/to/workspace/vhh_design",
    input_pdb_path="/abs/path/to/nb_complex.pdb",
    run_name="r03_strict_fr",
    model_checkpoint="proteinmpnn_v_48_020",
    chains_to_design="B",
    batch_size=4,
    number_of_batches=2,           # 8 designs total
    vhh_framework_mode="strict",
    cdr_positions={
        "A": [26, 27, 28, 29, 30, 31, 32, 33,
              52, 53, 54, 55, 56, 57, 58,
              98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108],
    },
    temperature=0.1,
)
# → {"status": "ok", "job_id": "ligandmpnn_260411_2310_...", "state": "pending", ...}
```

Then poll:

```python
ligandmpnn_get_status(job_id="ligandmpnn_260411_2310_...")
# → {"state": "running", "elapsed_sec": 47, ...}
# ... wait ~60-90s ...
ligandmpnn_get_result(job_id="ligandmpnn_260411_2310_...")
# → {"designs": [...], "top_overall_confidence": 0.7234, "num_designs": 8, ...}
```

## Job cache schema (on-disk, v1)

`~/.cache/ligandmpnn_mcp/jobs/{job_id}.json` — one file per job, fcntl-locked.

Uses the **`pmcp jobs` v1 standard field names** from day one:

- `job_id`, `state`, `created_at` (required v1)
- `run_dir`, `tool="ligandmpnn_mcp"`, `updated_at`, `finished_at`
- `modal_call_id`, `input_pdb_source`, `input_pdb_name`, `params`, `params_str`
- `top_overall_confidence`, `num_designs` (filled after first `get_result`)
- `result_manifest`, `error`, `warnings`, `log_path`

No `state ⇄ status` fallback needed — `pmcp jobs` can read these directly.

## Known limitations

- **modal 1.4.1**: `Function.from_name()` returned objects lack
  `with_options`, so the `gpu` / `timeout_min` params fall back to
  deploy-time values and emit a warning. This is expected and honest —
  see response `warnings` array. Upgrade path: newer modal versions may
  restore `with_options` on lookup-proxies; re-test when upgrading.
- **`calc_score=True`** runs LigandMPNN's `score.py` per backbone, which
  is slow. Default is off. The current tool does not parse score outputs;
  they're returned in `files` only.
- **Multi-chain design** (e.g. `chains_to_design="B C"`): sequence parsing
  returns a dict keyed by chain letter when `len(chain_segments) > 1`.
  Single-chain (the HSV-1 project case) returns a plain string — watch
  for the type split in your consumer code.
