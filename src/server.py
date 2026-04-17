"""FastMCP server for LigandMPNN / ProteinMPNN / SolubleMPNN sequence design on Modal.

Wraps `~/biomodals/modal_ligandmpnn.py` (deployed once via `modal deploy`) and
exposes 5 tools: design, get_status, get_result, cancel, list_jobs.

Design highlights (see ~/.claude/docs/specs/2026-04-11-ligandmpnn-mcp-schema.md):
- All designs are submitted via Modal SDK `Function.spawn()` — immediately
  returns a FunctionCall id used as job_id. No blocking.
- Pydantic input models (models.py) enforce 14 schema-layer negatives before
  any Modal call is made. Parameter-name traps (--sampling_temp etc.) and
  VHH strict mode coherence are caught in models.py, not at runtime.
- Results parsed from LigandMPNN's `seqs/*.fa` (overall_confidence / seq_rec
  / designed chain) so callers never need to grep output dirs.
- Job state persisted to ~/.cache/ligandmpnn_mcp/jobs/{job_id}.json with
  fcntl locks. On-disk shape uses 'state' and 'run_dir' (pmcp jobs v1 schema
  standard, no fallback needed).

Requires: `modal deploy ~/biomodals/modal_ligandmpnn.py` once before first use,
so that `modal.Function.from_name("LigandMPNN", "ligandmpnn")` resolves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP

# Local imports — setup_paths() makes src/ importable from anywhere
from utils import (
    JobStore,
    SchemaError,
    classify_modal_exception,
    ensure_cache_dirs,
    find_seqs_files,
    generate_job_id,
    log_path,
    make_error,
    make_success,
    parse_ligandmpnn_seqs,
    require_existing_pdb_file,
    setup_paths,
    summarize_files,
    utcnow_iso,
)

setup_paths()
ensure_cache_dirs()

from models import (  # noqa: E402 (after setup_paths)
    CHECKPOINT_ALIAS_MAP,
    LigandMPNNDesignInput,
    LigandMPNNGetResultInput,
    LigandMPNNJobIdInput,
    LigandMPNNListJobsInput,
    validate_model,
)

mcp = FastMCP("ligandmpnn_mcp")
store = JobStore()

LIGANDMPNN_APP_NAME = "LigandMPNN"
LIGANDMPNN_FN_NAME = "ligandmpnn"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _lookup_ligandmpnn_function():
    """Resolve the deployed LigandMPNN Modal function. Lazy modal import so
    that schema-layer tests (which never touch Modal) run without the SDK."""
    import modal  # noqa: WPS433

    try:
        return modal.Function.from_name(LIGANDMPNN_APP_NAME, LIGANDMPNN_FN_NAME)
    except AttributeError:
        return modal.Function.lookup(LIGANDMPNN_APP_NAME, LIGANDMPNN_FN_NAME)


def _apply_runtime_overrides(fn, gpu: Optional[str], timeout_min: Optional[int]):
    """Apply GPU/timeout overrides via with_options if supported.

    Known limitation: modal 1.4.1 Function.from_name() returns a proxy
    object that lacks with_options. We fall back to deploy-time settings
    and emit a warning the caller can surface.
    """
    warnings: List[str] = []
    if gpu is None and timeout_min is None:
        return fn, warnings

    kwargs: Dict[str, Any] = {}
    if gpu is not None:
        kwargs["gpu"] = gpu
    if timeout_min is not None:
        kwargs["timeout"] = timeout_min * 60

    with_options = getattr(fn, "with_options", None)
    if with_options is None:
        warnings.append(
            "This modal version does not support with_options(); "
            f"falling back to deploy-time settings (requested: {kwargs})."
        )
        return fn, warnings

    try:
        return with_options(**kwargs), warnings
    except Exception as e:  # pragma: no cover - best effort
        warnings.append(
            f"with_options({kwargs}) failed: {type(e).__name__}: {e}. "
            "Falling back to deploy-time settings."
        )
        return fn, warnings


def _resolve_pdb_inputs(
    input_pdb_path: Optional[str],
    input_pdb_str: Optional[str],
    input_pdb_name: Optional[str],
) -> Dict[str, Any]:
    """Resolve already-validated (by Pydantic) PDB input to a content/name dict.

    Pydantic has confirmed: exactly one of path or str is set, path is
    absolute with .pdb suffix, str has ATOM records, name matches regex
    when str is used. Here we only touch the filesystem (require_existing_pdb_file).
    """
    if input_pdb_path:
        p = require_existing_pdb_file(input_pdb_path, field="input_pdb_path")
        content = p.read_text()
        return {"content": content, "source_path": str(p), "name": p.name}
    # input_pdb_str case — Pydantic guarantees input_pdb_name is present
    return {
        "content": input_pdb_str or "",
        "source_path": None,
        "name": input_pdb_name or "input.pdb",
    }


def _resolve_run_dir(output_dir: str, run_name: Optional[str]) -> Dict[str, Any]:
    """Create run_dir under output_dir. Both are absolute (Pydantic-validated)."""
    out_abs = Path(output_dir).resolve()
    out_abs.mkdir(parents=True, exist_ok=True)
    if run_name is None:
        from datetime import datetime

        run_name = datetime.now().strftime("%y%m%d%H%M")
    run_dir = (out_abs / run_name).resolve()
    return {"output_dir": str(out_abs), "run_name": run_name, "run_dir": str(run_dir)}


def _build_ligandmpnn_params_str(data: LigandMPNNDesignInput) -> str:
    """Assemble the CLI params_str that modal_ligandmpnn.ligandmpnn() expects.

    This is what gets concatenated into
    `python /LigandMPNN/run.py --pdb_path ... --out_folder ... {params_str}`.

    VHH framework mode does NOT go here — it's passed via the dedicated
    `vhh_framework_mode` / `cdr_positions` keyword args on the modal function
    so that the remote-side logic (which reads PDB with BioPython) can run.
    """
    ckpt_filename = CHECKPOINT_ALIAS_MAP[data.model_checkpoint]
    parts: List[str] = [
        f"--seed {data.seed}",
        f'--checkpoint_protein_mpnn "/LigandMPNN/model_params/{ckpt_filename}"',
        f"--temperature {data.temperature}",
        f"--batch_size {data.batch_size}",
        f"--number_of_batches {data.number_of_batches}",
    ]
    if data.save_stats:
        parts.append("--save_stats 1")
    if data.chains_to_design is not None:
        parts.append(f'--chains_to_design "{data.chains_to_design}"')
    if data.parse_these_chains_only is not None:
        parts.append(f'--parse_these_chains_only "{data.parse_these_chains_only}"')
    # fixed_residues is mutually exclusive with vhh_framework_mode (schema-checked)
    if data.fixed_residues:
        joined = " ".join(data.fixed_residues)
        parts.append(f'--fixed_residues "{joined}"')
    if data.extra_params_str:
        parts.append(data.extra_params_str.strip())
    return " ".join(parts)


def _normalize_params_dict(data: LigandMPNNDesignInput) -> Dict[str, Any]:
    """Return a JSON-safe dict of the design params for persistence."""
    return {
        "model_checkpoint": data.model_checkpoint,
        "checkpoint_file": CHECKPOINT_ALIAS_MAP[data.model_checkpoint],
        "chains_to_design": data.chains_to_design,
        "parse_these_chains_only": data.parse_these_chains_only,
        "extract_chains": data.extract_chains,
        "fixed_residues": data.fixed_residues,
        "temperature": data.temperature,
        "seed": data.seed,
        "batch_size": data.batch_size,
        "number_of_batches": data.number_of_batches,
        "save_stats": data.save_stats,
        "vhh_framework_mode": data.vhh_framework_mode,
        "vhh_chain": data.vhh_chain,
        "cdr_positions": data.cdr_positions,
        "calc_score": data.calc_score,
        "score_params_str": data.score_params_str,
        "gpu": data.gpu,
        "timeout_min": data.timeout_min,
        "extra_params_str": data.extra_params_str,
    }


def _belongs_to_input(rel_path: Path, input_stem: Optional[str]) -> bool:
    """Whether a Modal output entry belongs to the current input PDB.

    Modal container hot-reuse leaks files from prior invocations sharing the
    same warm container (observed 2026-04-11 round-B smoke: a round-A '1IVO'
    FASTA showed up alongside the VHH FASTA in the VHH run_dir). LigandMPNN
    names all per-PDB products with the input basename as the file stem:
        seqs/<stem>.fa
        backbones/<stem>_<n>.pdb
        stats/<stem>.pt
        packed/<stem>_*.pdb
    Anything else (top-level README, logs) passes unconditionally.
    """
    if not input_stem:
        return True
    name = rel_path.name
    # LigandMPNN per-PDB products live under seqs/ backbones/ stats/ packed/
    if rel_path.parts and rel_path.parts[0] in ("seqs", "backbones", "stats", "packed"):
        stem = Path(name).stem
        # seqs/<stem>.fa  &  stats/<stem>.pt
        if stem == input_stem:
            return True
        # backbones/<stem>_<n>.pdb  &  packed/<stem>_*.pdb
        if stem.startswith(f"{input_stem}_"):
            return True
        return False
    return True


def _write_outputs_to_disk(
    run_dir: Path,
    outputs: List[Any],
    input_pdb_name: Optional[str] = None,
) -> None:
    """Write the list[(rel_path, bytes)] returned by modal_ligandmpnn to run_dir.

    Filters out files from prior warm-container invocations (see
    _belongs_to_input docstring).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    input_stem = Path(input_pdb_name).stem if input_pdb_name else None
    for item in outputs:
        if not (isinstance(item, (list, tuple)) and len(item) == 2):
            continue
        rel_path, data = item
        rel = Path(str(rel_path))
        if not _belongs_to_input(rel, input_stem):
            continue
        dest = run_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, (bytes, bytearray)):
            dest.write_bytes(bytes(data))
        else:
            dest.write_text(str(data))


def _refresh_modal_state(data: Dict[str, Any]) -> Dict[str, Any]:
    """For a pending/running job, poll Modal and update state if done.

    Returns the (possibly updated) job dict. Safe to call repeatedly.
    """
    if data.get("state") not in ("pending", "running"):
        return data

    call_id = data.get("modal_call_id")
    if not call_id:
        return data

    try:
        import modal  # noqa: WPS433
    except ImportError:
        return store.update(
            data["job_id"],
            state="failed",
            error=make_error(
                "MODAL_NOT_INSTALLED",
                "modal python package not available in MCP env",
            ),
            finished_at=utcnow_iso(),
        )

    call = modal.FunctionCall.from_id(call_id)
    try:
        outputs = call.get(timeout=0)
    except TimeoutError:
        if data.get("state") == "pending":
            return store.update(data["job_id"], state="running")
        return data
    except Exception as exc:  # Modal-side failure
        err = classify_modal_exception(exc)
        return store.update(
            data["job_id"],
            state="failed",
            error=err,
            finished_at=utcnow_iso(),
        )

    # Completed — defer writing outputs to disk until get_result is called
    n_files = len(outputs) if hasattr(outputs, "__len__") else None
    return store.update(
        data["job_id"],
        state="completed",
        finished_at=utcnow_iso(),
        n_output_files=n_files,
    )


# ---------------------------------------------------------------------------
# Tool: ligandmpnn_design
# ---------------------------------------------------------------------------


@mcp.tool()
def ligandmpnn_design(
    output_dir: str,
    input_pdb_path: Optional[str] = None,
    input_pdb_str: Optional[str] = None,
    input_pdb_name: Optional[str] = None,
    run_name: Optional[str] = None,
    model_checkpoint: str = "proteinmpnn_v_48_020",
    chains_to_design: Optional[str] = None,
    parse_these_chains_only: Optional[str] = None,
    extract_chains: Optional[str] = None,
    fixed_residues: Optional[List[str]] = None,
    temperature: float = 0.1,
    seed: int = 1,
    batch_size: int = 1,
    number_of_batches: int = 1,
    save_stats: bool = True,
    vhh_framework_mode: Optional[str] = None,
    vhh_chain: str = "A",
    cdr_positions: Optional[Dict[str, List[int]]] = None,
    calc_score: bool = False,
    score_params_str: Optional[str] = None,
    gpu: Optional[str] = None,
    timeout_min: Optional[int] = None,
    extra_params_str: Optional[str] = None,
) -> dict:
    """Submit a LigandMPNN sequence design job (detached, returns immediately).

    Exactly one of `input_pdb_path` or `input_pdb_str` must be provided.
    All file paths must be absolute. CIF input is NOT accepted — convert to
    PDB first with Bio.PDB.PDBIO().

    Args:
        output_dir: Absolute directory where per-run output folders are written.
        input_pdb_path: Absolute path to a .pdb file. Mutex with input_pdb_str.
        input_pdb_str: PDB file content as a string; must contain ATOM records.
            Requires input_pdb_name when used.
        input_pdb_name: Filename for input_pdb_str mode (e.g. 'nb_complex.pdb').
        run_name: Sub-folder under output_dir. Defaults to YYMMDDHHMM.
        model_checkpoint: One of the CHECKPOINT_ALIAS_MAP keys. Default
            'proteinmpnn_v_48_020' (= SolubleMPNN). See spec §2.1.1.
        chains_to_design: Space-separated chain letters (e.g. 'B' or 'B C').
            Mutex with parse_these_chains_only.
        parse_these_chains_only: Chain letters for LigandMPNN to parse as context.
        extract_chains: Chains to extract from the PDB with prody before design.
        fixed_residues: List of residue tokens like ['A22', 'A37']. Mutex with
            vhh_framework_mode.
        temperature: Sampling temperature (0 < x ≤ 2.0). Default 0.1.
        seed: Non-negative random seed.
        batch_size: Sequences per forward pass (1..16). Default 1.
        number_of_batches: Number of forward passes. Total designs =
            batch_size * number_of_batches. Hard cap 1000 total.
        save_stats: Dump per-position log-prob stats file.
        vhh_framework_mode: 'loose' | 'strict' | None. Fixes VHH framework
            residues via the user's modal_ligandmpnn.py remote logic.
            'strict' requires cdr_positions with key matching vhh_chain.
        vhh_chain: Chain ID of the VHH in the input PDB. Default 'A'. Set to
            'B' when VHH comes from RFdiffusion output (chain B = binder).
        cdr_positions: Dict mapping chain letter to CDR residue numbers,
            e.g. {"B": [26, 27, 28, ...]} when vhh_chain='B'. Required for strict mode.
        calc_score: Run LigandMPNN's score.py on outputs (slow, default off).
        score_params_str: Extra params forwarded to score.py when calc_score=True.
        gpu: 'A10G' | 'A100' | None. None keeps deploy-time default (A10G).
        timeout_min: Modal function timeout in minutes (5..60). None keeps default.
        extra_params_str: Pass-through to LigandMPNN run.py CLI. Flags already
            controlled by first-class params are rejected (EXTRA_PARAMS_OVERLAP).

    Returns:
        Success: {"status": "ok", "job_id", "state": "pending", "run_dir",
            "modal_call_id", "log_path", "expected_num_designs", "warnings",
            "next_step"}.
        Schema rejection: {"status": "error", "error_code", "message", ...}.
    """
    warnings: List[str] = []

    # ---- Pydantic schema-layer validation ----
    try:
        validated: LigandMPNNDesignInput = validate_model(
            LigandMPNNDesignInput,
            {
                "output_dir": output_dir,
                "input_pdb_path": input_pdb_path,
                "input_pdb_str": input_pdb_str,
                "input_pdb_name": input_pdb_name,
                "run_name": run_name,
                "model_checkpoint": model_checkpoint,
                "chains_to_design": chains_to_design,
                "parse_these_chains_only": parse_these_chains_only,
                "extract_chains": extract_chains,
                "fixed_residues": fixed_residues,
                "temperature": temperature,
                "seed": seed,
                "batch_size": batch_size,
                "number_of_batches": number_of_batches,
                "save_stats": save_stats,
                "vhh_framework_mode": vhh_framework_mode,
                "vhh_chain": vhh_chain,
                "cdr_positions": cdr_positions,
                "calc_score": calc_score,
                "score_params_str": score_params_str,
                "gpu": gpu,
                "timeout_min": timeout_min,
                "extra_params_str": extra_params_str,
            },
        )
    except SchemaError as e:
        return e.as_response()

    # ---- Filesystem-layer validation (runs after Pydantic) ----
    try:
        pdb_info = _resolve_pdb_inputs(
            validated.input_pdb_path,
            validated.input_pdb_str,
            validated.input_pdb_name,
        )
        run_info = _resolve_run_dir(validated.output_dir, validated.run_name)
    except SchemaError as e:
        return e.as_response()

    # ---- Warnings ----
    total_designs = validated.batch_size * validated.number_of_batches
    if total_designs > 200:
        warnings.append(
            f"Total designs (batch_size * number_of_batches = {total_designs}) "
            f"exceeds 200; this may take a while."
        )
    if validated.vhh_framework_mode == "loose" and validated.cdr_positions is not None:
        warnings.append(
            "cdr_positions is ignored in vhh_framework_mode='loose' "
            "(only strict mode uses it)."
        )

    # ---- Assemble params and spawn on Modal ----
    params_str = _build_ligandmpnn_params_str(validated)
    job_id = generate_job_id()

    try:
        fn = _lookup_ligandmpnn_function()
    except Exception as e:
        return make_error(
            "APP_NOT_DEPLOYED",
            f"Could not resolve modal function "
            f"'{LIGANDMPNN_APP_NAME}.{LIGANDMPNN_FN_NAME}'. "
            f"Did you run 'modal deploy ~/biomodals/modal_ligandmpnn.py'? "
            f"Underlying error: {type(e).__name__}: {e}",
        )

    fn_opt, opt_warnings = _apply_runtime_overrides(
        fn, validated.gpu, validated.timeout_min
    )
    warnings.extend(opt_warnings)

    # Serialize cdr_positions dict to JSON str for the remote-side signature
    # which takes a JSON string (see modal_ligandmpnn.py:152,183).
    cdr_positions_json = (
        json.dumps(validated.cdr_positions)
        if validated.cdr_positions is not None
        else None
    )

    try:
        call = fn_opt.spawn(
            input_pdb_str=pdb_info["content"],
            input_pdb_name=pdb_info["name"],
            params_str=params_str,
            calc_score=validated.calc_score,
            score_params_str=validated.score_params_str,
            extract_chains=validated.extract_chains,
            vhh_framework_mode=validated.vhh_framework_mode,
            cdr_positions=cdr_positions_json,
            vhh_chain=validated.vhh_chain,
        )
    except Exception as e:
        return classify_modal_exception(e)

    modal_call_id = getattr(call, "object_id", None) or str(call)

    created_at = utcnow_iso()
    data = {
        "job_id": job_id,
        "tool": "ligandmpnn_mcp",
        "state": "pending",
        "created_at": created_at,
        "updated_at": created_at,
        "finished_at": None,
        "modal_call_id": modal_call_id,
        "run_dir": run_info["run_dir"],
        "input_pdb_source": pdb_info["source_path"],
        "input_pdb_name": pdb_info["name"],
        "output_dir": run_info["output_dir"],
        "run_name": run_info["run_name"],
        "params": _normalize_params_dict(validated),
        "params_str": params_str,
        "log_path": str(log_path(job_id)),
        "result_manifest": None,
        "error": None,
        "warnings": warnings,
        "top_overall_confidence": None,
        "num_designs": None,
    }
    store.create(job_id, data)

    return make_success(
        job_id=job_id,
        state="pending",
        run_dir=run_info["run_dir"],
        modal_call_id=modal_call_id,
        log_path=str(log_path(job_id)),
        expected_num_designs=total_designs,
        warnings=warnings,
        next_step=(
            f"Call ligandmpnn_get_status('{job_id}') to poll, "
            f"or ligandmpnn_get_result('{job_id}') when completed."
        ),
    )


# ---------------------------------------------------------------------------
# Tool: ligandmpnn_get_status
# ---------------------------------------------------------------------------


@mcp.tool()
def ligandmpnn_get_status(job_id: str) -> dict:
    """Return the current state of a submitted LigandMPNN job.

    Side effect: if the job is pending/running, polls Modal once; if the
    FunctionCall is finished, promotes state to completed/failed.

    Args:
        job_id: The id returned from ligandmpnn_design.

    Returns:
        {"status": "ok", "job_id", "state", "created_at", "elapsed_sec",
         "modal_call_id", "run_dir", "error" (if failed), "warnings"}
        or {"status": "error", "error_code": "JOB_NOT_FOUND", ...}.
    """
    try:
        validate_model(LigandMPNNJobIdInput, {"job_id": job_id})
    except SchemaError as e:
        return e.as_response()

    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id}")

    data = _refresh_modal_state(data)

    try:
        from datetime import datetime

        created = datetime.strptime(data["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        elapsed = int((datetime.utcnow() - created).total_seconds())
    except Exception:
        elapsed = None

    return make_success(
        job_id=job_id,
        state=data.get("state"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        finished_at=data.get("finished_at"),
        elapsed_sec=elapsed,
        modal_call_id=data.get("modal_call_id"),
        run_dir=data.get("run_dir"),
        tool=data.get("tool", "ligandmpnn_mcp"),
        error=data.get("error"),
        warnings=data.get("warnings", []),
    )


# ---------------------------------------------------------------------------
# Tool: ligandmpnn_get_result
# ---------------------------------------------------------------------------


@mcp.tool()
def ligandmpnn_get_result(
    job_id: str,
    parse_sequences: bool = True,
    skip_native_template: bool = True,
) -> dict:
    """Fetch results for a completed LigandMPNN job.

    On the first call after completion this writes Modal's returned bytes to
    run_dir. Subsequent calls re-read from disk. If parse_sequences is true,
    seqs/*.fa files are parsed and ranked by overall_confidence.

    Side effect: on first successful parse, persists `top_overall_confidence`
    and `num_designs` to the job cache so that `pmcp jobs` (and future
    list_jobs calls) can show the completion summary.

    Args:
        job_id: The id returned from ligandmpnn_design.
        parse_sequences: Parse seqs/*.fa into a ranked designs list.
        skip_native_template: Drop FASTA entry 0 (native template).

    Returns:
        {"status": "ok", "job_id", "run_dir", "files", "designs" (optional),
         "top_overall_confidence", "num_designs", "top_design_index",
         "stats_files"}
        or an error response.
    """
    try:
        validated = validate_model(
            LigandMPNNGetResultInput,
            {
                "job_id": job_id,
                "parse_sequences": parse_sequences,
                "skip_native_template": skip_native_template,
            },
        )
    except SchemaError as e:
        return e.as_response()

    data = store.load(validated.job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {validated.job_id}")

    data = _refresh_modal_state(data)
    if data.get("state") != "completed":
        return make_error(
            "JOB_NOT_COMPLETED",
            f"Job {validated.job_id} is in state={data.get('state')}",
            state=data.get("state"),
            modal_error=data.get("error"),
        )

    run_dir = Path(data["run_dir"])

    # First-touch write-to-disk: if run_dir is missing or empty, re-fetch
    # outputs from Modal and persist them.
    if not run_dir.exists() or not any(run_dir.iterdir()):
        try:
            import modal  # noqa: WPS433

            call = modal.FunctionCall.from_id(data["modal_call_id"])
            outputs = call.get(timeout=30)
        except Exception as e:
            return classify_modal_exception(e)
        try:
            _write_outputs_to_disk(
                run_dir, outputs, input_pdb_name=data.get("input_pdb_name")
            )
        except Exception as e:
            return make_error(
                "RESULT_WRITE_FAILED",
                f"Failed to write outputs to {run_dir}: {type(e).__name__}: {e}",
            )

    files = summarize_files(run_dir)
    stats_files = [
        f["path"] for f in files if f["rel_path"].startswith("stats/")
    ]

    response: Dict[str, Any] = make_success(
        job_id=validated.job_id,
        run_dir=str(run_dir),
        files=files,
        stats_files=stats_files,
    )

    if validated.parse_sequences:
        designed_chain_letter = (data.get("params") or {}).get("chains_to_design")
        all_designs: List[Dict[str, Any]] = []
        for fa in find_seqs_files(run_dir):
            all_designs.extend(
                parse_ligandmpnn_seqs(
                    fa,
                    skip_native_template=validated.skip_native_template,
                    designed_chain_letter=designed_chain_letter,
                )
            )

        # Rank by overall_confidence descending (None sorted last)
        def _conf_key(d: Dict[str, Any]):
            c = d.get("overall_confidence")
            return (c is None, -c if isinstance(c, (int, float)) else 0.0)

        ranked = sorted(all_designs, key=_conf_key)
        for i, entry in enumerate(ranked):
            entry["rank"] = i

        response["designs"] = ranked
        response["num_designs"] = len(ranked)
        response["ranked_by"] = "overall_confidence (desc)"

        top = ranked[0] if ranked else None
        if top is not None:
            response["top_design_index"] = top.get("design_index") or top.get("sample")
            response["top_overall_confidence"] = top.get("overall_confidence")

            # Persist summary fields back to the job cache (pmcp jobs summary)
            try:
                store.update(
                    validated.job_id,
                    top_overall_confidence=top.get("overall_confidence"),
                    num_designs=len(ranked),
                )
            except FileNotFoundError:
                pass  # job was deleted between reads; benign
        else:
            response["top_design_index"] = None
            response["top_overall_confidence"] = None

    return response


# ---------------------------------------------------------------------------
# Tool: ligandmpnn_cancel
# ---------------------------------------------------------------------------


@mcp.tool()
def ligandmpnn_cancel(job_id: str) -> dict:
    """Cancel a running LigandMPNN job via modal.FunctionCall.cancel()."""
    try:
        validate_model(LigandMPNNJobIdInput, {"job_id": job_id})
    except SchemaError as e:
        return e.as_response()

    data = store.load(job_id)
    if data is None:
        return make_error("JOB_NOT_FOUND", f"No job with id {job_id}")

    if data.get("state") in ("completed", "failed", "cancelled"):
        return make_success(
            job_id=job_id,
            state=data.get("state"),
            message="Job is already terminal; nothing to cancel.",
        )

    try:
        import modal  # noqa: WPS433

        call = modal.FunctionCall.from_id(data["modal_call_id"])
        call.cancel()
    except Exception as e:
        return make_error(
            "CANCEL_FAILED",
            f"{type(e).__name__}: {e}",
            job_id=job_id,
        )

    store.update(job_id, state="cancelled", finished_at=utcnow_iso())
    return make_success(job_id=job_id, state="cancelled")


# ---------------------------------------------------------------------------
# Tool: ligandmpnn_list_jobs
# ---------------------------------------------------------------------------


@mcp.tool()
def ligandmpnn_list_jobs(state: Optional[str] = None, limit: int = 20) -> dict:
    """List LigandMPNN jobs, newest first.

    Args:
        state: Optional filter: pending | running | completed | failed | cancelled.
        limit: Max number of entries (1..200), default 20.

    Returns:
        {"status": "ok", "jobs": [...], "count": int}
    """
    try:
        validated = validate_model(
            LigandMPNNListJobsInput,
            {"state": state, "limit": limit},
        )
    except SchemaError as e:
        return e.as_response()

    entries = store.list_all(state=validated.state, limit=validated.limit)
    brief = []
    for d in entries:
        brief.append({
            "job_id": d.get("job_id"),
            "state": d.get("state"),
            "created_at": d.get("created_at"),
            "run_dir": d.get("run_dir"),
            "modal_call_id": d.get("modal_call_id"),
            "run_name": d.get("run_name"),
            "top_overall_confidence": d.get("top_overall_confidence"),
            "num_designs": d.get("num_designs"),
        })
    return make_success(jobs=brief, count=len(brief))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run()
