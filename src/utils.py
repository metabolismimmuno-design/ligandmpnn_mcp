"""Shared utilities for ligandmpnn_mcp.

- Absolute-path and filesystem-layer validation (runtime, not Pydantic)
- JSON-backed JobStore with fcntl locking (pattern from src/mcp/status_cache.py)
- LigandMPNN FASTA output parsing (overall_confidence / seq_rec / designed chain split)
- Modal error classification helper
- Unified make_error / make_success response helpers
- Integration with models.SchemaValidationFailure through validate_model()

Design choice (spec §1.5): the job cache uses 'state' (not 'status') and
'run_dir' from day one, so that `pmcp jobs` never has to go through its
state/status fallback for this MCP. chai1_mcp still writes 'status' on disk
— that's handled by jobs_view's normalizer.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CACHE_ROOT = Path(
    os.environ.get("LIGANDMPNN_MCP_CACHE", Path.home() / ".cache" / "ligandmpnn_mcp")
)
JOBS_DIR = CACHE_ROOT / "jobs"
LOGS_DIR = CACHE_ROOT / "logs"


def ensure_cache_dirs() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_paths() -> Dict[str, Path]:
    """Put src/ on sys.path so `models` can be imported by tests too."""
    src_dir = Path(__file__).parent.resolve()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return {"src_dir": src_dir, "cache_root": CACHE_ROOT}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------


def make_error(error_code: str, message: str, **extra: Any) -> Dict[str, Any]:
    response: Dict[str, Any] = {
        "status": "error",
        "error_code": error_code,
        "message": message,
    }
    response.update(extra)
    return response


def make_success(**data: Any) -> Dict[str, Any]:
    return {"status": "ok", **data}


# ---------------------------------------------------------------------------
# SchemaError — propagates from models.SchemaValidationFailure across boundary
# ---------------------------------------------------------------------------


class SchemaError(Exception):
    """Raised on schema-layer rejections. Carries an error_code for mapping."""

    def __init__(self, error_code: str, message: str, **extra: Any):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.extra = extra

    def as_response(self) -> Dict[str, Any]:
        return make_error(self.error_code, self.message, **self.extra)


# ---------------------------------------------------------------------------
# Filesystem-layer validation (runs AFTER Pydantic)
# ---------------------------------------------------------------------------


def require_existing_pdb_file(path_str: str, field: str = "input_pdb_path") -> Path:
    """Verify a path (already validated as absolute + .pdb suffix by Pydantic)
    actually exists on disk and is readable, and contains ATOM records.

    Raises SchemaError on failure.
    """
    p = Path(path_str)
    if not p.exists():
        raise SchemaError(
            "FILE_NOT_FOUND",
            f"{field} does not exist: {path_str}",
            field=field,
        )
    if not p.is_file():
        raise SchemaError(
            "FILE_NOT_FOUND",
            f"{field} is not a regular file: {path_str}",
            field=field,
        )
    try:
        content = p.read_text()
    except (OSError, UnicodeDecodeError) as e:
        raise SchemaError(
            "INVALID_PDB",
            f"Failed to read {field}: {type(e).__name__}: {e}",
            field=field,
        )
    has_atom = any(
        line.startswith("ATOM") or line.startswith("HETATM")
        for line in content.splitlines()
    )
    if not has_atom:
        raise SchemaError(
            "INVALID_PDB",
            f"{field} contains no ATOM or HETATM records: {path_str}",
            field=field,
        )
    return p


# ---------------------------------------------------------------------------
# Job identity
# ---------------------------------------------------------------------------


def generate_job_id() -> str:
    ts = datetime.now().strftime("%y%m%d_%H%M")
    suffix = secrets.token_hex(2)
    return f"ligandmpnn_{ts}_{suffix}"


def job_path(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.json"


def log_path(job_id: str) -> Path:
    return LOGS_DIR / f"{job_id}.log"


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Job store (fcntl-locked JSON per job)
# ---------------------------------------------------------------------------


class JobStore:
    """Per-job JSON file with advisory fcntl locks.

    Each job is a single file at JOBS_DIR/{job_id}.json. On-disk shape uses
    'state' and 'run_dir' — see spec §1.5 / §3. The shape is:

        {
          "job_id": str,
          "state": "pending" | "running" | "completed" | "failed" | "cancelled",
          "created_at": ISO-8601 Z,
          "updated_at": ISO-8601 Z,
          "finished_at": ISO-8601 Z | null,
          "modal_call_id": str,
          "run_dir": "/abs/…",
          "tool": "ligandmpnn_mcp",
          "input_pdb_source": "/abs/…" | null,
          "input_pdb_name": str,
          "params": { … normalized param dict … },
          "log_path": "/abs/…",
          "result_manifest": dict | null,
          "error": dict | null,
          "warnings": [str, …],
          "top_overall_confidence": float | null,  # filled by get_result
          "num_designs": int | null
        }
    """

    def __init__(self):
        ensure_cache_dirs()

    def create(self, job_id: str, data: Dict[str, Any]) -> Path:
        p = job_path(job_id)
        if p.exists():
            raise RuntimeError(f"Job file already exists: {p}")
        with open(p, "w") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                json.dump(data, f, indent=2)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def load(self, job_id: str) -> Optional[Dict[str, Any]]:
        p = job_path(job_id)
        if not p.exists():
            return None
        with open(p, "r") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                return json.load(f)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def update(self, job_id: str, **fields: Any) -> Dict[str, Any]:
        p = job_path(job_id)
        if not p.exists():
            raise FileNotFoundError(f"Job {job_id} not found")
        with open(p, "r+") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(f)
                data.update(fields)
                data["updated_at"] = utcnow_iso()
                f.seek(0)
                f.truncate()
                json.dump(data, f, indent=2)
                return data
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def list_all(
        self,
        state: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        if not JOBS_DIR.exists():
            return []
        entries: List[Dict[str, Any]] = []
        for p in JOBS_DIR.glob("ligandmpnn_*.json"):
            try:
                with open(p, "r") as f:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                    try:
                        data = json.load(f)
                    finally:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except (json.JSONDecodeError, OSError):
                continue
            if state and data.get("state") != state:
                continue
            entries.append(data)
        entries.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return entries[:limit]


# ---------------------------------------------------------------------------
# LigandMPNN output parsing
# ---------------------------------------------------------------------------


_HEADER_CONFIDENCE_RE = re.compile(r"overall_confidence=([\d.]+)")
_HEADER_SEQREC_RE = re.compile(r"seq_rec=([\d.]+)")
_HEADER_SAMPLE_RE = re.compile(r"sample=(\d+)")
_HEADER_ID_RE = re.compile(r"\bid=(\d+)")
_HEADER_T_RE = re.compile(r"T=([\d.]+)")


def parse_ligandmpnn_seqs(
    fa_path: Path,
    skip_native_template: bool = True,
    designed_chain_letter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Parse a LigandMPNN output FASTA file into a list of design dicts.

    LigandMPNN output format (empirically observed in HSV-1 r03 project):

        >1IVO_edited, T=0.1, ..., overall_confidence=NA, seq_rec=NA
        EVQLVES...VTVSS:PNSALR...QRSC              # native template (entry 0)
        >T=0.1, sample=1, score=0.823, ..., overall_confidence=0.7234, seq_rec=0.5821
        EVQLVES...VTVSS:PNSAEK...QRSC              # designed entry
        ...

    Each design body is a colon-separated concatenation of chain sequences.
    This parser:
      * reads all entries
      * (optionally) drops entry 0 as native template
      * for each designed entry, parses overall_confidence / seq_rec / sample / T
      * splits the body on ':' and either:
          - returns the full body as `sequence` when single-chain (no ':'), or
          - returns a dict {letter: seq} keyed by chain letters if multi-chain.
            Chain letters come from `designed_chain_letter` (space-separated,
            e.g. "B" or "B C"). If absent, uses 'A', 'B', 'C' ... by order.

    Returns a list sorted by rank (stable, input order). Each entry:

        {
            "rank": int,                   # 0-based in filtered list
            "sample": int | None,          # from header
            "T": float | None,
            "sequence": str | dict,        # see above
            "full_body": str,              # original body pre-split
            "overall_confidence": float | None,
            "seq_rec": float | None,
            "is_native": bool,
            "header": str,                 # original header (no leading '>')
        }
    """
    if not fa_path.exists():
        return []
    raw = fa_path.read_text()
    entries: List[Dict[str, Any]] = []

    header: Optional[str] = None
    body_parts: List[str] = []

    def _flush():
        if header is None:
            return
        body = "".join(body_parts).strip()
        entries.append({
            "header": header,
            "body": body,
        })

    for line in raw.splitlines():
        if line.startswith(">"):
            _flush()
            header = line[1:].strip()
            body_parts = []
        else:
            if line.strip():
                body_parts.append(line.strip())
    _flush()

    # Resolve designed-chain letters for multi-chain splits
    if designed_chain_letter:
        letters = designed_chain_letter.strip().split()
    else:
        letters = None

    designs: List[Dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        is_native = (idx == 0)
        if is_native and skip_native_template:
            continue
        hdr = entry["header"]
        body = entry["body"]

        conf_match = _HEADER_CONFIDENCE_RE.search(hdr)
        seqrec_match = _HEADER_SEQREC_RE.search(hdr)
        # LigandMPNN run.py currently writes "id=N" (observed 2026-04-11);
        # older/forked code may write "sample=N". Prefer id, fall back.
        id_match = _HEADER_ID_RE.search(hdr)
        sample_match = id_match or _HEADER_SAMPLE_RE.search(hdr)
        t_match = _HEADER_T_RE.search(hdr)

        try:
            overall_confidence = float(conf_match.group(1)) if conf_match else None
        except (TypeError, ValueError):
            overall_confidence = None
        try:
            seq_rec = float(seqrec_match.group(1)) if seqrec_match else None
        except (TypeError, ValueError):
            seq_rec = None
        try:
            sample = int(sample_match.group(1)) if sample_match else None
        except (TypeError, ValueError):
            sample = None
        try:
            temperature_val = float(t_match.group(1)) if t_match else None
        except (TypeError, ValueError):
            temperature_val = None

        chain_segments = body.split(":") if body else []
        if len(chain_segments) <= 1:
            sequence: Any = body
        else:
            if letters and len(letters) == len(chain_segments):
                sequence = {letters[i]: seg for i, seg in enumerate(chain_segments)}
            else:
                # Fall back to positional keys so the caller can still see all segments
                sequence = {f"seg_{i}": seg for i, seg in enumerate(chain_segments)}

        designs.append({
            "rank": len(designs),  # 0-based after filtering
            "design_index": sample,  # 1-based id from header (spec §2.3)
            "sample": sample,        # backward-compat alias
            "T": temperature_val,
            "sequence": sequence,
            "full_body": body,
            "overall_confidence": overall_confidence,
            "seq_rec": seq_rec,
            "is_native": is_native,
            "header": hdr,
        })

    return designs


def find_seqs_files(run_dir: Path) -> List[Path]:
    """Locate LigandMPNN seqs output FASTA files within run_dir."""
    if not run_dir.exists():
        return []
    candidates = list(run_dir.glob("**/seqs/*.fa")) + list(run_dir.glob("**/seqs/*.fasta"))
    return sorted(candidates)


def summarize_files(run_dir: Path) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    if not run_dir.exists():
        return files
    for p in sorted(run_dir.glob("**/*")):
        if p.is_file():
            try:
                size_kb = round(p.stat().st_size / 1024, 1)
            except OSError:
                size_kb = None
            files.append({
                "path": str(p.resolve()),
                "rel_path": str(p.relative_to(run_dir)),
                "size_kb": size_kb,
            })
    return files


# ---------------------------------------------------------------------------
# Modal error mapping
# ---------------------------------------------------------------------------


def classify_modal_exception(exc: BaseException, log_tail: str = "") -> Dict[str, Any]:
    """Map a Modal-side exception to a ligandmpnn_mcp error_code.

    Inspects the exception class name, message, and optional log tail for
    keywords. Order matters — first match wins.
    """
    name = type(exc).__name__
    msg = str(exc)
    blob = f"{name}: {msg}\n{log_tail}".lower()

    if "out of memory" in blob or "oom" in blob:
        return make_error(
            "OOM",
            "LigandMPNN ran out of GPU memory.",
            suggestion="Lower batch_size, or set gpu='A100'.",
            exception_type=name,
        )
    if "unrecognized amino acid token" in blob:
        return make_error(
            "INVALID_AA_TOKEN",
            f"LigandMPNN hit a non-standard residue: {msg}",
            suggestion=(
                "Input PDB contains non-standard residues. "
                "Clean with BioPython or remove HETATM residues not supported by LigandMPNN."
            ),
            exception_type=name,
        )
    if "unrecognized arguments" in blob or "error: unrecognized" in blob:
        return make_error(
            "LIGANDMPNN_BAD_ARG",
            f"LigandMPNN rejected CLI flag(s): {msg}",
            suggestion="Check param name spelling against LigandMPNN/run.py CLI.",
            exception_type=name,
        )
    if re.search(r"no such file or directory.*model_params", blob):
        return make_error(
            "CHECKPOINT_NOT_FOUND",
            "Checkpoint file not found under /LigandMPNN/model_params/.",
            suggestion="Verify model_checkpoint enum value against spec §2.1.1.",
            exception_type=name,
        )
    if "modulenotfounderror" in blob or "no module named" in blob:
        return make_error(
            "IMAGE_BUILD_INCOMPLETE",
            "LigandMPNN Modal image appears incomplete (missing module).",
            suggestion="Retry once; the image may be rebuilding.",
            exception_type=name,
        )
    if "authentication" in blob or "unauthorized" in blob or "auth" in name.lower():
        return make_error(
            "MODAL_AUTH",
            f"Modal authentication failed: {msg}",
            suggestion="Run 'modal token new' to refresh credentials.",
            exception_type=name,
        )
    if "prody" in blob and "parsepdb" in blob:
        return make_error(
            "EXTRACT_CHAINS_FAILED",
            f"prody.parsePDB failed during chain extraction: {msg}",
            suggestion="Verify extract_chains values match actual chain IDs in the PDB.",
            exception_type=name,
        )
    if "deadline exceeded" in blob or "streamterminatederror" in blob:
        return make_error(
            "MODAL_STREAM_TERMINATED",
            f"Modal stream terminated unexpectedly: {msg}",
            suggestion="Should not occur with spawn()-based flow; file a bug.",
            exception_type=name,
        )
    return make_error(
        "LIGANDMPNN_RUNTIME_ERROR",
        f"{name}: {msg}",
        exception_type=name,
    )
