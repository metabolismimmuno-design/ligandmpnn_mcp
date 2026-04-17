"""Pydantic input models for ligandmpnn_mcp tools.

Centralizes all schema-layer validation for the 5 tools. Every cross-field
constraint from the spec (§2, §3) is encoded as a @model_validator(mode='after')
so that 14 negative tests can exercise validation directly via model
construction without touching FastMCP or Modal.

Public surface:
- LigandMPNNDesignInput  (the 22-field tool 2.1)
- LigandMPNNJobIdInput   (shared get_status / get_result / cancel)
- LigandMPNNGetResultInput
- LigandMPNNListJobsInput
- CHECKPOINT_ALIAS_MAP   (model_checkpoint enum → filename)
- BANNED_EXTRA_FLAGS     (extra_params_str blacklist)
- validate_model         (helper that returns SchemaError on ValidationError)

The spec says tools should keep their on-disk JSON cache using "state"
(not "status") and "run_dir" to satisfy `pmcp jobs` schema v1 from day one.
This file encodes the spec enum values; server.py is responsible for writing
them unchanged to the cache.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Constants shared across models
# ---------------------------------------------------------------------------

# Map `model_checkpoint` enum values to the .pt filenames shipped with
# LigandMPNN's get_model_params.sh download. The v0 spec (§2.1.1) assumes
# soluble_mpnn ≈ proteinmpnn_v_48_020 — implementation conversation must
# verify against `ls /LigandMPNN/model_params/` and update this map if
# independent SolubleMPNN weights exist.
CHECKPOINT_ALIAS_MAP: Dict[str, str] = {
    # Standard ProteinMPNN
    "proteinmpnn_v_48_002": "proteinmpnn_v_48_002.pt",
    "proteinmpnn_v_48_010": "proteinmpnn_v_48_010.pt",
    "proteinmpnn_v_48_020": "proteinmpnn_v_48_020.pt",
    "proteinmpnn_v_48_030": "proteinmpnn_v_48_030.pt",
    # Ligand-aware variants
    "ligandmpnn_v_32_005_25": "ligandmpnn_v_32_005_25.pt",
    "ligandmpnn_v_32_010_25": "ligandmpnn_v_32_010_25.pt",
    "ligandmpnn_v_32_020_25": "ligandmpnn_v_32_020_25.pt",
    "ligandmpnn_v_32_030_25": "ligandmpnn_v_32_030_25.pt",
    # SolubleMPNN: v0 spec notes these may share the v_48_020 checkpoint;
    # aliases kept for forward-compat if independent weights appear.
    "solublempnn_v_48_020": "proteinmpnn_v_48_020.pt",
    "solublempnn_v_48_030": "proteinmpnn_v_48_030.pt",
    # AbMPNN: ProteinMPNN fine-tuned on SAbDab antibody structures (Exscientia, arXiv:2310.19513).
    # Weights: https://zenodo.org/record/8164693 — downloaded into image at build time.
    # Recommended for VHH/Ab CDR sequence design; ~60% sequence recovery vs ~35% for generic ProteinMPNN.
    "abmpnn": "abmpnn.pt",
}


# Flags that must not appear in `extra_params_str` because a first-class
# parameter already controls them. Order matters only for error readability.
BANNED_EXTRA_FLAGS: Dict[str, str] = {
    "--checkpoint_protein_mpnn": "model_checkpoint",
    "--temperature": "temperature",
    "--seed": "seed",
    "--batch_size": "batch_size",
    "--number_of_batches": "number_of_batches",
    "--save_stats": "save_stats",
    "--chains_to_design": "chains_to_design",
    "--parse_these_chains_only": "parse_these_chains_only",
    "--fixed_residues": "fixed_residues (or vhh_framework_mode)",
    "--out_folder": "(set by MCP internally)",
    "--pdb_path": "(set by MCP internally)",
}


# Common LigandMPNN CLI name traps. First entry is the authoritative error.
WRONG_FLAG_NAMES: Dict[str, str] = {
    "--sampling_temp": (
        "Use temperature parameter instead "
        "(LigandMPNN uses --temperature, not --sampling_temp)"
    ),
}


# Shell metachars that must not appear in string params even if not in the
# banned flag list; prevents command injection via extra_params_str.
_SHELL_METACHAR_RE = re.compile(r"[;`$|&<>\\]")


# Token formats
_RESIDUE_TOKEN_RE = re.compile(r"^[A-Za-z]\d+$")          # e.g. "A22"
_CHAINS_SINGLE_RE = re.compile(r"^[A-Za-z]( [A-Za-z])*$")  # "B" or "B C"
_EXTRACT_CHAINS_RE = re.compile(r"^[A-Za-z,]+$")           # "AC" or "A,C"
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_PDB_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-.]{1,128}\.pdb$")


class ResponseFormat(str, Enum):
    """Output format hint for the get_result tool."""

    DICT = "dict"     # Default: return structured dict (FastMCP serializes)
    JSON = "json"     # Stringified JSON for code-exec clients


# ---------------------------------------------------------------------------
# SchemaError mirrored from utils.py to avoid circular import
# ---------------------------------------------------------------------------
#
# models.py cannot import from utils.py because utils.py uses SchemaError
# for runtime helpers (require_absolute_path etc.) and we want models.py
# to be importable standalone for negative tests. So we raise a plain
# ValueError with a structured payload and let validate_model() translate
# it to the shared SchemaError type at the boundary.


class SchemaValidationFailure(ValueError):
    """Raised by model validators to propagate (error_code, message, extra)
    through Pydantic's ValidationError without losing structure."""

    def __init__(self, error_code: str, message: str, **extra: Any):
        super().__init__(f"[{error_code}] {message}")
        self.error_code = error_code
        self.message = message
        self.extra = extra


# ---------------------------------------------------------------------------
# LigandMPNNDesignInput — the main tool (ligandmpnn_design)
# ---------------------------------------------------------------------------


class LigandMPNNDesignInput(BaseModel):
    """Input schema for ligandmpnn_design.

    Field-level constraints are enforced by Pydantic. Cross-field rules
    (mutual exclusion, VHH mode coherence, extra_params_str blacklist) live
    in the @model_validator methods below and each raise a
    SchemaValidationFailure with an explicit error_code.
    """

    model_config = ConfigDict(
        str_strip_whitespace=False,  # do NOT strip — whitespace in PDB bodies is meaningful
        extra="forbid",
        validate_assignment=False,
    )

    # ---- input source (mutex) ----
    input_pdb_path: Optional[str] = Field(
        default=None,
        description="Absolute path to a .pdb file. Mutually exclusive with input_pdb_str.",
    )
    input_pdb_str: Optional[str] = Field(
        default=None,
        description="PDB file content as a string. Must contain ATOM or HETATM records.",
    )
    input_pdb_name: Optional[str] = Field(
        default=None,
        description="Filename for input_pdb_str mode (e.g. 'nb_complex.pdb'). Required when input_pdb_str is used.",
    )

    # ---- output wiring ----
    output_dir: str = Field(
        ...,
        description="Absolute directory where per-run output folders are written.",
    )
    run_name: Optional[str] = Field(
        default=None,
        description="Sub-folder name under output_dir. Defaults to a YYMMDDHHMM timestamp.",
    )

    # ---- model selection ----
    model_checkpoint: str = Field(
        default="proteinmpnn_v_48_020",
        description="LigandMPNN model weights alias. See CHECKPOINT_ALIAS_MAP for allowed values.",
    )

    # ---- chain selection (mutex pair) ----
    chains_to_design: Optional[str] = Field(
        default=None,
        description="Space-separated chain letters to design, e.g. 'B' or 'B C'.",
    )
    parse_these_chains_only: Optional[str] = Field(
        default=None,
        description="Space-separated chain letters for LigandMPNN to parse and use as context.",
    )
    extract_chains: Optional[str] = Field(
        default=None,
        description="Chains to extract from PDB before design, e.g. 'AC' or 'A,C' (prody).",
    )

    # ---- fixed residues path (mutex with vhh_framework_mode) ----
    fixed_residues: Optional[List[str]] = Field(
        default=None,
        description="List of residue tokens to freeze, e.g. ['A22', 'A37']. Mutually exclusive with vhh_framework_mode.",
    )

    # ---- sampling params ----
    temperature: float = Field(
        default=0.1,
        gt=0.0,
        le=2.0,
        description="Sampling temperature. LigandMPNN flag is --temperature (NOT --sampling_temp).",
    )
    seed: int = Field(
        default=1,
        ge=0,
        description="Non-negative random seed.",
    )
    batch_size: int = Field(
        default=1,
        ge=1,
        le=16,
        description="Number of sequences generated per forward pass.",
    )
    number_of_batches: int = Field(
        default=1,
        ge=1,
        description="Number of forward passes. Total designs = batch_size * number_of_batches.",
    )
    save_stats: bool = Field(
        default=True,
        description="Dump per-position log-prob statistics.",
    )

    # ---- VHH framework mode (user-authored feature) ----
    vhh_framework_mode: Optional[str] = Field(
        default=None,
        description="One of 'loose' | 'strict' | None. Fixes VHH framework residues. See spec §2.1.1.",
    )
    vhh_chain: str = Field(
        default="A",
        description=(
            "Chain ID of the VHH in the input PDB. Default 'A'. "
            "Set to 'B' when VHH comes from RFdiffusion output (chain B = binder, chain A = antigen). "
            "Must be a single uppercase letter. Only used when vhh_framework_mode is set."
        ),
    )
    # Typed as List[Any] so Pydantic does NOT coerce "26" → 26; strict int
    # check is done in the _check_vhh_mode validator below.
    cdr_positions: Optional[Dict[str, List[Any]]] = Field(
        default=None,
        description=(
            "Dict mapping chain letter to CDR residue numbers. Required for vhh_framework_mode='strict'. "
            "Key must match vhh_chain, e.g. {'B': [26, 27, 28, ...]} when vhh_chain='B'."
        ),
    )

    # ---- score hook ----
    calc_score: bool = Field(
        default=False,
        description="Run LigandMPNN's score.py on outputs (slow, default off).",
    )
    score_params_str: Optional[str] = Field(
        default=None,
        description="Extra params forwarded to score.py when calc_score=True.",
    )

    # ---- runtime overrides ----
    gpu: Optional[str] = Field(
        default=None,
        description="Modal GPU type: 'A10G' | 'A100'. None keeps deploy-time default.",
    )
    timeout_min: Optional[int] = Field(
        default=None,
        ge=5,
        le=60,
        description="Modal function timeout in minutes. None keeps deploy-time default.",
    )

    # ---- escape hatch ----
    extra_params_str: Optional[str] = Field(
        default=None,
        description="Transparent pass-through to LigandMPNN run.py. Restricted by BANNED_EXTRA_FLAGS.",
    )

    # ---- cross-field validators ----

    @model_validator(mode="after")
    def _check_input_source_mutex(self) -> "LigandMPNNDesignInput":
        filled = [x for x in (self.input_pdb_path, self.input_pdb_str) if x is not None and x != ""]
        if len(filled) != 1:
            raise SchemaValidationFailure(
                "INPUT_CONFLICT",
                "Exactly one of input_pdb_path or input_pdb_str must be provided.",
            )
        if self.input_pdb_str is not None and self.input_pdb_str != "":
            if self.input_pdb_name is None or self.input_pdb_name == "":
                raise SchemaValidationFailure(
                    "MISSING_PDB_NAME",
                    "input_pdb_str requires an accompanying input_pdb_name (e.g. 'nb_complex.pdb').",
                )
            if not _PDB_FILENAME_RE.match(self.input_pdb_name):
                raise SchemaValidationFailure(
                    "MISSING_PDB_NAME",
                    f"input_pdb_name must match ^[A-Za-z0-9_\\-.]{{1,128}}\\.pdb$, got: {self.input_pdb_name!r}",
                )
        return self

    @model_validator(mode="after")
    def _check_input_pdb_path_shape(self) -> "LigandMPNNDesignInput":
        """Path-level checks for input_pdb_path. Existence is deferred to
        server.py (to keep models.py filesystem-free for unit tests), but
        the path must be absolute and have a .pdb suffix."""
        if self.input_pdb_path is None or self.input_pdb_path == "":
            return self
        from pathlib import PurePosixPath, PureWindowsPath

        p = self.input_pdb_path
        # absolute = starts with / on POSIX or drive letter on win
        is_abs = p.startswith("/") or (len(p) >= 3 and p[1:3] == ":\\")
        if not is_abs:
            raise SchemaValidationFailure(
                "REL_PATH",
                f"input_pdb_path must be absolute, got: {p}. "
                f"Use e.g. str(pathlib.Path(x).resolve()).",
                field="input_pdb_path",
            )
        # suffix check
        lower = p.lower()
        if lower.endswith(".cif") or lower.endswith(".mmcif"):
            raise SchemaValidationFailure(
                "WRONG_EXTENSION",
                f"LigandMPNN does not accept CIF input; got: {p}. "
                f"Convert via Bio.PDB.PDBIO() first.",
                field="input_pdb_path",
            )
        if not lower.endswith(".pdb"):
            raise SchemaValidationFailure(
                "WRONG_EXTENSION",
                f"input_pdb_path must have .pdb suffix, got: {p}",
                field="input_pdb_path",
            )
        return self

    @model_validator(mode="after")
    def _check_input_pdb_str_content(self) -> "LigandMPNNDesignInput":
        if self.input_pdb_str is None or self.input_pdb_str == "":
            return self
        content = self.input_pdb_str
        has_atom = any(
            line.startswith("ATOM") or line.startswith("HETATM")
            for line in content.splitlines()
        )
        if not has_atom:
            raise SchemaValidationFailure(
                "INVALID_PDB",
                "input_pdb_str contains no ATOM or HETATM records.",
            )
        return self

    @model_validator(mode="after")
    def _check_output_dir_abs(self) -> "LigandMPNNDesignInput":
        if not (self.output_dir.startswith("/") or (len(self.output_dir) >= 3 and self.output_dir[1:3] == ":\\")):
            raise SchemaValidationFailure(
                "REL_PATH",
                f"output_dir must be absolute, got: {self.output_dir}",
                field="output_dir",
            )
        return self

    @model_validator(mode="after")
    def _check_run_name(self) -> "LigandMPNNDesignInput":
        if self.run_name is not None and not _RUN_NAME_RE.match(self.run_name):
            raise SchemaValidationFailure(
                "INVALID_RUN_NAME",
                f"run_name must match ^[A-Za-z0-9_\\-]{{1,64}}$, got: {self.run_name!r}",
            )
        return self

    @model_validator(mode="after")
    def _check_model_checkpoint(self) -> "LigandMPNNDesignInput":
        if self.model_checkpoint not in CHECKPOINT_ALIAS_MAP:
            allowed = sorted(CHECKPOINT_ALIAS_MAP.keys())
            raise SchemaValidationFailure(
                "INVALID_CHECKPOINT",
                f"model_checkpoint={self.model_checkpoint!r} is not in the allowed set. "
                f"Allowed: {allowed}",
            )
        return self

    @model_validator(mode="after")
    def _check_chain_params(self) -> "LigandMPNNDesignInput":
        if self.chains_to_design is not None and self.parse_these_chains_only is not None:
            raise SchemaValidationFailure(
                "CHAINS_CONFLICT",
                "Pass either chains_to_design or parse_these_chains_only, not both.",
            )
        for field, val in (
            ("chains_to_design", self.chains_to_design),
            ("parse_these_chains_only", self.parse_these_chains_only),
        ):
            if val is not None and not _CHAINS_SINGLE_RE.match(val):
                raise SchemaValidationFailure(
                    "INVALID_CHAIN_FORMAT",
                    f"{field} must match '^[A-Za-z]( [A-Za-z])*$' (single letters space-separated), got: {val!r}",
                )
        if self.extract_chains is not None and not _EXTRACT_CHAINS_RE.match(self.extract_chains):
            raise SchemaValidationFailure(
                "INVALID_CHAIN_FORMAT",
                f"extract_chains must match '^[A-Za-z,]+$', got: {self.extract_chains!r}",
            )
        return self

    @model_validator(mode="after")
    def _check_fixed_residues_format(self) -> "LigandMPNNDesignInput":
        if self.fixed_residues is None:
            return self
        for tok in self.fixed_residues:
            if not isinstance(tok, str) or not _RESIDUE_TOKEN_RE.match(tok):
                raise SchemaValidationFailure(
                    "FIXED_RESIDUES_FORMAT",
                    f"Each fixed_residues entry must match '^[A-Za-z]\\d+$' "
                    f"(e.g. 'A22'); got: {tok!r}",
                )
        return self

    @model_validator(mode="after")
    def _check_vhh_chain(self) -> "LigandMPNNDesignInput":
        if not self.vhh_chain or len(self.vhh_chain) != 1 or not self.vhh_chain.isalpha():
            raise SchemaValidationFailure(
                "VHH_INVALID_CHAIN",
                f"vhh_chain must be a single letter (e.g. 'A' or 'B'), got: {self.vhh_chain!r}",
            )
        return self

    @model_validator(mode="after")
    def _check_vhh_mode(self) -> "LigandMPNNDesignInput":
        if self.vhh_framework_mode is None:
            if self.cdr_positions is not None:
                # warning, not error; allow for forward-compat but don't silently use it
                pass
            return self
        if self.vhh_framework_mode not in ("loose", "strict"):
            raise SchemaValidationFailure(
                "VHH_INVALID_MODE",
                f"vhh_framework_mode must be one of: 'loose', 'strict', or None. "
                f"Got: {self.vhh_framework_mode!r}",
            )
        if self.vhh_framework_mode == "strict":
            if self.cdr_positions is None or len(self.cdr_positions) == 0:
                raise SchemaValidationFailure(
                    "VHH_STRICT_MISSING_CDR",
                    f"vhh_framework_mode='strict' requires cdr_positions, "
                    f"e.g. {{'{self.vhh_chain}': [26, 27, 28, ...]}}",
                )
            if self.vhh_chain not in self.cdr_positions:
                raise SchemaValidationFailure(
                    "VHH_STRICT_MISSING_CHAIN",
                    f"cdr_positions must include the VHH chain '{self.vhh_chain}' "
                    f"(matches vhh_chain='{self.vhh_chain}'). "
                    f"Got keys: {sorted(self.cdr_positions.keys())}",
                )
            for chain, positions in self.cdr_positions.items():
                if not isinstance(positions, list) or len(positions) == 0:
                    raise SchemaValidationFailure(
                        "CDR_POSITIONS_BAD_TYPE",
                        f"cdr_positions[{chain!r}] must be a non-empty list of positive ints.",
                    )
                for pos in positions:
                    if not isinstance(pos, int) or isinstance(pos, bool) or pos <= 0:
                        raise SchemaValidationFailure(
                            "CDR_POSITIONS_BAD_TYPE",
                            f"cdr_positions[{chain!r}] contains non-positive-int value: {pos!r}",
                        )
        return self

    @model_validator(mode="after")
    def _check_fixed_residues_vhh_mutex(self) -> "LigandMPNNDesignInput":
        if self.vhh_framework_mode is not None and self.fixed_residues is not None:
            raise SchemaValidationFailure(
                "FIXED_RESIDUES_CONFLICT",
                "Cannot combine vhh_framework_mode with fixed_residues; "
                "vhh_framework_mode generates fixed_residues internally.",
            )
        return self

    @model_validator(mode="after")
    def _check_batch_total(self) -> "LigandMPNNDesignInput":
        if self.number_of_batches > 200:
            # hard cap only at 1000 to stay aligned with spec; warning above 200 is handled in server.py
            pass
        total = self.batch_size * self.number_of_batches
        if total > 1000:
            raise SchemaValidationFailure(
                "BATCH_TOO_LARGE",
                f"Total designs (batch_size * number_of_batches = {total}) > 1000. "
                f"Reduce batch_size or number_of_batches.",
            )
        return self

    @model_validator(mode="after")
    def _check_gpu(self) -> "LigandMPNNDesignInput":
        if self.gpu is not None and self.gpu not in {"A10G", "A100"}:
            raise SchemaValidationFailure(
                "INVALID_PARAM",
                f"gpu must be one of 'A10G' | 'A100' | None, got {self.gpu!r}",
                field="gpu",
            )
        return self

    @model_validator(mode="after")
    def _check_extra_params(self) -> "LigandMPNNDesignInput":
        """Run LigandMPNN-specific flag validation on all string-valued
        params that might carry a --flag value, plus extra_params_str.

        Enforces two rules:
          1. WRONG_FLAG_NAME — any known-wrong flag (e.g. --sampling_temp)
             anywhere in any string param is rejected.
          2. EXTRA_PARAMS_OVERLAP — any flag that a first-class parameter
             controls is rejected from extra_params_str.
          3. EXTRA_PARAMS_UNSAFE — shell metacharacters in extra_params_str
             are rejected.
        """
        candidate_strings = [
            ("extra_params_str", self.extra_params_str),
            ("score_params_str", self.score_params_str),
        ]

        # (1) wrong flag names anywhere
        for field, val in candidate_strings:
            if val is None:
                continue
            for bad_flag, suggestion in WRONG_FLAG_NAMES.items():
                if bad_flag in val:
                    raise SchemaValidationFailure(
                        "WRONG_FLAG_NAME",
                        f"{field} contains invalid flag {bad_flag!r}. {suggestion}",
                        field=field,
                    )

        # (2) extra_params_str overlap with first-class params
        if self.extra_params_str is not None:
            # (3) shell metacharacters
            if _SHELL_METACHAR_RE.search(self.extra_params_str):
                raise SchemaValidationFailure(
                    "EXTRA_PARAMS_UNSAFE",
                    "extra_params_str contains shell metacharacters "
                    "(one of: ; ` $ | & < > \\). Remove them.",
                )
            for bad_flag, replacement in BANNED_EXTRA_FLAGS.items():
                # Match as a whole token — "--temperature" should hit but
                # "--temperature_scaled" should not.
                pattern = rf"(?:^|\s){re.escape(bad_flag)}(?:\s|=|$)"
                if re.search(pattern, self.extra_params_str):
                    raise SchemaValidationFailure(
                        "EXTRA_PARAMS_OVERLAP",
                        f"extra_params_str contains {bad_flag!r} which is controlled by "
                        f"the '{replacement}' parameter. Use the first-class parameter instead.",
                        conflicting_flag=bad_flag,
                        use_param=replacement,
                    )
        return self


# ---------------------------------------------------------------------------
# Supporting input models (simple)
# ---------------------------------------------------------------------------


class LigandMPNNJobIdInput(BaseModel):
    """Input for get_status / cancel (single job_id)."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1, description="Job id returned by ligandmpnn_design.")


class LigandMPNNGetResultInput(BaseModel):
    """Input for ligandmpnn_get_result."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(..., min_length=1)
    parse_sequences: bool = Field(default=True, description="Parse seqs/*.fa output into designs list.")
    skip_native_template: bool = Field(
        default=True,
        description="Skip the first FASTA entry (LigandMPNN native template).",
    )


class LigandMPNNListJobsInput(BaseModel):
    """Input for ligandmpnn_list_jobs."""

    model_config = ConfigDict(extra="forbid")

    state: Optional[str] = Field(
        default=None,
        description="Optional filter: pending | running | completed | failed | cancelled.",
    )
    limit: int = Field(default=20, ge=1, le=200)

    @model_validator(mode="after")
    def _check_state(self) -> "LigandMPNNListJobsInput":
        if self.state is not None and self.state not in {
            "pending", "running", "completed", "failed", "cancelled",
        }:
            raise SchemaValidationFailure(
                "INVALID_PARAM",
                f"state must be one of pending|running|completed|failed|cancelled, "
                f"got {self.state!r}",
                field="state",
            )
        return self


# ---------------------------------------------------------------------------
# Validation boundary helper
# ---------------------------------------------------------------------------


def validate_model(model_cls: type, payload: Dict[str, Any]) -> Any:
    """Construct `model_cls(**payload)` and, on failure, raise a SchemaError
    (imported lazily from utils to avoid circular deps).

    Returns the validated model instance.
    """
    from pydantic import ValidationError

    try:
        return model_cls(**payload)
    except ValidationError as e:
        # Pydantic wraps our SchemaValidationFailure exceptions. Dig out the
        # first one that has our structured attrs; fall back to a generic
        # INVALID_PARAM using the first error entry.
        code = "INVALID_PARAM"
        message = str(e.errors()[0]["msg"]) if e.errors() else str(e)
        extra: Dict[str, Any] = {}
        for err in e.errors():
            ctx = err.get("ctx", {}) or {}
            inner = ctx.get("error")
            if isinstance(inner, SchemaValidationFailure):
                code = inner.error_code
                message = inner.message
                extra = dict(inner.extra)
                break
            # Pydantic v2 may expose the original exception via "error" key
            if isinstance(inner, Exception) and hasattr(inner, "error_code"):
                code = inner.error_code
                message = getattr(inner, "message", str(inner))
                extra = dict(getattr(inner, "extra", {}))
                break
        # Range errors from Field(ge=, le=, gt=) stay as INVALID_PARAM with
        # a readable message.
        from utils import SchemaError
        raise SchemaError(code, message, **extra)
