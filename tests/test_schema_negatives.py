"""14-case schema-layer negative test suite for ligandmpnn_mcp.

Covers every rejection path from spec §3 without touching Modal or the
filesystem (except one intentional FILE_NOT_FOUND case that hits a known-
absent absolute path).

Runs as a standalone script — no pytest dependency. Prints a table of
results and exits non-zero on any failure.

Usage:
    # Must run with a python env that has pydantic 2.x installed.
    /path/to/env/bin/python tests/test_schema_negatives.py

During bring-up (before ligandmpnn_mcp has its own env) we reuse chai1_mcp's
env:
    ../chai1_mcp/env/bin/python tests/test_schema_negatives.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

# Make src/ importable
SRC_DIR = (Path(__file__).parent.parent / "src").resolve()
sys.path.insert(0, str(SRC_DIR))

from models import LigandMPNNDesignInput, validate_model  # noqa: E402
from utils import SchemaError, require_existing_pdb_file  # noqa: E402


# A minimal valid payload that each negative test will mutate. Using
# input_pdb_str avoids any filesystem touch during the Pydantic pass.
VALID_PDB_STR = (
    "HEADER    TEST\n"
    "ATOM      1  N   ALA A   1      11.104  13.207  10.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1      11.804  14.507  10.000  1.00  0.00           C\n"
    "END\n"
)


def _base_payload(**overrides: Any) -> Dict[str, Any]:
    """Build a payload that would validate cleanly, then apply overrides.

    All negative tests start from this and flip exactly the fields under test.
    """
    payload: Dict[str, Any] = {
        "output_dir": "/tmp/ligandmpnn_test_out",
        "input_pdb_path": None,
        "input_pdb_str": VALID_PDB_STR,
        "input_pdb_name": "test.pdb",
        "run_name": None,
        "model_checkpoint": "proteinmpnn_v_48_020",
        "chains_to_design": "B",
        "parse_these_chains_only": None,
        "extract_chains": None,
        "fixed_residues": None,
        "temperature": 0.1,
        "seed": 1,
        "batch_size": 1,
        "number_of_batches": 1,
        "save_stats": True,
        "vhh_framework_mode": None,
        "cdr_positions": None,
        "calc_score": False,
        "score_params_str": None,
        "gpu": None,
        "timeout_min": None,
        "extra_params_str": None,
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Self-test: the valid baseline MUST pass, otherwise every negative is moot
# ---------------------------------------------------------------------------


def assert_baseline_valid() -> None:
    try:
        validate_model(LigandMPNNDesignInput, _base_payload())
    except Exception as e:
        raise AssertionError(
            f"Baseline payload should have validated cleanly, got: {e!r}"
        )


# ---------------------------------------------------------------------------
# 14 negative cases
# ---------------------------------------------------------------------------


def run_negative(
    label: str,
    expected_code: str,
    builder: Callable[[], Tuple[type, Dict[str, Any]]],
) -> Tuple[bool, str]:
    """Run one negative case and return (passed, detail)."""
    try:
        model_cls, payload = builder()
        validate_model(model_cls, payload)
    except SchemaError as e:
        if e.error_code == expected_code:
            return True, f"{e.error_code}: {e.message[:80]}"
        return False, f"wrong code: expected {expected_code}, got {e.error_code} ({e.message[:80]})"
    except Exception as e:  # noqa: BLE001
        return False, f"unexpected exception {type(e).__name__}: {e}"
    return False, "no error raised — validation passed unexpectedly"


def case_rel_path() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        input_pdb_path="relative/path.pdb",
        input_pdb_str=None,
        input_pdb_name=None,
    )


def case_wrong_extension_cif() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        input_pdb_path="/abs/path/structure.cif",
        input_pdb_str=None,
        input_pdb_name=None,
    )


def case_invalid_pdb() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        input_pdb_str="this is not a pdb file\nno atom records here\n",
    )


def case_input_conflict() -> Tuple[type, Dict[str, Any]]:
    # Both path and str filled
    return LigandMPNNDesignInput, _base_payload(
        input_pdb_path="/abs/path/test.pdb",
        input_pdb_str=VALID_PDB_STR,
        input_pdb_name="test.pdb",
    )


def case_missing_pdb_name() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        input_pdb_str=VALID_PDB_STR,
        input_pdb_name=None,
    )


def case_vhh_invalid_mode() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        vhh_framework_mode="medium",
    )


def case_vhh_strict_missing_cdr() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        vhh_framework_mode="strict",
        cdr_positions=None,
    )


def case_vhh_strict_missing_chain_a() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        vhh_framework_mode="strict",
        cdr_positions={"H": [26, 27, 28]},  # chain H, not A
    )


def case_fixed_residues_conflict() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        vhh_framework_mode="loose",
        fixed_residues=["A22"],
    )


def case_wrong_flag_name() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        extra_params_str="--sampling_temp 0.2",
    )


def case_extra_params_overlap() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        temperature=0.1,
        extra_params_str="--temperature 0.5",
    )


def case_extra_params_unsafe() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        extra_params_str="--model_type protein_mpnn; rm -rf /",
    )


def case_fixed_residues_format() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        fixed_residues=["1", "2"],  # missing chain letter
    )


def case_batch_too_large() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        batch_size=16,
        number_of_batches=100,  # 16*100 = 1600 > 1000
    )


def case_chains_conflict() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        chains_to_design="B",
        parse_these_chains_only="A",
    )


def case_cdr_positions_bad_type() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        vhh_framework_mode="strict",
        cdr_positions={"A": ["26", "27"]},  # strings, not ints
    )


def case_invalid_checkpoint() -> Tuple[type, Dict[str, Any]]:
    return LigandMPNNDesignInput, _base_payload(
        model_checkpoint="some_bogus_checkpoint_name",
    )


# ---------------------------------------------------------------------------
# Filesystem-layer case — FILE_NOT_FOUND uses utils.require_existing_pdb_file
# directly; it isn't routed through Pydantic because path existence is a
# runtime check (models.py stays filesystem-free).
# ---------------------------------------------------------------------------


def run_file_not_found_case() -> Tuple[bool, str]:
    bogus = "/tmp/__ligandmpnn_mcp_nonexistent_{token}.pdb".format(token="xyz9876")
    try:
        require_existing_pdb_file(bogus)
    except SchemaError as e:
        if e.error_code == "FILE_NOT_FOUND":
            return True, f"{e.error_code}: {e.message[:80]}"
        return False, f"wrong code: expected FILE_NOT_FOUND, got {e.error_code}"
    except Exception as e:  # noqa: BLE001
        return False, f"unexpected exception {type(e).__name__}: {e}"
    return False, "no error raised"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


# (label, expected_error_code, builder)
CASES: List[Tuple[str, str, Callable[[], Tuple[type, Dict[str, Any]]]]] = [
    ("01 REL_PATH",                 "REL_PATH",                 case_rel_path),
    ("02 WRONG_EXTENSION (.cif)",   "WRONG_EXTENSION",          case_wrong_extension_cif),
    ("03 INVALID_PDB",              "INVALID_PDB",              case_invalid_pdb),
    ("04 INPUT_CONFLICT",           "INPUT_CONFLICT",           case_input_conflict),
    ("05 MISSING_PDB_NAME",         "MISSING_PDB_NAME",         case_missing_pdb_name),
    ("06 VHH_INVALID_MODE",         "VHH_INVALID_MODE",         case_vhh_invalid_mode),
    ("07 VHH_STRICT_MISSING_CDR",   "VHH_STRICT_MISSING_CDR",   case_vhh_strict_missing_cdr),
    ("08 VHH_STRICT_MISSING_CHAIN_A", "VHH_STRICT_MISSING_CHAIN_A", case_vhh_strict_missing_chain_a),
    ("09 FIXED_RESIDUES_CONFLICT",  "FIXED_RESIDUES_CONFLICT",  case_fixed_residues_conflict),
    ("10 WRONG_FLAG_NAME",          "WRONG_FLAG_NAME",          case_wrong_flag_name),
    ("11 EXTRA_PARAMS_OVERLAP",     "EXTRA_PARAMS_OVERLAP",     case_extra_params_overlap),
    ("12 EXTRA_PARAMS_UNSAFE",      "EXTRA_PARAMS_UNSAFE",      case_extra_params_unsafe),
    ("13 FIXED_RESIDUES_FORMAT",    "FIXED_RESIDUES_FORMAT",    case_fixed_residues_format),
    ("14 BATCH_TOO_LARGE",          "BATCH_TOO_LARGE",          case_batch_too_large),
    # Bonus cases beyond the 14 — keep them exercised so any regression
    # in the shared validator shows up in one run
    ("15 CHAINS_CONFLICT",          "CHAINS_CONFLICT",          case_chains_conflict),
    ("16 CDR_POSITIONS_BAD_TYPE",   "CDR_POSITIONS_BAD_TYPE",   case_cdr_positions_bad_type),
    ("17 INVALID_CHECKPOINT",       "INVALID_CHECKPOINT",       case_invalid_checkpoint),
]


def main() -> int:
    # Sanity: baseline must pass
    try:
        assert_baseline_valid()
    except Exception as e:
        print(f"[FATAL] Baseline payload failed to validate: {e}")
        traceback.print_exc()
        return 2

    print("Baseline valid payload: OK\n")
    print(f"{'Case':<36} {'Status':<8} {'Detail'}")
    print("-" * 110)

    passed = 0
    failed: List[str] = []

    for label, expected, builder in CASES:
        ok, detail = run_negative(label, expected, builder)
        mark = "PASS" if ok else "FAIL"
        print(f"{label:<36} {mark:<8} {detail}")
        if ok:
            passed += 1
        else:
            failed.append(label)

    # Filesystem case
    ok, detail = run_file_not_found_case()
    label = "FS FILE_NOT_FOUND"
    mark = "PASS" if ok else "FAIL"
    print(f"{label:<36} {mark:<8} {detail}")
    if ok:
        passed += 1
    else:
        failed.append(label)

    total = len(CASES) + 1
    print("-" * 110)
    print(f"Result: {passed}/{total} passed")

    if failed:
        print("\nFailed cases:")
        for f in failed:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
