"""Read-only native verification of already published artifacts.

The driver never decides by itself whether an artifact is valid IR. It asks the
private helper, which runs the same native verifier the link and emit paths use,
and it compares the owners the helper reports with the owners it was given.
Python still parses no MLIR: it only validates the helper's closed JSON report.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import packaged_toolchain
from ._publication import _PublicationError

_HELPERS: dict[str, tuple[str, str]] = {
    "source-unit": ("pycircuit-source-unit", "PYCIRCUIT_SOURCE_COMPILER"),
    "design": ("pycircuit-link", "PYCIRCUIT_LINKER"),
    "emit": ("pycircuit-emit", "PYCIRCUIT_EMITTER"),
    "optimizer": ("pycircuit-opt", "PYCIRCUIT_OPT"),
}
# Private pycircuit-link status; not exposed as a pycircuit CLI exit code.
_SOURCE_UNIT_OWNER_MISMATCH_EXIT = 3

# MLIR renders a FileLineColLoc/FileLineColRange as
# ``loc("path.py":line:column ...)``.  That spelling is useful in IR, but most
# terminals and IDEs only recognize the conventional
# ``path.py:line:column:`` diagnostic prefix.  Source paths are logical owner
# paths (rather than machine-specific absolute paths), so preserve the path and
# only adapt the location syntax at the public CLI boundary.
_PYTHON_MLIR_LOCATION = re.compile(
    r'loc\(("(?:[^"\\]|\\.)*\.py"):(\d+):(\d+)'
    r"(?:\s+to\s+(?::(\d+)|(?:(\d+):(\d+))))?\)"
)


def _public_source_locations(detail: str) -> str:
    """Render Python MLIR locations in editor-recognized diagnostic form."""

    def replace(match: re.Match[str]) -> str:
        try:
            path = json.loads(match.group(1))
        except (TypeError, ValueError, json.JSONDecodeError):
            return match.group(0)
        if type(path) is not str:
            return match.group(0)
        return f"{path}:{match.group(2)}:{match.group(3)}"

    return _PYTHON_MLIR_LOCATION.sub(replace, detail)


def native_helper(kind: str) -> Path:
    """Resolve one private native helper, or fail with the exact override."""

    name, variable = _HELPERS[kind]
    override = os.environ.get(variable)
    if override:
        path = Path(override)
        if not path.is_file():
            raise _PublicationError(f"{variable} does not name a file: {path}")
        return path
    bundled = packaged_toolchain.tool_executable(name)
    if bundled is not None:
        return bundled
    raise _PublicationError(
        f"cannot locate `{name}`: the bundled toolchain is not installed in "
        f"this tree and {variable} is not set"
    )


def _native_failure_detail(
    completed: subprocess.CompletedProcess,
    *,
    fold: bool = False,
    public_source_locations: bool = False,
) -> str:
    """Describe a failed native tool invocation.

    A negative return code means the OS killed the tool with a signal (a
    segfault, for example); stderr/stdout are usually empty then, so name the
    signal instead of reporting an empty rejection.
    """

    if completed.returncode < 0:
        return f"killed by signal {-completed.returncode}"
    detail = completed.stderr.strip() or completed.stdout.strip()
    if isinstance(detail, bytes):
        detail = detail.decode("utf-8", errors="replace")
    if public_source_locations:
        detail = _public_source_locations(detail)
    return " ".join(detail.split()) if fold else detail


def _strict_object(value: object, fields: set[str], what: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != fields:
        raise _PublicationError(f"{what} report fields are not closed")
    return value


def _owner_object(value: object, what: str) -> dict[str, str]:
    owner = _strict_object(value, {"package", "path"}, what)
    package = owner["package"]
    path = owner["path"]
    if type(package) is not str or type(path) is not str:
        raise _PublicationError(f"{what} report is not textual")
    return {"package": package, "path": path}


def _run(
    arguments: list[str],
    what: str,
    *,
    source_unit_owner_mismatch_exit: bool = False,
) -> None:
    completed = subprocess.run(arguments, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        if (
            source_unit_owner_mismatch_exit
            and completed.returncode == _SOURCE_UNIT_OWNER_MISMATCH_EXIT
        ):
            raise _PublicationError(
                "source-unit internal owner does not match its receipt"
            )
        # The native tools report over several lines; the driver's diagnostic
        # contract is one line, so the detail is folded into one.
        detail = _native_failure_detail(completed, fold=True)
        raise _PublicationError(f"{what} failed native verification: {detail}")


def verify_debug_info(path: Path, stage: str) -> None:
    if stage not in {"acir", "gfir", "hwir"}:
        raise _PublicationError("debug verification stage is invalid")
    _run(
        [str(native_helper("emit")), "--verify-debug-info", str(path), stage],
        "debug info",
    )


def verify_program_owner(
    path: Path, *, require_final: bool = False
) -> dict[str, object]:
    """Return the publication owner of a natively verified program artifact."""

    helper = native_helper("design")
    scratch = Path(tempfile.mkdtemp(prefix="pycircuit-verify-")).resolve()
    try:
        report = scratch / "entry-owner.json"
        command = [
            str(helper),
            "--design",
            str(path),
            "--verify-only",
            "--entry-owner-out",
            str(report),
        ]
        if require_final:
            command.append("--require-final")
        _run(command, "published program")
        if not report.is_file():
            raise _PublicationError(
                "published program verification produced no owner report"
            )
        value = _strict_object(
            json.loads(report.read_text(encoding="utf-8")),
            {"source", "definition"},
            "published program owner",
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    source = _owner_object(value["source"], "published program owner")
    definition = value["definition"]
    if type(definition) is not str:
        raise _PublicationError("published program owner report is not textual")
    return {
        "kind": "program",
        "source": {"package": source["package"], "path": source["path"]},
        "definition": definition,
    }


def verify_structured_program_owner(path: Path) -> dict[str, object]:
    """Verify a GFIR directory and return its directory owner."""

    owner = verify_program_owner(path)
    owner["kind"] = "structured-program"
    return owner


def verify_source_unit_owners(
    body: Path, header: Path, debug: Path | None = None
) -> tuple[dict[str, str], dict[str, str]]:
    """Return the body and header owners of a natively verified source unit."""

    helper = native_helper("design")
    scratch = Path(tempfile.mkdtemp(prefix="pycircuit-verify-")).resolve()
    try:
        report = scratch / "unit-owner.json"
        command = [
            str(helper),
            "--body",
            str(body),
            "--header",
            str(header),
            "--verify-only",
            "--unit-owner-out",
            str(report),
        ]
        if debug is not None:
            command.extend(("--debug", str(debug)))
        _run(
            command,
            "published source unit",
            source_unit_owner_mismatch_exit=True,
        )
        if not report.is_file():
            raise _PublicationError("source unit verification produced no owner report")
        value = _strict_object(
            json.loads(report.read_text(encoding="utf-8")),
            {"body", "header"},
            "source unit owner",
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return (
        _owner_object(value["body"], "source unit body owner"),
        _owner_object(value["header"], "source unit header owner"),
    )
