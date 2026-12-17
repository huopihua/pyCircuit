"""End-to-end publication contract for three-stage compiler debug information."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.system

ROOT = Path(__file__).resolve().parents[2]
CLI = "import sys; from pycircuit.cli import main; sys.exit(main(sys.argv[1:]))"

TYPES = """\
import pycircuit as ac

@ac.struct
class Word:
    data: ac.u8
"""

TOP = """\
import pycircuit as ac
from debug_e2e.types import Word

@ac.module
def Unused(value: ac.u8) -> Word:
    return Word(data=value ^ 1)

@ac.module
def Top(value: ac.u8) -> Word:
    return Word(data=value)
"""

STATIC_PARAMETERS = """\
import pycircuit as ac

@ac.module
def Provider(*, WIDTH: int = 16):
    @ac.method
    def apply(value: ac.u8) -> ac.u8:
        configured: ac.bits[WIDTH] = 0x100015
        rows: ac.table[2, ac.bits[WIDTH]] = (configured, ~configured)
        return rows[1][14:22] ^ value
"""

OBSERVATION = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    @ac.rule
    def inspect() -> None:
        {observation}
    return value
"""

MULTIPLE_OBSERVATIONS = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    @ac.rule
    def inspect() -> None:
        ac.log("info", "first", value)
        ac.report("second", value)
    return value
"""

SPECIALIZATIONS = """\
import pycircuit as ac

@ac.module
def Generic(value: ac.bits[WIDTH], *, WIDTH: int = 5) -> ac.bits[WIDTH]:
    return value | 1

@ac.module
def Top(a3: ac.u3, a5: ac.u5) -> tuple[ac.u3, ac.u5]:
    return (Generic(a3, WIDTH=3), Generic(a5, WIDTH=5))
"""


def _tool(variable: str, name: str) -> str:
    configured = os.environ.get(variable)
    if configured:
        assert Path(configured).is_file(), f"{variable} does not name a file"
        return configured
    local = ROOT / ".pycircuit_out" / "toolchain" / "build" / "bin" / name
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if not found:
        raise AssertionError(f"set {variable} or put {name} on PATH")
    return found


@pytest.fixture(scope="module")
def environment() -> dict[str, str]:
    result = os.environ.copy()
    result.update(
        {
            "PYTHONPATH": str(ROOT / "python"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYCIRCUIT_SOURCE_COMPILER": _tool(
                "PYCIRCUIT_SOURCE_COMPILER", "pycircuit-source-unit"
            ),
            "PYCIRCUIT_LINKER": _tool("PYCIRCUIT_LINKER", "pycircuit-link"),
            "PYCIRCUIT_EMITTER": _tool("PYCIRCUIT_EMITTER", "pycircuit-emit"),
            "PYCIRCUIT_OPT": _tool("PYCIRCUIT_OPT", "pycircuit-opt"),
        }
    )
    return result


def _run(
    environment: dict[str, str], *arguments: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", CLI, *map(str, arguments)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )


def _cli(environment: dict[str, str], *arguments: str) -> None:
    completed = _run(environment, *arguments)
    assert completed.returncode == 0, (
        f"command failed: {arguments!r}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    assert completed.stdout == "" and completed.stderr == ""


def _rejected(
    environment: dict[str, str], *arguments: str
) -> subprocess.CompletedProcess[str]:
    completed = _run(environment, *arguments)
    assert completed.returncode == 1, (
        f"command unexpectedly returned {completed.returncode}: {arguments!r}\n"
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )
    return completed


def _site(source: str, expression: str) -> tuple[int, int]:
    offset = source.index(expression)
    line_start = source.rfind("\n", 0, offset)
    return source.count("\n", 0, offset) + 1, offset - line_start


def _write_sources(root: Path) -> tuple[Path, Path]:
    source = root / "source"
    source.mkdir()
    types = source / "types.py"
    top = source / "top.py"
    types.write_text(TYPES, encoding="utf-8")
    top.write_text(TOP, encoding="utf-8")
    return types, top


def _compile_units(
    root: Path, environment: dict[str, str], *, debug: bool
) -> tuple[Path, Path]:
    types_source, top_source = _write_sources(root)
    units = root / "units"
    units.mkdir()
    types = units / "types"
    top = units / "top"
    debug_option = ("--emit-debug-info",) if debug else ()
    _cli(
        environment,
        "compile",
        "-c",
        types_source,
        "--source-root",
        types_source.parent,
        "--package-prefix",
        "debug_e2e",
        "-o",
        types,
        *debug_option,
    )
    _cli(
        environment,
        "compile",
        "-c",
        top_source,
        "--source-root",
        top_source.parent,
        "--package-prefix",
        "debug_e2e",
        "-I",
        types,
        "-o",
        top,
        *debug_option,
    )
    return types, top


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_debug_receipt(output: Path, target: str) -> None:
    receipt = _load(output / "generated.json")
    assert receipt["target"] == target
    debug_rows = [row for row in receipt["files"] if row["role"] == "debug"]
    assert debug_rows == [{"path": "debug.json", "role": "debug"}]
    assert all("debug.json" not in group["files"] for group in receipt["source_groups"])


def _assert_document(path: Path, stage: str) -> dict[str, object]:
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    document = json.loads(raw)
    assert document["kind"] == "pycircuit-debug-info"
    assert document["stage"] == stage
    operations = [
        row for row in document["records"] if row["record_kind"] == "operation"
    ]
    assert [row["operation_id"] for row in operations] == list(range(len(operations)))
    return document


def test_debug_info_survives_gfir_reload_and_matches_both_backends(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types, top = _compile_units(tmp_path, environment, debug=True)

    for unit, stem in ((types, "types"), (top, "top")):
        receipt = _load(unit / "unit.json")
        assert receipt["files"]["debug"] == f"{stem}.acir.debug.json"
        acir = _assert_document(unit / f"{stem}.acir.debug.json", "acir")
        assert acir["sources"] == [{"package": "debug_e2e", "path": f"{stem}.py"}]
        assert all(
            "acir_origins" not in row
            for row in acir["records"]
            if row["record_kind"] == "operation"
        )
    static_source = tmp_path / "source" / "static_parameters.py"
    static_source.write_text(STATIC_PARAMETERS, encoding="utf-8")
    static_unit = tmp_path / "units" / "static_parameters"
    _cli(
        environment,
        "compile",
        "-c",
        static_source,
        "--source-root",
        static_source.parent,
        "--package-prefix",
        "debug_e2e",
        "-o",
        static_unit,
        "--emit-debug-info",
    )
    static_document = _assert_document(
        static_unit / "static_parameters.acir.debug.json", "acir"
    )
    static_records = [
        row for row in static_document["records"] if row["record_kind"] == "static_expr"
    ]
    assert static_records
    assert all(
        segment["kind"]
        in {
            "attribute",
            "property",
            "field",
            "operand",
            "result",
            "region",
            "block",
            "argument",
            "element",
        }
        for row in static_records
        for segment in row["target"]
    )

    gfir = tmp_path / "gfir"
    _cli(
        environment,
        "link",
        "--target",
        "gfir",
        types,
        top,
        "--top",
        "debug_e2e.top.Top",
        "-o",
        gfir,
        "--emit-debug-info",
    )
    gfir_debug = _assert_document(gfir / "debug.json", "gfir")
    gfir_ir = (gfir / "design.gfir.mlir").read_text(encoding="utf-8")
    assert "ac.debug_operation_id" not in gfir_ir
    assert "ac.debug_origins" not in gfir_ir
    descriptor = _load(gfir / "gfir.json")["debug"]
    assert descriptor == {
        "path": "debug.json",
        "sha256": hashlib.sha256((gfir / "debug.json").read_bytes()).hexdigest(),
    }
    assert gfir_debug["sources"] == [
        {"package": "debug_e2e", "path": "top.py"},
        {"package": "debug_e2e", "path": "types.py"},
    ]
    assert not any(row["record_kind"] == "static_expr" for row in gfir_debug["records"])
    gfir_operations = [
        row for row in gfir_debug["records"] if row["record_kind"] == "operation"
    ]
    assert all("acir_origins" in row for row in gfir_operations)
    assert gfir_operations[0]["operation"] == "builtin.module"
    assert gfir_operations[0]["acir_origins"] == []
    assert any(
        row["operation"] == "gfir.root" and row["acir_origins"] == []
        for row in gfir_operations
    )
    top_acir = _assert_document(top / "top.acir.debug.json", "acir")
    acir_names = {
        row["operation_id"]: row["operation"]
        for row in top_acir["records"]
        if row["record_kind"] == "operation"
    }
    referenced_top_ids = {
        origin["operation_id"]
        for row in gfir_operations
        for origin in row["acir_origins"]
        if origin["source"] == 0
    }
    assert referenced_top_ids
    assert all(origin in acir_names for origin in referenced_top_ids)
    unused_ids = {
        row["operation_id"]
        for row in top_acir["records"]
        if row["record_kind"] == "operation"
        and row.get("mlir_location") == 'loc("top.py":5:1)'
    }
    assert unused_ids and unused_ids.isdisjoint(referenced_top_ids)

    final = tmp_path / "final.ac"
    _cli(
        environment,
        "link",
        "--from-gfir",
        gfir,
        "--target",
        "final",
        "-o",
        final,
    )
    outputs = {}
    digests = {}
    for target in ("cpp", "verilog"):
        output = tmp_path / target
        _cli(
            environment,
            "emit",
            final,
            "--target",
            target,
            "-o",
            output,
            "--emit-debug-info",
        )
        _assert_debug_receipt(output, target)
        outputs[target] = (output / "debug.json").read_bytes()
        digests[target] = hashlib.sha256(outputs[target]).hexdigest()
        hwir = _assert_document(output / "debug.json", "hwir")
        assert hwir["sources"] == gfir_debug["sources"]

    assert outputs["cpp"] == outputs["verilog"]
    assert digests["cpp"] == digests["verilog"]

    repeated = tmp_path / "cpp-repeated"
    _cli(
        environment,
        "emit",
        final,
        "--target",
        "cpp",
        "-o",
        repeated,
        "--emit-debug-info",
    )
    _assert_debug_receipt(repeated, "cpp")
    assert (repeated / "debug.json").read_bytes() == outputs["cpp"]


def test_debug_info_remains_opt_in_for_both_backends(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types, top = _compile_units(tmp_path, environment, debug=False)
    for unit in (types, top):
        assert "debug" not in _load(unit / "unit.json")["files"]
        assert not list(unit.glob("*.debug.json"))

    final = tmp_path / "final.ac"
    _cli(
        environment,
        "link",
        types,
        top,
        "--top",
        "debug_e2e.top.Top",
        "-o",
        final,
    )
    for target in ("cpp", "verilog"):
        output = tmp_path / target
        _cli(environment, "emit", final, "--target", target, "-o", output)
        receipt = _load(output / "generated.json")
        assert not (output / "debug.json").exists()
        assert all(row["role"] != "debug" for row in receipt["files"])


@pytest.mark.parametrize(
    "observation",
    ('ac.log("info", "event", value)', 'ac.report("value", value)'),
    ids=("log", "report"),
)
def test_verilog_emit_failure_is_traced_to_observation_site_through_gfir_debug(
    tmp_path: Path, environment: dict[str, str], observation: str
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    observation_source = source / "observation.py"
    source_text = OBSERVATION.format(observation=observation)
    observation_source.write_text(source_text, encoding="utf-8")

    unit = tmp_path / "unit"
    _cli(
        environment,
        "compile",
        "-c",
        observation_source,
        "--source-root",
        source,
        "--package-prefix",
        "debug_failure",
        "-o",
        unit,
        "--emit-debug-info",
    )
    gfir = tmp_path / "gfir"
    _cli(
        environment,
        "link",
        "--target",
        "gfir",
        unit,
        "--top",
        "debug_failure.observation.Top",
        "-o",
        gfir,
        "--emit-debug-info",
    )
    final = tmp_path / "final.ac"
    _cli(
        environment,
        "link",
        "--from-gfir",
        gfir,
        "--target",
        "final",
        "-o",
        final,
    )
    assert '"ac.observe"' in final.read_text(encoding="utf-8")

    cpp = tmp_path / "cpp"
    _cli(
        environment,
        "emit",
        final,
        "--target",
        "cpp",
        "-o",
        cpp,
        "--emit-debug-info",
    )
    _assert_debug_receipt(cpp, "cpp")

    verilog = tmp_path / "verilog"
    rejected = _rejected(
        environment,
        "emit",
        final,
        "--target",
        "verilog",
        "-o",
        verilog,
    )
    diagnostic = rejected.stdout + rejected.stderr
    assert (
        "'ac.observe' op hardware instrumentation emission is not implemented"
        in diagnostic
    )
    line, column = _site(source_text, observation)
    assert f"observation.py:{line}:{column}: error:" in diagnostic
    assert 'loc("observation.py"' not in diagnostic
    assert "<stdin>" not in diagnostic
    assert not verilog.exists()

    debug = _assert_document(gfir / "debug.json", "gfir")
    observation_sites = [
        row
        for row in debug["records"]
        if row["record_kind"] == "authored_site" and row["operation"] == "ac.observe"
    ]
    assert len(observation_sites) == 1
    location = observation_sites[0]["location_dict"]
    assert observation_sites[0]["source"] == 0
    assert debug["sources"] == [{"package": "debug_failure", "path": "observation.py"}]
    assert location["path"] == "observation.py"
    assert (location["line"], location["column"]) == (line, column)


def test_gfir_operations_reference_each_authored_observation_site(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    path = source / "multiple.py"
    path.write_text(MULTIPLE_OBSERVATIONS, encoding="utf-8")
    unit = tmp_path / "unit"
    _cli(
        environment,
        "compile",
        "-c",
        path,
        "--source-root",
        source,
        "--package-prefix",
        "debug_multiple",
        "-o",
        unit,
        "--emit-debug-info",
    )
    gfir = tmp_path / "gfir"
    _cli(
        environment,
        "link",
        "--target",
        "gfir",
        unit,
        "--top",
        "debug_multiple.multiple.Top",
        "-o",
        gfir,
        "--emit-debug-info",
    )
    debug = _assert_document(gfir / "debug.json", "gfir")
    sites = {
        row["authored_site_id"]: row
        for row in debug["records"]
        if row["record_kind"] == "authored_site" and row["operation"] == "ac.observe"
    }
    effects = [
        row
        for row in debug["records"]
        if row["record_kind"] == "operation" and row["operation"] == "gfir.effect"
    ]
    assert len(sites) == len(effects) == 2
    assert {row["authored_site_ref"] for row in effects} == set(sites)
    expected = {
        _site(MULTIPLE_OBSERVATIONS, 'ac.log("info", "first", value)'),
        _site(MULTIPLE_OBSERVATIONS, 'ac.report("second", value)'),
    }
    actual = {
        (
            sites[row["authored_site_ref"]]["location_dict"]["line"],
            sites[row["authored_site_ref"]]["location_dict"]["column"],
        )
        for row in effects
    }
    assert actual == expected
    assert all(row["acir_origins"] for row in effects)


def test_link_rejects_acir_debug_that_does_not_match_its_body(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types, _ = _compile_units(tmp_path, environment, debug=True)
    body = types / "types.acir"
    interface = types / "types.interface.acir"
    document = _load(types / "types.acir.debug.json")
    operation = next(
        row for row in document["records"] if row["record_kind"] == "operation"
    )
    operation["operation"] = "ac.tampered"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "rejected-gfir"
    completed = subprocess.run(
        [
            environment["PYCIRCUIT_LINKER"],
            "--body",
            str(body),
            "--header",
            str(interface),
            "--debug",
            str(tampered),
            "--top",
            "debug_e2e.types.Word",
            "--output",
            str(output),
            "--emit-debug-info",
        ],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 1
    assert "ACIR debug digest does not match its body" in completed.stderr
    assert not output.exists()


def test_specialized_gfir_clones_retain_their_shared_acir_identity(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    path = source / "specializations.py"
    path.write_text(SPECIALIZATIONS, encoding="utf-8")
    unit = tmp_path / "unit"
    _cli(
        environment,
        "compile",
        "-c",
        path,
        "--source-root",
        source,
        "--package-prefix",
        "debug_specialization",
        "-o",
        unit,
        "--emit-debug-info",
    )
    gfir = tmp_path / "gfir"
    _cli(
        environment,
        "link",
        "--target",
        "gfir",
        unit,
        "--top",
        "debug_specialization.specializations.Top",
        "-o",
        gfir,
        "--emit-debug-info",
    )
    debug = _assert_document(gfir / "debug.json", "gfir")
    counts: dict[tuple[int, int], int] = {}
    for row in debug["records"]:
        if row["record_kind"] != "operation":
            continue
        for origin in row["acir_origins"]:
            key = (origin["source"], origin["operation_id"])
            counts[key] = counts.get(key, 0) + 1
    assert any(count > 1 for count in counts.values())
    assert (
        sum(
            row["operation"] == "gfir.module"
            for row in debug["records"]
            if row["record_kind"] == "operation"
        )
        >= 3
    )
