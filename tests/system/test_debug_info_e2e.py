"""End-to-end publication contract for three-stage compiler debug information."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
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

INTERFACE_TYPES = """\
import pycircuit as ac

@ac.struct
class First:
    value: ac.u8

@ac.module
def Internal(value: ac.u8) -> ac.u8:
    @ac.rule
    def work() -> None:
        pass
    return value

@ac.struct
class Second:
    value: ac.u8
"""

INTERFACE_CONSUMER = """\
import pycircuit as ac
from debug_interface.types import Second

@ac.module
def Top(value: ac.u8) -> Second:
    return Second(value=value)
"""

REPEATED_BINARY = """\
import pycircuit as ac

@ac.module
def Top(a: ac.u8, b: ac.u8) -> ac.u8:
    first = a ^ 1
    second = b ^ 2
    return first ^ second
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

SPECIALIZED_OBSERVATION = """\
import pycircuit as ac

@ac.module
def Generic(value: ac.bits[WIDTH], *, WIDTH: int = 5) -> ac.bits[WIDTH]:
    @ac.rule
    def inspect() -> None:
        ac.report("specialized", value)
    return value | 1

@ac.module
def Top(a3: ac.u3, a5: ac.u5) -> tuple[ac.u3, ac.u5]:
    return (Generic(a3, WIDTH=3), Generic(a5, WIDTH=5))
"""

GFIR_PROVENANCE_PATHS = """\
import pycircuit as ac

@ac.struct
class Word:
    value: ac.u8

@ac.module
def Cell() -> Word:
    state: ac.u8 = 0

    @ac.method
    def write(next_value: ac.u8) -> None:
        state = next_value

    return Word(value=state)

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> Word:
    cell = Cell()

    @ac.rule(guard=lambda: enable)
    def update() -> None:
        cell.write(value)

    return cell
"""

GFIR_REWRITE_PROVENANCE = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u1
    right: ac.u1

def update(entries: ac.table[2, ac.u1], selector: ac.u1,
           payload: ac.u1) -> ac.u1:
    entries[0] = payload
    match selector:
        case 0:
            result = entries[0]
        case _:
            result = payload
    return result

@ac.module
def Top(selector: ac.u1, payload: ac.u1) -> Pair:
    packet: Pair = Pair(left=0, right=0)
    entries = ac.table[2, ac.u1](init=0)

    @ac.rule
    def apply() -> None:
        packet.left = update(entries, selector, payload)

    return packet
"""

NESTED_HELPER_PROVENANCE = """\
import pycircuit as ac

def inner(value: ac.u8) -> ac.u8:
    return value + 1

def outer(value: ac.u8) -> ac.u8:
    return inner(value) ^ 3

@ac.module
def Top(value: ac.u8) -> tuple[ac.u8, ac.u8]:
    first = outer(value)
    second = outer(value + 2)
    return first, second
"""

HELPER_IF_PROVENANCE = """\
import pycircuit as ac

def choose(enabled: ac.u1, value: ac.u8) -> ac.u8:
    if enabled:
        result = value + 1
    else:
        result = value + 2
    return result

@ac.module
def Top(first: ac.u1, second: ac.u1, value: ac.u8) -> tuple[ac.u8, ac.u8]:
    left = choose(first, value)
    right = choose(second, value)
    return left, right
"""

SHARED_PROJECTION_PROVENANCE = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u8
    right: ac.u8

@ac.module
def Top(pair: Pair) -> tuple[ac.u8, ac.u8]:
    @ac.rule
    def first() -> ac.u8:
        return pair.left

    @ac.rule
    def second() -> ac.u8:
        return pair.left

    return first, second
"""

CHECK_AND_CONTROL = """\
import pycircuit as ac

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    @ac.rule(guard=lambda: value < 200)
    def inspect() -> None:
        ac.report("value", value)
        assert value < 100, "range"
    return value
"""

PHYSICAL_GUARD = """\
import pycircuit as ac

@ac.struct
class Word:
    value: ac.u8

@ac.module
def Cell() -> Word:
    state: ac.u8 = 0

    @ac.method
    def write(next_value: ac.u8) -> None:
        state = next_value

    return Word(value=state)

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> Word:
    cell = Cell()

    @ac.rule(guard=lambda: value < 200)
    def update() -> None:
        cell.write(value)

    return cell
"""

METHOD_OBSERVATION = """\
import pycircuit as ac

@ac.module
def Cell() -> ac.u8:
    state: ac.u8 = 0

    @ac.method
    def write(v: ac.u8) -> None:
        ac.report("method", v)
        state = v

    return state

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    cell = Cell()

    @ac.rule(guard=lambda: enable)
    def go() -> None:
        cell.write(value)

    return cell
"""

CROSS_UNIT_CELL = """\
import pycircuit as ac

@ac.module
def Cell() -> ac.u8:
    state: ac.u8 = 0

    @ac.method
    def write(v: ac.u8) -> None:
        state = v

    @ac.method
    def read() -> ac.u8:
        return state

    return state
"""

CROSS_UNIT_TOP = """\
import pycircuit as ac
from alpha.cell import Cell

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    cell = Cell()

    @ac.rule(guard=lambda: enable)
    def go() -> None:
        cell.write(value)
        ac.log("info", "v", cell.read())

    return cell
"""

MULTI_SOURCE_OBSERVATION_CELL = """\
import pycircuit as ac

@ac.module
def Cell(value: ac.u8) -> ac.u8:
    @ac.rule
    def inspect() -> None:
        ac.report("imported", value)
    return value
"""

MULTI_SOURCE_OBSERVATION_TOP = """\
import pycircuit as ac
from debug_multi.cell import Cell

@ac.module
def Top(value: ac.u8) -> ac.u8:
    return Cell(value)
"""

PLAIN_OBSERVATION_TOP = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    @ac.rule
    def go() -> None:
        ac.report("v", value)
    return value
"""

BARE_TOP = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    return value
"""

NEUTRAL_TOP = """\
import pycircuit as ac

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule(guard=lambda: value < 200)
    def go() -> None:
        state = (value * 3) ^ 1
    return state
"""

JOIN_TOP = """\
import pycircuit as ac

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule(guard=lambda: value < 200)
    def go() -> None:
        state = (value * 3) ^ 1
        ac.report("v", value)
    return state
"""

CLOCKED_TOP = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u8
    right: ac.u8

@ac.module
def Cell(value: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.method
    def update(next_value: ac.u8) -> None:
        state = next_value ^ 1
    return state

@ac.module
def Top(enable: ac.u1, value: ac.u8) -> ac.u8:
    cell = Cell(value)
    pair: Pair = Pair(left=0, right=0)

    @ac.rule(guard=lambda: enable)
    def update() -> None:
        cell.update(value)
        pair.left = cell
        pair.right = value
        assert value < 200, "range"
    return pair.left
"""

LOCAL_METHOD_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.method
    def update(next_value: ac.u8) -> None:
        state = next_value ^ 3

    @ac.rule
    def run() -> None:
        update(value)
    return state
"""

NON_SAMPLED_RULE_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule
    def update() -> None:
        state = value ^ 5
    return state
"""

CHILD_COMPOSITE_PROVENANCE = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u8
    right: ac.u8

@ac.module
def Cell(first: ac.u8, second: ac.u8) -> Pair:
    @ac.rule(guard=lambda: first < 200)
    def left() -> ac.u8:
        return first

    @ac.rule(guard=lambda: second < 200)
    def right() -> ac.u8:
        return second

    return Pair(left=left, right=right)

@ac.module
def Top(first: ac.u8, second: ac.u8) -> Pair:
    cell = Cell(first, second)
    return cell
"""

FLATTENED_INPUT_PROVENANCE = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u8
    right: ac.u8

@ac.module
def Producer(left: ac.u8, right: ac.u8) -> Pair:
    @ac.rule(guard=lambda: left < 200)
    def produce_left() -> ac.u8:
        return left

    @ac.rule(guard=lambda: right < 200)
    def produce_right() -> ac.u8:
        return right
    return Pair(left=produce_left, right=produce_right)

@ac.module
def PureCell(value: Pair) -> ac.u8:
    return value.left + value.right

@ac.module
def ClockedCell(value: Pair) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule
    def update() -> None:
        state = value.left + value.right
    return state

@ac.module
def Top(left: ac.u8, right: ac.u8) -> ac.u8:
    value = Producer(left, right)
    return PureCell(value) + ClockedCell(value)
"""

AVAILABILITY_SELECT_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(select: ac.u1, first: ac.u8, second: ac.u8) -> ac.u8:
    @ac.rule(guard=lambda: first < 200)
    def left() -> ac.u8:
        return first

    @ac.rule(guard=lambda: second < 200)
    def right() -> ac.u8:
        return second

    return left if select else right
"""

PURE_AVAILABILITY_SELECT_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Producer(value: ac.u8) -> ac.u8:
    @ac.rule(guard=lambda: value < 200)
    def produce() -> ac.u8:
        return value
    return produce

@ac.module
def Top(select: ac.u1, first: ac.u8, second: ac.u8) -> ac.u8:
    left = Producer(first)
    right = Producer(second)
    return left if select else right
"""

SINGLE_FIFO_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(value: ac.u8) -> ac.u8:
    tokens = ac.queue[ac.u8](depth=1, latency=1)

    @ac.rule
    def produce() -> None:
        tokens.push(value)
    return value
"""

SHARED_CONTROL_PREDICATE = """\
import pycircuit as ac

@ac.module
def Top(enable: ac.u1) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule
    def update() -> None:
        if enable:
            state = 1
        if enable:
            state = 2
    return state
"""

CLOCKED_LOOP_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(stop: ac.u2) -> ac.u8:
    state: ac.u8 = 0

    @ac.rule
    def update() -> None:
        for index in range(0):
            state = state + 1
        else:
            state = state + 1
        for index in range(3):
            if index == stop:
                break
            state = state + 1
    return state
"""

REUSED_METHOD_EFFECT_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(first: ac.u8, second: ac.u8) -> ac.u8:
    state: ac.u8 = 0

    @ac.method
    def observe(value: ac.u8) -> None:
        ac.log("info", "value", value)

    @ac.rule
    def later() -> None:
        observe(second)

    @ac.rule
    def earlier() -> None:
        observe(first)
        state = first
    return state
"""

RESOURCE_CALL_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(select: ac.u1, first: ac.u8, second: ac.u8) -> ac.u8:
    tokens = ac.queue[ac.u8](depth=1, latency=1)
    memory = ac.sync_mem[ac.u8](depth=4)

    @ac.rule
    def access() -> None:
        if select:
            tokens.push(first)
            memory.request(1)
            memory.write(1, first)
        else:
            tokens.push(second)
            memory.request(2)
            memory.write(2, second)
    return first
"""

INDEXED_WRITE_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(index: ac.u1, value: ac.u8) -> ac.u8:
    entries: ac.table[2, ac.u8] = (0, 0)

    @ac.rule
    def update() -> None:
        entries[index] = value
    return entries[0]
"""

SHARED_STATE_PROVENANCE = """\
import pycircuit as ac

@ac.struct
class Pair:
    left: ac.u8
    right: ac.u8

@ac.module
def Top(left: ac.u8, right: ac.u8) -> Pair:
    pair: Pair = Pair(left=0, right=0)

    @ac.rule
    def update_left() -> None:
        pair.left = left

    @ac.rule
    def update_right() -> None:
        pair.right = right
    return pair
"""

RAW_FIFO_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(send: ac.u1, take: ac.u1, value: ac.u8) -> ac.u8:
    @ac.rule(guard=lambda: send)
    def produce() -> tuple[ac.u1, ac.u8]:
        return 1, value

    @ac.rule(guard=lambda: take)
    def consume() -> ac.u1:
        return 1

    valid, data = produce
    ready = consume
    accepted, available, head = ac.queue[ac.u8](valid, data, ready, depth=1)
    return head
"""

RAW_MEMORY_PROVENANCE = """\
import pycircuit as ac

@ac.module
def Top(ren: ac.u1, address: ac.u2, write: ac.u1,
        value: ac.u8, strobe: ac.u1) -> ac.u8:
    memory = ac.sync_mem[ac.u8](
        ren, address, write, address, value, strobe, depth=4
    )
    return memory
"""

PURE_TOP = """\
import pycircuit as ac

def add(value: ac.u8, amount: ac.u8) -> ac.u8:
    return value + amount

@ac.module
def Cell(value: ac.u8) -> ac.u8:
    total = value
    for index in range(3):
        total = add(total, index)
    return total

@ac.module
def Top(value: ac.u8) -> ac.u8:
    return Cell(value)
"""

PARAMETERIZED_OBSERVATION = """\
import pycircuit as ac

@ac.module
def Generic(value: ac.bits[W], *, W: int = 5) -> ac.bits[W]:
    @ac.rule
    def go() -> None:
        ac.report("v", value | 1)
    return value
"""

GFSIM_FAILURE = """\
import pycircuit as ac

@ac.system
def FailingSystem():
    value: ac.u8 = 0

    @ac.rule
    def advance() -> None:
        assert value < 1, "single source runtime failure"
        value = value + 1
"""

GFSIM_FAILURE_CELL = """\
import pycircuit as ac

@ac.module
def Cell() -> ac.u8:
    value: ac.u8 = 0

    @ac.rule
    def advance() -> None:
        assert value < 1, "imported runtime failure"
        value = value + 1

    return value
"""

GFSIM_FAILURE_TOP = """\
import pycircuit as ac
from debug_gfsim_multi.cell import Cell

@ac.system
def FailingSystem():
    cell = Cell()

    @ac.rule
    def observe() -> None:
        ac.log("info", "value", cell)
"""

GFSIM_SAMPLED_CLOCK_FAILURE = """\
import pycircuit as ac

@ac.system(samples=((0, 0),))
def FailingSystem():
    @ac.rule(guard=lambda: ac.four_state('1'))
    def advance() -> None:
        ac.log("info", "sampled")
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


def _native(
    environment: dict[str, str], *arguments: str
) -> subprocess.CompletedProcess[str]:
    """Run the native linker directly, bypassing the Python driver."""

    return subprocess.run(
        [environment["PYCIRCUIT_LINKER"], *map(str, arguments)],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )


def _source(root: Path, name: str, text: str) -> Path:
    source = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    path = source / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    return path


def _compile(
    environment: dict[str, str],
    source_root: Path,
    path: Path,
    *,
    prefix: str,
    units: tuple[Path, ...] = (),
    debug: bool = True,
) -> Path:
    output = source_root.parent / "units" / path.stem
    output.parent.mkdir(parents=True, exist_ok=True)
    arguments = [
        "compile",
        "-c",
        path,
        "--source-root",
        source_root,
        "--package-prefix",
        prefix,
    ]
    for unit in units:
        arguments += ["-I", unit]
    arguments += ["-o", output]
    if debug:
        arguments.append("--emit-debug-info")
    _cli(environment, *arguments)
    return output


def _link_gfir(
    environment: dict[str, str],
    units: Path | tuple[Path, ...],
    top: str,
    *,
    debug: bool = True,
    parameters: Path | None = None,
    name: str = "gfir",
) -> Path:
    units = units if isinstance(units, tuple) else (units,)
    output = units[0].parent.parent / name
    arguments = ["link", "--target", "gfir", *units, "--top", top, "-o", output]
    if parameters is not None:
        arguments += ["--parameters", parameters]
    if debug:
        arguments.append("--emit-debug-info")
    _cli(environment, *arguments)
    return output


def _refine(
    environment: dict[str, str],
    gfir: Path,
    *,
    carry: bool = False,
    name: str = "final.ac",
) -> Path:
    final = gfir.parent / name
    arguments = ["link", "--from-gfir", gfir, "--target", "final", "-o", final]
    if carry:
        arguments.append("--carry-debug-identities")
    _cli(environment, *arguments)
    return final


def _emit(
    environment: dict[str, str],
    final: Path,
    target: str = "cpp",
    *,
    mode: str = "managed",
    debug: bool = True,
    name: str | None = None,
) -> Path:
    if name is None:
        name = target if mode == "managed" else f"{target}-{mode}"
    output = final.parent / name
    arguments = ["emit", final, "--target", target]
    if target == "verilog":
        arguments += ["--rtl-mode", mode]
    arguments += ["-o", output]
    if debug:
        arguments.append("--emit-debug-info")
    _cli(environment, *arguments)
    return output


def _site(source: str, expression: str) -> tuple[int, int]:
    offset = source.index(expression)
    line_start = source.rfind("\n", 0, offset)
    return source.count("\n", 0, offset) + 1, offset - line_start


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


# The sidecar abbreviates every repeated record key and carries a legend that
# maps each abbreviation back to its documented name. Assertions below read the
# documented schema, so they expand a loaded document through this table;
# _assert_document checks the wire form and the legend on every document.
_FIELD_NAMES = {
    "an": "anchor",
    "ao": "acir_origins",
    "asr": "authored_site_ref",
    "i": "operation_id",
    "id": "authored_site_id",
    "k": "record_kind",
    "ld": "location_dict",
    "ml": "mlir_location",
    "oc": "occurrence",
    "op": "operation",
    "org": "origin",
    "s": "source",
    "tg": "target",
}


def _expand(value: object) -> object:
    """Restore documented field names; the legend object is left untouched."""

    if isinstance(value, dict):
        expanded = {}
        for key, item in value.items():
            # The legend maps an abbreviation to its documented name; expanding
            # its keys again would rewrite the legend itself.
            expanded[_FIELD_NAMES.get(key, key) if key != "keys" else key] = (
                item if key == "keys" else _expand(item)
            )
        return expanded
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


_FIELD_ABBRS = {name: short for short, name in _FIELD_NAMES.items()}


def _compact(value: object) -> object:
    """Inverse of :func:`_expand`, for a document that is written back."""

    if isinstance(value, dict):
        compacted = {}
        for key, item in value.items():
            compacted[_FIELD_ABBRS.get(key, key) if key != "keys" else key] = (
                item if key == "keys" else _compact(item)
            )
        return compacted
    if isinstance(value, list):
        return [_compact(item) for item in value]
    return value


def _write_canonical(path: Path, document: object) -> None:
    path.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _rebind_gfir_debug(gfir: Path) -> None:
    """Rewrite the GFIR manifest digest so only the payload itself is invalid."""

    manifest = _load(gfir / "gfir.json")
    manifest["debug"]["sha256"] = hashlib.sha256(
        (gfir / "debug.json").read_bytes()
    ).hexdigest()
    (gfir / "gfir.json").write_text(
        json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8"
    )


def _assert_debug_receipt(output: Path, target: str) -> None:
    receipt = _load(output / "generated.json")
    assert receipt["target"] == target
    debug_rows = [row for row in receipt["files"] if row["role"] == "debug"]
    assert debug_rows == [{"path": "debug.json", "role": "debug"}]
    assert all("debug.json" not in group["files"] for group in receipt["source_groups"])
    # The receipt binds the debug payload to its bytes, like the GFIR manifest.
    assert receipt["debug"] == {
        "path": "debug.json",
        "sha256": hashlib.sha256((output / "debug.json").read_bytes()).hexdigest(),
    }


def _assert_document(path: Path, stage: str) -> dict[str, object]:
    raw = path.read_bytes()
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")
    wire = json.loads(raw)
    # The physical document abbreviates its keys and explains itself inline.
    assert wire["keys"] == _FIELD_NAMES
    document = _expand(wire)
    assert isinstance(document, dict)
    assert document["kind"] == "pycircuit-debug-info"
    assert document["stage"] == stage
    operations = [
        row for row in document["records"] if row["record_kind"] == "operation"
    ]
    assert [row["operation_id"] for row in operations] == list(range(len(operations)))
    return document


def _origin_sets(
    document: dict[str, object], operation: str
) -> set[frozenset[tuple[int, int]]]:
    return {
        frozenset(
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        )
        for row in document["records"]
        if row["record_kind"] == "operation"
        and row["operation"] == operation
        and row.get("acir_origins")
    }


def _tree_digest(root: Path) -> tuple[str, set[str]]:
    digest = hashlib.sha256()
    names: set[str] = set()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        names.add(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest(), names


def _multi_source_observation_final(
    environment: dict[str, str], root: Path
) -> tuple[Path, Path]:
    cell_path = _source(root, "cell", MULTI_SOURCE_OBSERVATION_CELL)
    top_path = _source(root, "top", MULTI_SOURCE_OBSERVATION_TOP)
    cell = _compile(environment, cell_path.parent, cell_path, prefix="debug_multi")
    top = _compile(
        environment,
        top_path.parent,
        top_path,
        prefix="debug_multi",
        units=(cell,),
    )
    gfir = _link_gfir(environment, (cell, top), "debug_multi.top.Top")
    debug = _assert_document(gfir / "debug.json", "gfir")
    assert debug["sources"] == [
        {"package": "debug_multi", "path": "cell.py"},
        {"package": "debug_multi", "path": "top.py"},
    ]
    return _refine(environment, gfir), gfir


def _assert_static_expr_locations(document: dict[str, object]) -> None:
    records = [
        row for row in document["records"] if row["record_kind"] == "static_expr"
    ]
    operations = {
        row["operation_id"]: row["operation"]
        for row in document["records"]
        if row["record_kind"] == "operation"
    }
    assert [
        (
            operations[row["operation_id"]],
            row["target"],
            row["location_dict"]["line"],
            row["location_dict"]["column"],
        )
        for row in records
    ] == [
        ("ac.bits.extract", [{"kind": "property", "name": "low"}], 7, 38),
        ("ac.bits.extract", [{"kind": "property", "name": "low"}], 9, 24),
    ]


def _assert_compile_is_opt_in(
    environment: dict[str, str], root: Path, *, prefix: str
) -> None:
    types_source = _source(root, "types", TYPES)
    top_source = _source(root, "top", TOP)
    types = _compile(
        environment, types_source.parent, types_source, prefix=prefix, debug=False
    )
    top = _compile(
        environment,
        top_source.parent,
        top_source,
        prefix=prefix,
        units=(types,),
        debug=False,
    )
    for unit in (types, top):
        assert "debug" not in _load(unit / "unit.json")["files"]
        assert not list(unit.glob("*.debug.json"))


def _assert_gfir_package_binding(
    environment: dict[str, str],
    tmp_path: Path,
    gfir: Path,
    document: dict[str, object],
) -> None:
    # Every tamper below runs on a copy; the caller keeps the verified package.
    package = tmp_path / "binding-gfir"
    shutil.copytree(gfir, package)

    # A malformed package binding is rejected by native verification even
    # though no execution analysis is requested.
    design = package / "design.gfir.mlir"
    malformed = tmp_path / "malformed-digest.gfir.mlir"
    malformed.write_text(
        re.sub(
            r'ac\.debug_sha256 = "[0-9a-f]{64}"',
            'ac.debug_sha256 = "NOT-A-SHA256"',
            design.read_text(encoding="utf-8"),
            count=1,
        ),
        encoding="utf-8",
    )
    native = _native(environment, "--verify-only", "--design", malformed)
    assert native.returncode == 1
    assert "ac.debug_sha256 must be a SHA-256 string" in native.stderr

    # Provenance remains sidecar-only, but the package digest binds all of its
    # canonical bytes, including fields that cannot be reconstructed on reload.
    tampered = copy.deepcopy(document)
    operation = next(
        row
        for row in tampered["records"]
        if row["record_kind"] == "operation" and row["acir_origins"]
    )
    operation["acir_origins"] = []
    _write_canonical(package / "debug.json", _compact(tampered))
    _rebind_gfir_debug(package)
    rejected = _rejected(environment, "link", "--from-gfir", package, "--verify-only")
    assert "GFIR debug digest does not match its package" in rejected.stderr
    (package / "debug.json").write_bytes((gfir / "debug.json").read_bytes())
    (package / "gfir.json").write_bytes((gfir / "gfir.json").read_bytes())

    # Substituting another design's whole sidecar under a matching digest still
    # fails: the payload must describe this package, not merely be well-formed.
    other_path = _source(tmp_path / "other", "other", REPEATED_BINARY)
    other_unit = _compile(
        environment, other_path.parent, other_path, prefix="debug_other"
    )
    other = _link_gfir(environment, other_unit, "debug_other.other.Top")
    (package / "debug.json").write_bytes((other / "debug.json").read_bytes())
    _rebind_gfir_debug(package)
    rejected = _rejected(environment, "link", "--from-gfir", package, "--verify-only")
    assert "GFIR debug" in rejected.stderr


def _force_cpp_failure(output: Path, header: Path, replacement: str) -> None:
    marker = "native observation width must be resolved at emission"
    generated = header.read_text(encoding="utf-8")
    assertion = (
        "static_assert(gfsim::hardware_traits<gfsim::Bits<8>>::width == 8, "
        f'"{marker}");'
    )
    assert assertion in generated
    generated = generated.replace(assertion, replacement)
    assert replacement in generated
    header.write_text(generated, encoding="utf-8")


def _cpp_syntax_diagnostic(output: Path, header: Path, root: Path) -> str:
    compiler = shutil.which("c++")
    assert compiler is not None
    translation_unit = root / "compile.cpp"
    translation_unit.write_text(
        f'#include "{header.relative_to(output).as_posix()}"\n', encoding="utf-8"
    )
    completed = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-fsyntax-only",
            "-I",
            str(output),
            "-I",
            str(ROOT / "include"),
            str(translation_unit),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode != 0
    return completed.stdout + completed.stderr


def _run_failing_gfsim(
    output: Path,
    root: Path,
    *,
    expected_code: str = "source_check_failed",
) -> dict[str, object]:
    """Build and run the generated public gfsim runner through a real failure."""

    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    if cmake is None or ninja is None:
        pytest.skip("CMake and Ninja are required for the gfsim runtime test")
    install = Path(
        os.environ.get(
            "PYCIRCUIT_COMPILER_INSTALL",
            ROOT / ".pycircuit_out" / "toolchain" / "install",
        )
    )
    package = install / "share" / "pycircuit" / "cmake"
    if not (package / "pycircuitConfig.cmake").is_file():
        pytest.skip("an installed pycircuit runtime is required for the gfsim test")

    build = root / "gfsim-build"
    configured = subprocess.run(
        [
            cmake,
            "-S",
            str(output),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-Dpycircuit_DIR={package}",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert configured.returncode == 0, configured.stdout + configured.stderr
    built = subprocess.run(
        [
            cmake,
            "--build",
            str(build),
            "--target",
            "pycircuit_sim",
            "--parallel",
            "2",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=900,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    runner = build / "bin" / (
        "pycircuit_sim.exe" if os.name == "nt" else "pycircuit_sim"
    )
    assert runner.is_file()
    completed = subprocess.run(
        [str(runner), "--cycles", "3"],
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode != 0, completed.stdout + completed.stderr
    records = [
        json.loads(line)
        for line in completed.stdout.splitlines()
        if line.startswith("{")
    ]
    terminal = [row for row in records if row.get("kind") == "result"]
    assert len(terminal) == 1, completed.stdout + completed.stderr
    assert terminal[0]["status"] == "FAILED"
    error = terminal[0]["error"]
    assert error["code"] == expected_code
    return error


def _run_sampled_clock_failure(output: Path, root: Path) -> dict[str, object]:
    """Drive an unknown sampled clock through the generated check validator."""

    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    if cmake is None or ninja is None:
        pytest.skip("CMake and Ninja are required for the gfsim runtime test")
    install = Path(
        os.environ.get(
            "PYCIRCUIT_COMPILER_INSTALL",
            ROOT / ".pycircuit_out" / "toolchain" / "install",
        )
    )
    package = install / "share" / "pycircuit" / "cmake"
    if not (package / "pycircuitConfig.cmake").is_file():
        pytest.skip("an installed pycircuit runtime is required for the gfsim test")

    probe = output / "sampled_clock_failure.cpp"
    probe.write_text(
        r'''#include "pycircuit_support.hpp"
#define private public
#include "pycircuit_system.hpp"
#undef private
#include <iostream>

class SampledModule final : public gfsim::SimModule {
public:
  explicit SampledModule(pyc_root &root)
      : gfsim::SimModule("sampled"), root_(root) {}
  void Work() override {
    root_.pyc_implementation->pyc_7079635f636c6b.element(0) =
        gfsim::wire<gfsim::Bits<1>>::unknown();
    root_.pyc_implementation->pyc_7079635f727374.element(0) =
        gfsim::wire<gfsim::Bits<1>>::known(gfsim::Bits<1>{0});
    root_.pyc_implementation->Work();
  }
  void Xfer() noexcept override { root_.pyc_implementation->Xfer(); }
  void DiscardNext() noexcept override {
    root_.pyc_implementation->DiscardNext();
  }
  void Reset() noexcept override { root_.pyc_implementation->Reset(); }
  bool HasWork() const noexcept override { return true; }
private:
  pyc_root &root_;
};

class CheckedSystem final : public gfsim::SimSystem {
public:
  explicit CheckedSystem(pyc_root &root) : root_(root) {}
private:
  bool Precheck() noexcept override {
    failure_ = {};
    return root_.pyc_validate_checks(failure_);
  }
  gfsim::SimFailureInfo
  DescribeFailure(gfsim::SimFailurePhase phase) const noexcept override {
    if (phase == gfsim::SimFailurePhase::Check && !failure_.code.empty())
      return failure_;
    return gfsim::SimSystem::DescribeFailure(phase);
  }
  pyc_root &root_;
  gfsim::SimFailureInfo failure_{};
};

int main() {
  pyc_root root("root");
  SampledModule module(root);
  CheckedSystem system(root);
  if (!system.AddModule(module)) return 2;
  system.Build();
  system.Reset();
  if (system.Step() != gfsim::SimStepResult::Failed) return 3;
  const auto failure = system.failureInfo();
  std::cout << failure.code << '\n' << failure.message << '\n'
            << failure.sourceJson << '\n' << failure.checkIdJson << '\n';
}
''',
        encoding="utf-8",
    )
    cmake_file = output / "CMakeLists.txt"
    cmake_file.write_text(
        cmake_file.read_text(encoding="utf-8")
        + "\nadd_executable(sampled_clock_failure sampled_clock_failure.cpp)\n"
        + "target_compile_features(sampled_clock_failure PRIVATE cxx_std_20)\n"
        + "target_link_libraries(sampled_clock_failure PRIVATE pycircuit_modules)\n",
        encoding="utf-8",
    )
    build = root / "sampled-clock-build"
    configured = subprocess.run(
        [
            cmake,
            "-S",
            str(output),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-Dpycircuit_DIR={package}",
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert configured.returncode == 0, configured.stdout + configured.stderr
    built = subprocess.run(
        [cmake, "--build", str(build), "--target", "sampled_clock_failure"],
        text=True,
        capture_output=True,
        check=False,
        timeout=900,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    executable = build / (
        "sampled_clock_failure.exe" if os.name == "nt" else "sampled_clock_failure"
    )
    completed = subprocess.run(
        [str(executable)],
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    code, message, source, check_id = completed.stdout.splitlines()
    return {
        "code": code,
        "message": message,
        "source": json.loads(source),
        "check_id": json.loads(check_id),
    }


def test_acir_debug_documents_are_per_unit_and_debug_is_opt_in(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types_source = _source(tmp_path, "types", TYPES)
    top_source = _source(tmp_path, "top", TOP)
    types = _compile(environment, types_source.parent, types_source, prefix="debug_e2e")
    top = _compile(
        environment,
        top_source.parent,
        top_source,
        prefix="debug_e2e",
        units=(types,),
    )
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

    static_source = _source(tmp_path, "static_parameters", STATIC_PARAMETERS)
    static_unit = _compile(
        environment, static_source.parent, static_source, prefix="debug_e2e"
    )
    _assert_static_expr_locations(
        _assert_document(static_unit / "static_parameters.acir.debug.json", "acir")
    )

    # Debug collection must not change the identity extracts of the body.
    counts = []
    for layout, debug in (("plain", False), ("debug", True)):
        path = _source(tmp_path / layout, "parameters", STATIC_PARAMETERS)
        unit = _compile(
            environment,
            path.parent,
            path,
            prefix="debug_extracts",
            debug=debug,
        )
        counts.append(
            (unit / "parameters.acir")
            .read_text(encoding="utf-8")
            .count("ac.bits.extract")
        )
    assert counts[0] == counts[1]

    # Compilation itself stays opt-in.
    _assert_compile_is_opt_in(environment, tmp_path / "optin", prefix="debug_e2e")

    # Debug identities are private to the body: they never enter an interface
    # and they never change its contract.
    interface_root = tmp_path / "privacy"
    interface_types = _source(interface_root, "types", INTERFACE_TYPES)
    consumer_source = _source(interface_root, "consumer", INTERFACE_CONSUMER)
    types = _compile(
        environment, interface_types.parent, interface_types, prefix="debug_interface"
    )
    consumer = _compile(
        environment,
        consumer_source.parent,
        consumer_source,
        prefix="debug_interface",
        units=(types,),
    )
    for interface in (
        types / "types.interface.acir",
        consumer / "consumer.interface.acir",
    ):
        text = interface.read_text(encoding="utf-8")
        assert "ac.debug_operation_id" not in text
        assert "ac.debug_sha256" not in text

    def declaration_id(path: Path) -> int:
        line = next(
            row
            for row in path.read_text(encoding="utf-8").splitlines()
            if 'ac.struct "debug_interface.types.Second"' in row
        )
        match = re.search(r"ac\.debug_operation_id = (\d+) : i64", line)
        assert match
        return int(match.group(1))

    assert declaration_id(types / "types.acir") != declaration_id(
        consumer / "consumer.acir"
    )
    for emit_debug in (False, True):
        _link_gfir(
            environment,
            (types, consumer),
            "debug_interface.consumer.Top",
            debug=emit_debug,
            name="gfir-debug" if emit_debug else "gfir",
        )


def test_gfir_debug_document_joins_origins_and_binds_its_package(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types_source = _source(tmp_path, "types", TYPES)
    top_source = _source(tmp_path, "top", TOP)
    types = _compile(environment, types_source.parent, types_source, prefix="debug_e2e")
    top = _compile(
        environment,
        top_source.parent,
        top_source,
        prefix="debug_e2e",
        units=(types,),
    )
    gfir = _link_gfir(environment, (types, top), "debug_e2e.top.Top")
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

    # Linker artifact coordinates are never published as authored locations.
    assert not any(
        "body.acir" in row.get("mlir_location", "") for row in gfir_operations
    )

    # The sidecar must describe this package and carry a matching digest.
    _assert_gfir_package_binding(environment, tmp_path, gfir, gfir_debug)

    # The refined final keeps the package's source inventory for both units and
    # never re-introduces ACIR-only record kinds.
    final = _refine(environment, gfir)
    hwir = _assert_document(_emit(environment, final, "cpp") / "debug.json", "hwir")
    assert hwir["sources"] == gfir_debug["sources"]
    assert not any(row["record_kind"] == "static_expr" for row in hwir["records"])

    # Each authored observation site is referenced by the effect it produced.
    multiple_path = _source(tmp_path / "multiple", "multiple", MULTIPLE_OBSERVATIONS)
    multiple_unit = _compile(
        environment, multiple_path.parent, multiple_path, prefix="debug_multiple"
    )
    multiple = _link_gfir(environment, multiple_unit, "debug_multiple.multiple.Top")
    debug = _assert_document(multiple / "debug.json", "gfir")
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


def test_final_emission_shares_one_debug_payload_across_targets_and_modes(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    source_text = PHYSICAL_GUARD
    path = _source(tmp_path, "physical_guard", source_text)
    unit = _compile(environment, path.parent, path, prefix="debug_physical")
    gfir = _link_gfir(environment, unit, "debug_physical.physical_guard.Top")
    gfir_debug = _assert_document(gfir / "debug.json", "gfir")
    final = _refine(environment, gfir)
    outputs = {
        "cpp": _emit(environment, final, "cpp"),
        "verilog": _emit(environment, final, "verilog"),
        "physical": _emit(environment, final, "verilog", mode="physical"),
    }
    payloads = {}
    for name, output in outputs.items():
        target = "cpp" if name == "cpp" else "verilog"
        _assert_debug_receipt(output, target)
        payloads[name] = (output / "debug.json").read_bytes()
    # Debug collection is target and RTL-mode independent: the same final design
    # produces identical canonical bytes everywhere.
    assert len(set(payloads.values())) == 1
    hwir = _assert_document(outputs["cpp"] / "debug.json", "hwir")
    assert hwir["sources"] == gfir_debug["sources"]

    repeated = _emit(environment, final, "cpp", name="cpp-repeated")
    _assert_debug_receipt(repeated, "cpp")
    assert (repeated / "debug.json").read_bytes() == payloads["cpp"]

    debug = _assert_document(outputs["physical"] / "debug.json", "hwir")
    sites = {
        row["authored_site_id"]: row
        for row in debug["records"]
        if row["record_kind"] == "authored_site"
    }
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    controls = [
        row
        for row in operations
        if "authored_site_ref" in row
        and sites[row["authored_site_ref"]]["operation"] == "ac.control"
    ]
    # The guard's whole control chain carries the same authored reference.
    assert controls
    assert len({row["authored_site_ref"] for row in controls}) == 1
    control = controls[0]
    assert control["operation"].startswith("ac.bits.")
    guard_line, guard_column = _site(source_text, "lambda: value < 200")
    control_site = sites[control["authored_site_ref"]]
    assert (
        control_site["location_dict"]["line"],
        control_site["location_dict"]["column"],
    ) == (guard_line, guard_column)
    assert all("mlir_location" not in row for row in operations)

    # Physical fault metadata reports the authored guard location instead of an
    # artifact path.
    rtl = next(outputs["physical"].rglob("*.sv")).read_text(encoding="utf-8")
    assert "pyc_fault_meta_" in rtl
    assert "physical_guard.py" in rtl

    # Emission without --emit-debug-info publishes no debug payload at all.
    optin_source = _source(tmp_path / "optin", "physical_guard", source_text)
    optin_unit = _compile(
        environment,
        optin_source.parent,
        optin_source,
        prefix="debug_physical",
        debug=False,
    )
    final_plain = tmp_path / "optin" / "final.ac"
    _cli(
        environment,
        "link",
        optin_unit,
        "--top",
        "debug_physical.physical_guard.Top",
        "-o",
        final_plain,
    )
    for target in ("cpp", "verilog"):
        output = _emit(
            environment, final_plain, target, debug=False, name=f"{target}-plain"
        )
        receipt = _load(output / "generated.json")
        assert not (output / "debug.json").exists()
        assert all(row["role"] != "debug" for row in receipt["files"])


def test_verilog_instrumentation_failure_reports_the_authored_site(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    for label, observation in (
        ("log", 'ac.log("info", "event", value)'),
        ("report", 'ac.report("value", value)'),
    ):
        root = tmp_path / label
        source_text = OBSERVATION.format(observation=observation)
        path = _source(root, "observation", source_text)
        unit = _compile(environment, path.parent, path, prefix="debug_failure")
        acir_debug = _assert_document(unit / "observation.acir.debug.json", "acir")
        acir_observation_sites = [
            row
            for row in acir_debug["records"]
            if row["record_kind"] == "authored_site"
            and row["operation"] == "ac.observe"
        ]
        assert len(acir_observation_sites) == 1
        acir_authored_sites = [
            row
            for row in acir_debug["records"]
            if row["record_kind"] == "authored_site"
        ]
        assert [row["authored_site_id"] for row in acir_authored_sites] == list(
            range(len(acir_authored_sites))
        )
        line, column = _site(source_text, observation)
        acir_site = acir_observation_sites[0]
        assert acir_site["source"] == 0
        assert acir_site["location_dict"]["path"] == "observation.py"
        assert (
            acir_site["location_dict"]["line"],
            acir_site["location_dict"]["column"],
        ) == (line, column)
        assert all(
            "authored_site_ref" not in row
            for row in acir_debug["records"]
            if row["record_kind"] == "operation"
        )

        gfir = _link_gfir(environment, unit, "debug_failure.observation.Top")
        final = _refine(environment, gfir)
        assert '"ac.observe"' in final.read_text(encoding="utf-8")
        cpp = _emit(environment, final, "cpp")
        _assert_debug_receipt(cpp, "cpp")

        verilog = root / "verilog"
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
        assert f"observation.py:{line}:{column}: error:" in diagnostic
        assert 'loc("observation.py"' not in diagnostic
        assert "<stdin>" not in diagnostic
        assert not verilog.exists()

        debug = _assert_document(gfir / "debug.json", "gfir")
        observation_sites = [
            row
            for row in debug["records"]
            if row["record_kind"] == "authored_site"
            and row["operation"] == "ac.observe"
        ]
        assert len(observation_sites) == 1
        location = observation_sites[0]["location_dict"]
        assert observation_sites[0]["source"] == 0
        assert debug["sources"] == [
            {"package": "debug_failure", "path": "observation.py"}
        ]
        assert location["path"] == "observation.py"
        assert (location["line"], location["column"]) == (line, column)

    # A failure inside an imported unit still names the imported source, never
    # the importing unit or an artifact path.
    root = tmp_path / "multi"
    final, _ = _multi_source_observation_final(environment, root)
    rejected = _rejected(
        environment, "emit", final, "--target", "verilog", "-o", root / "verilog"
    )
    diagnostic = rejected.stdout + rejected.stderr
    line, column = _site(MULTI_SOURCE_OBSERVATION_CELL, 'ac.report("imported", value)')
    assert "hardware instrumentation emission is not implemented" in diagnostic
    assert f"cell.py:{line}:{column}: error:" in diagnostic
    assert "top.py:" not in diagnostic
    assert "design.gfir.mlir" not in diagnostic
    assert "body.acir" not in diagnostic
    assert "<stdin>" not in diagnostic


def test_generated_cpp_failure_reports_the_python_observation_site(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("a C++ compiler is required")
    observation = 'ac.report("value", value)'
    root = tmp_path / "single"
    source_text = OBSERVATION.format(observation=observation)
    path = _source(root, "cpp_compile_failure", source_text)
    unit = _compile(environment, path.parent, path, prefix="debug_cpp_compile_failure")
    gfir = _link_gfir(
        environment, unit, "debug_cpp_compile_failure.cpp_compile_failure.Top"
    )
    final = _refine(environment, gfir)
    output = _emit(environment, final, "cpp", debug=False)

    marker = "native observation width must be resolved at emission"
    headers = [
        candidate
        for candidate in output.rglob("*.hpp")
        if marker in candidate.read_text(encoding="utf-8")
    ]
    assert len(headers) == 1
    header = headers[0]
    generated = header.read_text(encoding="utf-8")
    assert generated.count(marker) == 1
    _force_cpp_failure(output, header, "forced_generated_cpp_failure;")

    diagnostic = _cpp_syntax_diagnostic(output, header, root)
    line, _ = _site(source_text, observation)
    assert "forced_generated_cpp_failure" in diagnostic
    assert f"cpp_compile_failure.py:{line}:" in diagnostic

    # Every generated #line restores the header's own coordinates.
    generated_lines = header.read_text(encoding="utf-8").splitlines()
    restores = []
    for physical_line, generated_line in enumerate(generated_lines, start=1):
        match = re.fullmatch(r'#line (\d+) "([^"]+\.hpp)"', generated_line)
        if match:
            restores.append((physical_line, int(match.group(1)), match.group(2)))
    assert restores
    assert all(restored == physical + 1 for physical, restored, _ in restores)
    expected_generated_path = header.relative_to(output).as_posix()
    assert all(path == expected_generated_path for _, _, path in restores)
    assert "<pycircuit-generated" not in header.read_text(encoding="utf-8")

    # The same contract holds when the observation lives in an imported unit.
    final, _ = _multi_source_observation_final(environment, tmp_path / "multi")
    output = _emit(environment, final, "cpp", debug=False)
    headers = [
        candidate
        for candidate in output.rglob("*.hpp")
        if marker in candidate.read_text(encoding="utf-8")
        and re.search(r'#line \d+ "cell\.py"', candidate.read_text(encoding="utf-8"))
    ]
    assert headers
    header = min(
        headers, key=lambda candidate: candidate.relative_to(output).as_posix()
    )
    _force_cpp_failure(output, header, "forced_multi_source_cpp_failure;")
    diagnostic = _cpp_syntax_diagnostic(output, header, tmp_path / "multi")
    line, _ = _site(MULTI_SOURCE_OBSERVATION_CELL, 'ac.report("imported", value)')
    assert "forced_multi_source_cpp_failure" in diagnostic
    assert f"cell.py:{line}:" in diagnostic
    assert "top.py:" not in diagnostic
    assert "design.gfir.mlir" not in diagnostic
    assert "body.acir" not in diagnostic


def test_gfsim_runtime_failure_reports_the_single_python_source(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    path = _source(tmp_path, "failing_system", GFSIM_FAILURE)
    unit = _compile(environment, path.parent, path, prefix="debug_gfsim")
    gfir = _link_gfir(environment, unit, "debug_gfsim.failing_system.FailingSystem")
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    error = _run_failing_gfsim(output, tmp_path)
    line, column = _site(
        GFSIM_FAILURE, 'assert value < 1, "single source runtime failure"'
    )
    assert error["message"] == "single source runtime failure"
    assert error["source"]["path"] == "failing_system.py"
    assert (error["source"]["line"], error["source"]["column"]) == (
        line,
        column,
    )
    serialized = json.dumps(error, sort_keys=True)
    assert "final.ac" not in serialized
    assert "body.acir" not in serialized
    assert "design.gfir.mlir" not in serialized
    assert "<stdin>" not in serialized


def test_gfsim_runtime_failure_reports_the_imported_python_source(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    cell_path = _source(tmp_path, "cell", GFSIM_FAILURE_CELL)
    top_path = _source(tmp_path, "top", GFSIM_FAILURE_TOP)
    cell = _compile(
        environment, cell_path.parent, cell_path, prefix="debug_gfsim_multi"
    )
    top = _compile(
        environment,
        top_path.parent,
        top_path,
        prefix="debug_gfsim_multi",
        units=(cell,),
    )
    gfir = _link_gfir(
        environment,
        (cell, top),
        "debug_gfsim_multi.top.FailingSystem",
    )
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    error = _run_failing_gfsim(output, tmp_path)
    line, column = _site(
        GFSIM_FAILURE_CELL, 'assert value < 1, "imported runtime failure"'
    )
    assert error["message"] == "imported runtime failure"
    assert error["source"]["path"] == "cell.py"
    assert (error["source"]["line"], error["source"]["column"]) == (
        line,
        column,
    )
    serialized = json.dumps(error, sort_keys=True)
    assert "top.py" not in serialized
    assert "final.ac" not in serialized
    assert "body.acir" not in serialized
    assert "design.gfir.mlir" not in serialized
    assert "<stdin>" not in serialized


def test_gfsim_sampled_clock_failure_reports_the_authored_python_source(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    path = _source(
        tmp_path,
        "sampled_clock_failure",
        GFSIM_SAMPLED_CLOCK_FAILURE,
    )
    unit = _compile(environment, path.parent, path, prefix="debug_gfsim_sampled")
    gfir = _link_gfir(
        environment,
        unit,
        "debug_gfsim_sampled.sampled_clock_failure.FailingSystem",
    )
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    error = _run_sampled_clock_failure(output, tmp_path)
    line, column = _site(
        GFSIM_SAMPLED_CLOCK_FAILURE,
        "system(samples=((0, 0),))",
    )
    assert error["code"] == "runtime_failure"
    assert error["message"] == "sampled clock is unknown"
    assert error["source"]["path"] == "sampled_clock_failure.py"
    assert (error["source"]["line"], error["source"]["column"]) == (
        line,
        column,
    )
    serialized = json.dumps(error, sort_keys=True)
    assert "final.ac" not in serialized
    assert "body.acir" not in serialized
    assert "design.gfir.mlir" not in serialized
    assert "<stdin>" not in serialized


def test_gfir_rewrite_paths_keep_acir_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # Loads, calls and guards rewritten by GFIR keep their ACIR origins.
    path = _source(tmp_path / "paths", "provenance_paths", GFIR_PROVENANCE_PATHS)
    unit = _compile(environment, path.parent, path, prefix="debug_provenance_paths")
    gfir = _link_gfir(environment, unit, "debug_provenance_paths.provenance_paths.Top")
    debug = _assert_document(gfir / "debug.json", "gfir")
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    for name in ("gfir.read", "gfir.call", "gfir.guard"):
        rows = [row for row in operations if row["operation"] == name]
        assert rows, name
        assert all(row["acir_origins"] for row in rows), rows
        for row in rows:
            keys = [
                (origin["source"], origin["operation_id"])
                for origin in row["acir_origins"]
            ]
            assert keys == sorted(set(keys))

    # Value updates and helper control flow are rewritten too, but the rewritten
    # operations still join back to the ACIR operations that authored them.
    path = _source(tmp_path / "rewrite", "rewrite_provenance", GFIR_REWRITE_PROVENANCE)
    unit = _compile(environment, path.parent, path, prefix="debug_rewrite_provenance")
    gfir = _link_gfir(
        environment, unit, "debug_rewrite_provenance.rewrite_provenance.Top"
    )
    acir = _assert_document(unit / "rewrite_provenance.acir.debug.json", "acir")
    debug = _assert_document(gfir / "debug.json", "gfir")
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    acir_operations = [
        row for row in acir["records"] if row["record_kind"] == "operation"
    ]
    expected = {
        "ac.source.table.set": {
            "ac.bits.compare",
            "ac.bits.select",
            "ac.yield",
        }
    }
    for source_operation, names in expected.items():
        identities = {
            row["operation_id"]
            for row in acir_operations
            if row["operation"] == source_operation
        }
        assert identities, source_operation
        rows = [
            row
            for row in operations
            if any(
                origin["source"] == 0 and origin["operation_id"] in identities
                for origin in row["acir_origins"]
            )
        ]
        assert names <= {row["operation"] for row in rows}, (
            source_operation,
            rows,
        )
        assert all(row["acir_origins"] for row in rows), (
            source_operation,
            rows,
        )


def test_gfir_helper_expansions_merge_definition_and_call_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # Nested helper expansions carry both the definition and the call origins.
    path = _source(tmp_path / "nested", "nested_helpers", NESTED_HELPER_PROVENANCE)
    unit = _compile(environment, path.parent, path, prefix="debug_nested_helpers")
    gfir = _link_gfir(environment, unit, "debug_nested_helpers.nested_helpers.Top")
    acir = _assert_document(unit / "nested_helpers.acir.debug.json", "acir")
    debug = _assert_document(gfir / "debug.json", "gfir")
    acir_operations = [
        row for row in acir["records"] if row["record_kind"] == "operation"
    ]

    def identities(operation: str, line: int) -> set[int]:
        return {
            row["operation_id"]
            for row in acir_operations
            if row["operation"] == operation
            and row.get("mlir_location", "").startswith(
                f'loc("nested_helpers.py":{line}:'
            )
        }

    lines = NESTED_HELPER_PROVENANCE.splitlines()
    inner_definition = identities(
        "ac.bits.binary", lines.index("    return value + 1") + 1
    )
    inner_call = identities("func.call", lines.index("    return inner(value) ^ 3") + 1)
    outer_calls = identities("func.call", lines.index("    first = outer(value)") + 1)
    outer_calls |= identities(
        "func.call", lines.index("    second = outer(value + 2)") + 1
    )
    assert len(inner_definition) == len(inner_call) == 1
    assert len(outer_calls) == 2

    expansions = []
    for row in debug["records"]:
        if row["record_kind"] != "operation":
            continue
        ids = {
            origin["operation_id"]
            for origin in row["acir_origins"]
            if origin["source"] == 0
        }
        if inner_definition <= ids and inner_call <= ids:
            expansions.append(ids)
    assert len(expansions) == 2
    assert {next(iter(ids & outer_calls)) for ids in expansions} == outer_calls
    assert all(
        [(origin["source"], origin["operation_id"]) for origin in row["acir_origins"]]
        == sorted(
            {
                (origin["source"], origin["operation_id"])
                for origin in row["acir_origins"]
            }
        )
        for row in debug["records"]
        if row["record_kind"] == "operation"
    )

    # Helper if-conversion and a shared projection merge every contributing
    # origin instead of keeping only one of them.
    cases = (
        ("helper_if", HELPER_IF_PROVENANCE, "debug_helper_if"),
        ("shared_projection", SHARED_PROJECTION_PROVENANCE, "debug_projection"),
    )
    documents = {}
    for stem, text, package in cases:
        path = _source(tmp_path / stem, stem, text)
        unit = _compile(environment, path.parent, path, prefix=package)
        gfir = _link_gfir(environment, unit, f"{package}.{stem}.Top")
        documents[stem] = (
            _assert_document(unit / f"{stem}.acir.debug.json", "acir"),
            _assert_document(gfir / "debug.json", "gfir"),
        )

    acir, gfir = documents["helper_if"]
    call_ids = {
        row["operation_id"]
        for row in acir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "func.call"
    }
    assert len(call_ids) == 2
    select_origin_sets = [
        {origin["operation_id"] for origin in row["acir_origins"]}
        for row in gfir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.bits.select"
    ]
    assert len(select_origin_sets) == 2
    assert {
        next(iter(origins & call_ids)) for origins in select_origin_sets
    } == call_ids

    acir, gfir = documents["shared_projection"]
    projection_ids = {
        row["operation_id"]
        for row in acir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.struct.get"
    }
    assert len(projection_ids) == 2
    merged = [
        row
        for row in gfir["records"]
        if row["record_kind"] == "operation"
        and row["operation"] == "ac.struct.get"
        and projection_ids <= {origin["operation_id"] for origin in row["acir_origins"]}
    ]
    assert len(merged) == 1


def test_specialization_retains_cloned_identity_and_authored_sites(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # Compile-time specializations share the authored identity of the generic.
    path = _source(tmp_path / "specializations", "specializations", SPECIALIZATIONS)
    unit = _compile(environment, path.parent, path, prefix="debug_specialization")
    gfir = _link_gfir(environment, unit, "debug_specialization.specializations.Top")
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

    # Cross-module observations of a specialization keep one authored site.
    path = _source(
        tmp_path / "observations",
        "specialized_observation",
        SPECIALIZED_OBSERVATION,
    )
    unit = _compile(
        environment, path.parent, path, prefix="debug_specialized_observation"
    )
    gfir = _link_gfir(
        environment, unit, "debug_specialized_observation.specialized_observation.Top"
    )
    debug = _assert_document(gfir / "debug.json", "gfir")
    sites = {
        row["authored_site_id"]: row
        for row in debug["records"]
        if row["record_kind"] == "authored_site"
    }
    effects = [
        row
        for row in debug["records"]
        if row["record_kind"] == "operation"
        and row["operation"] == "gfir.effect"
        and "authored_site_ref" in row
    ]
    assert len(effects) == 2
    assert len({row["authored_site_ref"] for row in effects}) == 1
    assert all(
        sites[row["authored_site_ref"]]["operation"] == "ac.observe" for row in effects
    )
    assert all(row["acir_origins"] for row in effects)

    # An explicit --parameters binding clones the same authored origins.
    root = tmp_path / "parameter"
    path = _source(root, "param", PARAMETERIZED_OBSERVATION)
    parameters = root / "parameters.json"
    parameters.write_text('[{"name": "W", "value": "8"}]\n', encoding="utf-8")
    unit = _compile(environment, path.parent, path, prefix="debug_param")
    gfir = _link_gfir(
        environment, unit, "debug_param.param.Generic", parameters=parameters
    )
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    # The root really specialized: the bound width replaces the default.
    text = final.read_text(encoding="utf-8")
    assert "!ac.bits<8>" in text
    assert "!ac.bits<5>" not in text

    gfir_debug = _assert_document(gfir / "debug.json", "gfir")
    assert gfir_debug["sources"] == [{"package": "debug_param", "path": "param.py"}]
    acir = _assert_document(unit / "param.acir.debug.json", "acir")
    acir_operations = {
        row["operation_id"]: row["operation"]
        for row in acir["records"]
        if row["record_kind"] == "operation"
    }
    debug = _assert_document(output / "debug.json", "hwir")
    hwir = [
        row
        for row in debug["records"]
        if row["record_kind"] == "operation" and row.get("acir_origins")
    ]
    assert hwir
    joined_binaries = []
    joined_constants = []
    for row in hwir:
        assert all(origin["source"] == 0 for origin in row["acir_origins"])
        joined = {
            acir_operations[origin["operation_id"]] for origin in row["acir_origins"]
        }
        if row["operation"] == "ac.bits.binary":
            joined_binaries.append(joined)
        if row["operation"] == "ac.bits.constant":
            joined_constants.append(joined)
    # Rule materialization also creates synthetic constants that correctly
    # and binaries that correctly carry only the enclosing Rule identity. The
    # authored operations themselves must still have HWIR clones joined to
    # their original ACIR identities.
    assert any("ac.bits.binary" in joined for joined in joined_binaries)
    assert any("ac.bits.constant" in joined for joined in joined_constants)


def test_link_rejects_tampered_acir_debug_payloads(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types_source = _source(tmp_path, "types", TYPES)
    top_source = _source(tmp_path, "top", TOP)
    types = _compile(environment, types_source.parent, types_source, prefix="debug_e2e")
    _compile(
        environment,
        top_source.parent,
        top_source,
        prefix="debug_e2e",
        units=(types,),
    )

    # A sidecar whose digest no longer matches its body is refused.
    document = _load(types / "types.acir.debug.json")
    operation = next(
        row for row in document["records"] if row["k"] == "operation"
    )
    operation["op"] = "ac.tampered"
    tampered = tmp_path / "tampered.json"
    _write_canonical(tampered, document)
    output = tmp_path / "rejected-gfir"
    completed = _native(
        environment,
        "--body",
        types / "types.acir",
        "--header",
        types / "types.interface.acir",
        "--debug",
        tampered,
        "--top",
        "debug_e2e.types.Word",
        "--output",
        output,
        "--emit-debug-info",
    )
    assert completed.returncode == 1
    assert "ACIR debug digest does not match its body" in completed.stderr
    assert not output.exists()

    # Reordering two same-named identities is a body/sidecar mismatch, even
    # though the set of identities is unchanged.
    path = _source(tmp_path / "reordered", "repeated", REPEATED_BINARY)
    unit = _compile(environment, path.parent, path, prefix="debug_reordered")
    body = unit / "repeated.acir"
    lines = body.read_text(encoding="utf-8").splitlines()
    binary_lines = [
        index for index, line in enumerate(lines) if "ac.bits.binary" in line
    ]
    assert len(binary_lines) >= 2
    identities = []
    for index in binary_lines[:2]:
        match = re.search(r"ac\.debug_operation_id = (\d+) : i64", lines[index])
        assert match
        identities.append(int(match.group(1)))
    assert identities[0] < identities[1]
    for index, identity in zip(binary_lines[:2], reversed(identities), strict=True):
        lines[index] = re.sub(
            r"ac\.debug_operation_id = \d+ : i64",
            f"ac.debug_operation_id = {identity} : i64",
            lines[index],
            count=1,
        )
    tampered = tmp_path / "reordered.acir"
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = tmp_path / "reordered-gfir"
    completed = _native(
        environment,
        "--body",
        tampered,
        "--header",
        unit / "repeated.interface.acir",
        "--debug",
        unit / "repeated.acir.debug.json",
        "--top",
        "debug_reordered.repeated.Top",
        "--output",
        output,
        "--emit-debug-info",
    )
    assert completed.returncode == 1
    assert "ACIR debug operations do not match their body" in completed.stderr
    assert not output.exists()


def test_verification_rejects_swapped_sidecars_and_dangling_sites(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    types_source = _source(tmp_path, "types", TYPES)
    top_source = _source(tmp_path, "top", TOP)
    types = _compile(environment, types_source.parent, types_source, prefix="debug_e2e")
    top = _compile(
        environment,
        top_source.parent,
        top_source,
        prefix="debug_e2e",
        units=(types,),
    )
    types_debug = types / "types.acir.debug.json"
    top_debug = top / "top.acir.debug.json"
    types_bytes, top_bytes = types_debug.read_bytes(), top_debug.read_bytes()
    types_debug.write_bytes(top_bytes)
    top_debug.write_bytes(types_bytes)

    managed = _run(
        environment,
        "link",
        "--target",
        "gfir",
        types,
        top,
        "--top",
        "debug_e2e.top.Top",
        "-o",
        tmp_path / "gfir",
    )
    assert managed.returncode == 1
    assert "debug" in managed.stderr.lower()

    native = _native(
        environment,
        "--verify-only",
        "--body",
        types / "types.acir",
        "--header",
        types / "types.interface.acir",
        "--debug",
        types_debug,
    )
    assert native.returncode == 1
    assert "debug" in native.stderr.lower()

    # Passing two sidecars is an argument error, not a silent last-wins.
    duplicate = _native(
        environment,
        "--verify-only",
        "--body",
        types / "types.acir",
        "--header",
        types / "types.interface.acir",
        "--debug",
        types_debug,
        "--debug",
        top_debug,
    )
    assert duplicate.returncode == 2

    # An explicit authored site that is absent from the final source table is
    # rejected instead of being published as a dangling reference.
    path = _source(
        tmp_path / "dangling",
        "observation",
        OBSERVATION.format(observation='ac.report("value", value)'),
    )
    unit = _compile(environment, path.parent, path, prefix="debug_unknown_site")
    body = unit / "observation.acir"
    lines = body.read_text(encoding="utf-8").splitlines()
    effect = next(
        index for index, line in enumerate(lines) if "ac.source.effect" in line
    )
    assert 'name = "body"' in lines[effect]
    lines[effect] = lines[effect].replace(
        '{kind = "field", name = "body"}',
        '{kind = "field", name = "missing"}',
        1,
    )
    tampered = tmp_path / "unknown-site.acir"
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = tmp_path / "dangling-gfir"
    completed = _native(
        environment,
        "--body",
        tampered,
        "--header",
        unit / "observation.interface.acir",
        "--debug",
        unit / "observation.acir.debug.json",
        "--top",
        "debug_unknown_site.observation.Top",
        "--output",
        output,
        "--emit-debug-info",
    )
    assert completed.returncode == 1
    assert (
        "authored source site is absent from the final source table" in completed.stderr
    )
    assert not output.exists()


def test_hwir_references_reach_their_authored_sites(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # Observations, checks and controls all resolve to authored rows.
    source_text = CHECK_AND_CONTROL
    path = _source(tmp_path / "check", "check_control", source_text)
    unit = _compile(environment, path.parent, path, prefix="debug_check_control")
    gfir = _link_gfir(environment, unit, "debug_check_control.check_control.Top")
    final = _refine(environment, gfir)
    output = _emit(environment, final, "cpp")

    debug = _assert_document(output / "debug.json", "hwir")
    sites = {
        row["authored_site_id"]: row
        for row in debug["records"]
        if row["record_kind"] == "authored_site"
    }
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    # The artifact's own coordinates are never an authored location.
    assert all("mlir_location" not in row for row in operations)

    observations = [row for row in operations if row["operation"] == "ac.observe"]
    assert len(observations) == 1
    observation = observations[0]
    observation_line, observation_column = _site(
        source_text, 'ac.report("value", value)'
    )
    assert observation["location_dict"]["path"] == "check_control.py"
    assert (
        observation["location_dict"]["line"],
        observation["location_dict"]["column"],
    ) == (observation_line, observation_column)
    assert "mlir_location" not in observation
    assert observation["source"] is None
    observation_site = sites[observation["authored_site_ref"]]
    assert observation_site["operation"] == "ac.observe"
    assert observation_site["source"] == 0
    assert observation_site["location_dict"] == observation["location_dict"]

    # The assert statement references its own authored check row.
    assertion_line, assertion_column = _site(source_text, "assert value < 100")
    assertions = [
        row
        for row in operations
        if row["operation"] == "ac.expect"
        and "authored_site_ref" in row
        and sites[row["authored_site_ref"]]["operation"] == "ac.expect"
    ]
    assert len(assertions) == 1
    assertion = assertions[0]
    assert assertion["source"] is None
    assert (
        assertion["location_dict"]["line"],
        assertion["location_dict"]["column"],
    ) == (assertion_line, assertion_column)
    assert (
        sites[assertion["authored_site_ref"]]["location_dict"]
        == assertion["location_dict"]
    )

    # The guard's predicate carrier references the authored control row, and the
    # whole control chain carries the same reference.
    controls = [
        row
        for row in operations
        if "authored_site_ref" in row
        and sites[row["authored_site_ref"]]["operation"] == "ac.control"
    ]
    assert controls
    assert len({row["authored_site_ref"] for row in controls}) == 1
    control = controls[0]
    assert control["operation"].startswith("ac.bits.")
    assert control["source"] is None
    # The predicate carrier declares no span of its own; the referenced row does.
    assert "location_dict" not in control
    control_site = sites[control["authored_site_ref"]]
    assert control_site["operation"] == "ac.control"
    assert control_site["location_dict"]["path"] == "check_control.py"
    assert (
        control_site["location_dict"]["line"] == _site(source_text, "lambda: value")[0]
    )

    # Every authored row is reachable: observations, the assert and the control.
    referenced = {
        row["authored_site_ref"] for row in operations if "authored_site_ref" in row
    }
    assert {sites[entry]["operation"] for entry in referenced} == {
        "ac.observe",
        "ac.expect",
        "ac.control",
    }

    # Invocation records the dynamic call path, while the authored reference
    # still names the lexical report statement inside the Method.
    method_text = METHOD_OBSERVATION
    path = _source(tmp_path / "method", "method_observation", method_text)
    unit = _compile(environment, path.parent, path, prefix="debug_method")
    gfir = _link_gfir(environment, unit, "debug_method.method_observation.Top")
    final = _refine(environment, gfir)
    output = _emit(environment, final, "cpp")

    debug = _assert_document(output / "debug.json", "hwir")
    observations = [
        row
        for row in debug["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.observe"
    ]
    assert len(observations) == 1
    observation = observations[0]
    line, column = _site(method_text, 'ac.report("method", v)')
    assert (
        observation["location_dict"]["line"],
        observation["location_dict"]["column"],
    ) == (line, column)
    authored = {
        row["authored_site_id"]: row
        for row in debug["records"]
        if row["record_kind"] == "authored_site"
    }
    authored_observation = authored[observation["authored_site_ref"]]
    assert authored_observation["operation"] == "ac.observe"
    assert authored_observation["location_dict"] == observation["location_dict"]
    assert "mlir_location" not in observation


def test_cross_unit_transaction_closure_keeps_identity_owners(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    cell_source = _source(tmp_path, "cell", CROSS_UNIT_CELL)
    top_source = _source(tmp_path, "top", CROSS_UNIT_TOP)
    cell = _compile(environment, cell_source.parent, cell_source, prefix="alpha")
    top = _compile(
        environment,
        top_source.parent,
        top_source,
        prefix="alpha.beta",
        units=(cell,),
    )
    # Collecting ownership here closes the cross-unit transaction: the callee's
    # operations move into the caller's module and must keep their own identity
    # owner, or the origin preflight rejects the link.
    gfir = _link_gfir(environment, (cell, top), "alpha.beta.top.Top")
    final = _refine(environment, gfir)
    output = _emit(environment, final, "cpp")

    debug = _assert_document(gfir / "debug.json", "gfir")
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    origins = [origin for row in operations for origin in row.get("acir_origins", [])]
    assert origins
    assert {origin["source"] for origin in origins} == {0, 1}
    assert (gfir / "design.gfir.mlir").read_text(encoding="utf-8").count(
        "ac.debug_source_owner"
    ) == 0
    assert "ac.debug_source_owner" not in final.read_text(encoding="utf-8")

    hwir = _assert_document(output / "debug.json", "hwir")
    observations = [
        row
        for row in hwir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.observe"
    ]
    assert observations
    assert all("authored_site_ref" in row for row in observations)


def test_hwir_operations_link_back_to_acir_through_the_gfir_sidecar(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # Data-path operations, not just the guard chain, join back to ACIR.
    path = _source(tmp_path / "join", "join", JOIN_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_join")
    gfir = _link_gfir(environment, unit, "debug_join.join.Top")
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    acir = _assert_document(unit / "join.acir.debug.json", "acir")
    acir_operations = {
        row["operation_id"]: row["operation"]
        for row in acir["records"]
        if row["record_kind"] == "operation"
    }
    debug = _assert_document(output / "debug.json", "hwir")
    hwir = [
        row
        for row in debug["records"]
        if row["record_kind"] == "operation" and row.get("acir_origins")
    ]
    assert hwir
    for row in hwir:
        for origin in row["acir_origins"]:
            assert origin["source"] == 0
            # The identity resolves to a real ACIR operation record, so the
            # HWIR operation can be joined all the way back to ACIR.
            assert origin["operation_id"] in acir_operations
    binaries = [row for row in hwir if row["operation"] == "ac.bits.binary"]
    assert binaries
    joined = {
        acir_operations[origin["operation_id"]]
        for row in binaries
        for origin in row["acir_origins"]
    }
    assert "ac.bits.binary" in joined
    assert "ac.debug_origins" in final.read_text(encoding="utf-8")

    # Clocked module, call and rule boundaries keep their GFIR origins in HWIR.
    path = _source(tmp_path / "clocked", "clocked", CLOCKED_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_clocked")
    gfir = _link_gfir(environment, unit, "debug_clocked.clocked.Top")
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    gfir_debug = _assert_document(gfir / "debug.json", "gfir")
    hwir_debug = _assert_document(output / "debug.json", "hwir")
    gfir_modules = _origin_sets(gfir_debug, "gfir.module")
    gfir_calls = _origin_sets(gfir_debug, "gfir.call")
    gfir_instances = _origin_sets(gfir_debug, "gfir.instance")
    gfir_rules = _origin_sets(gfir_debug, "gfir.rule")
    gfir_variables = _origin_sets(gfir_debug, "gfir.var")
    gfir_guards = _origin_sets(gfir_debug, "gfir.guard")
    gfir_assertions = {
        frozenset(
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        )
        for row in gfir_debug["records"]
        if row["record_kind"] == "operation"
        and row["operation"] == "gfir.effect"
        and row.get("acir_origins")
    }
    assert all(
        (
            gfir_modules,
            gfir_calls,
            gfir_instances,
            gfir_rules,
            gfir_variables,
            gfir_guards,
            gfir_assertions,
        )
    )
    assert gfir_modules <= _origin_sets(hwir_debug, "ac.module")
    hwir_instances = _origin_sets(hwir_debug, "ac.instance")
    # A module call becomes an instance and is merged with its declaration;
    # Method calls are inlined and are checked with their body below.
    assert any(origin <= lowered for origin in gfir_calls for lowered in hwir_instances)
    assert all(
        any(origin <= lowered for lowered in hwir_instances)
        for origin in gfir_instances
    )
    assert all(
        any(origin <= lowered for lowered in hwir_instances)
        for origin in gfir_variables
    )
    assert gfir_rules <= _origin_sets(hwir_debug, "ac.rule")
    sampled_body = {
        origins
        for operation in ("ac.bits.binary", "ac.bits.compare", "ac.expect")
        for origins in _origin_sets(hwir_debug, operation)
    }
    assert all(
        any(origin <= lowered for lowered in sampled_body)
        for origin in gfir_rules
    )
    hwir_expects = _origin_sets(hwir_debug, "ac.expect")
    assert all(
        any(origin <= lowered for lowered in hwir_expects) for origin in gfir_guards
    )
    assert all(
        any(origin <= lowered for lowered in hwir_expects) for origin in gfir_assertions
    )

    # The inlined Method operation and its call site are both retained on the
    # data-path operation derived from the Method body.
    method_origins = _origin_sets(gfir_debug, "gfir.method")
    binary_origins = _origin_sets(hwir_debug, "ac.bits.binary")
    assert any(
        method <= lowered and call <= lowered
        for method in method_origins
        for call in gfir_calls
        for lowered in binary_origins
    )

    # Two field writes are grouped into one value merge. Its provenance is the
    # union of both writes, not the following yield or assertion.
    write_origins = _origin_sets(gfir_debug, "gfir.write")
    merge_origins = _origin_sets(hwir_debug, "ac.value.merge")
    assert len(write_origins) >= 2
    assert any(
        sum(origin <= lowered for origin in write_origins) >= 2
        for lowered in merge_origins
    )

    # Pure calls and ordinal constants survive the same refinement.
    path = _source(tmp_path / "pure", "pure", PURE_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_pure")
    gfir = _link_gfir(environment, unit, "debug_pure.pure.Top")
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")

    gfir_debug = _assert_document(gfir / "debug.json", "gfir")
    gfir_origins = {
        row["operation"]: {
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        }
        for row in gfir_debug["records"]
        if row["record_kind"] == "operation"
        and row["operation"] in {"gfir.call", "gfir.loop", "gfir.ordinal_bits"}
    }
    assert all(gfir_origins.get(name) for name in ("gfir.call", "gfir.ordinal_bits"))

    hwir_debug = _assert_document(output / "debug.json", "hwir")
    instance_origins = {
        (origin["source"], origin["operation_id"])
        for row in hwir_debug["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.instance"
        for origin in row.get("acir_origins", [])
    }
    constant_origin_sets = [
        {
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        }
        for row in hwir_debug["records"]
        if row["record_kind"] == "operation" and row["operation"] == "ac.bits.constant"
    ]
    assert gfir_origins["gfir.call"] <= instance_origins
    assert gfir_origins["gfir.ordinal_bits"] in constant_origin_sets


def _carry_debug_documents(
    tmp_path: Path,
    environment: dict[str, str],
    *,
    name: str,
    source: str,
) -> tuple[dict[str, object], dict[str, object]]:
    path = _source(tmp_path, name, source)
    unit = _compile(environment, path.parent, path, prefix=f"debug_{name}")
    gfir = _link_gfir(environment, unit, f"debug_{name}.{name}.Top")
    final = _refine(environment, gfir, carry=True)
    output = _emit(environment, final, "cpp")
    return (
        _assert_document(gfir / "debug.json", "gfir"),
        _assert_document(output / "debug.json", "hwir"),
    )


def test_local_method_definition_and_call_origins_survive_inlining(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="local_method",
        source=LOCAL_METHOD_PROVENANCE,
    )
    methods = _origin_sets(gfir, "gfir.method")
    calls = _origin_sets(gfir, "gfir.call")
    binaries = _origin_sets(hwir, "ac.bits.binary")
    assert methods and calls and binaries
    assert any(
        method <= lowered and call <= lowered
        for method in methods
        for call in calls
        for lowered in binaries
    )


def test_non_sampled_rule_origin_survives_inline_lowering(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="non_sampled_rule",
        source=NON_SAMPLED_RULE_PROVENANCE,
    )
    rules = _origin_sets(gfir, "gfir.rule")
    binaries = _origin_sets(hwir, "ac.bits.binary")
    assert rules and binaries
    assert all(any(rule <= lowered for lowered in binaries) for rule in rules)


def test_child_composite_and_availability_rewrites_keep_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path / "composite",
        environment,
        name="child_composite",
        source=CHILD_COMPOSITE_PROVENANCE,
    )
    calls = _origin_sets(gfir, "gfir.call")
    instances = _origin_sets(gfir, "gfir.instance")
    rebuilt = _origin_sets(hwir, "ac.struct.create")
    assert calls and instances and rebuilt
    assert any(
        call <= lowered and instance <= lowered
        for call in calls
        for instance in instances
        for lowered in rebuilt
    )

    gfir, hwir = _carry_debug_documents(
        tmp_path / "availability",
        environment,
        name="availability_select",
        source=AVAILABILITY_SELECT_PROVENANCE,
    )
    selects = _origin_sets(gfir, "ac.bits.select")
    lowered_selects = _origin_sets(hwir, "ac.bits.select")
    assert selects and lowered_selects
    assert all(
        any(select <= lowered for lowered in lowered_selects)
        for select in selects
    )

    gfir, hwir = _carry_debug_documents(
        tmp_path / "flattened_inputs",
        environment,
        name="flattened_inputs",
        source=FLATTENED_INPUT_PROVENANCE,
    )
    calls = _origin_sets(gfir, "gfir.call")
    projections = _origin_sets(hwir, "ac.struct.get")
    represented_calls = {
        call for call in calls if any(call <= lowered for lowered in projections)
    }
    assert len(represented_calls) >= 2

    gfir, hwir = _carry_debug_documents(
        tmp_path / "pure_availability",
        environment,
        name="pure_availability_select",
        source=PURE_AVAILABILITY_SELECT_PROVENANCE,
    )
    selects = _origin_sets(gfir, "ac.bits.select")
    lowered_selects = _origin_sets(hwir, "ac.bits.select")
    assert selects and lowered_selects
    assert all(
        any(select <= lowered for lowered in lowered_selects)
        for select in selects
    )


def test_single_writer_commit_keeps_rule_and_write_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="single_writer_commit",
        source=NON_SAMPLED_RULE_PROVENANCE,
    )
    rules = _origin_sets(gfir, "gfir.rule")
    writes = _origin_sets(gfir, "gfir.write")
    storage = _origin_sets(hwir, "ac.instance")
    assert rules and writes and storage
    assert any(
        rule <= lowered and write <= lowered
        for rule in rules
        for write in writes
        for lowered in storage
    )


def test_yields_and_single_fifo_commit_keep_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path / "pure_yield",
        environment,
        name="pure_yield",
        source=PURE_TOP,
    )
    yields = _origin_sets(gfir, "gfir.yield")
    lowered_yields = _origin_sets(hwir, "ac.yield")
    assert yields and lowered_yields
    assert all(any(origin <= lowered for lowered in lowered_yields) for origin in yields)

    gfir, hwir = _carry_debug_documents(
        tmp_path / "clocked_yield",
        environment,
        name="clocked_yield",
        source=NON_SAMPLED_RULE_PROVENANCE,
    )
    yields = _origin_sets(gfir, "gfir.yield")
    lowered_yields = _origin_sets(hwir, "ac.yield")
    assert yields and lowered_yields
    matched = {
        origin
        for origin in yields
        if any(origin <= lowered for lowered in lowered_yields)
    }
    # The module terminator lowers directly; the Rule-body yield is consumed
    # while the Rule is inlined and has no standalone HWIR terminator.
    assert len(yields) == 2 and len(matched) == 1

    gfir, hwir = _carry_debug_documents(
        tmp_path / "single_fifo",
        environment,
        name="single_fifo",
        source=SINGLE_FIFO_PROVENANCE,
    )
    calls = _origin_sets(gfir, "gfir.call")
    instances = _origin_sets(hwir, "ac.instance")
    assert calls and instances
    assert all(any(call <= lowered for lowered in instances) for call in calls)


def test_reused_predicate_keeps_each_authored_control_site(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    _, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="shared_control_predicate",
        source=SHARED_CONTROL_PREDICATE,
    )
    sites = {
        row["authored_site_id"]: row
        for row in hwir["records"]
        if row["record_kind"] == "authored_site"
        and row["operation"] == "ac.control"
    }
    references = {
        row["authored_site_ref"]
        for row in hwir["records"]
        if row["record_kind"] == "operation"
        and "authored_site_ref" in row
        and row["authored_site_ref"] in sites
    }
    assert len(sites) == len(references) == 2
    assert references == set(sites)
    expected_lines = {
        index + 1
        for index, line in enumerate(SHARED_CONTROL_PREDICATE.splitlines())
        if line.strip() == "if enable:"
    }
    assert {sites[reference]["location_dict"]["line"] for reference in references} == expected_lines


def test_clocked_loop_natural_and_break_operations_keep_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="clocked_loop",
        source=CLOCKED_LOOP_PROVENANCE,
    )
    loops = _origin_sets(gfir, "gfir.loop")
    steps = _origin_sets(gfir, "gfir.step")
    constants = _origin_sets(hwir, "ac.bits.constant")
    lowered = {
        origins
        for operation in ("ac.bits.binary", "ac.bits.compare", "ac.bits.select")
        for origins in _origin_sets(hwir, operation)
    }
    assert loops and steps and constants and lowered
    # Only a loop whose natural result remains live materializes a dedicated
    # constant; dead natural results must not create provenance-only hardware.
    assert any(loop <= origins for loop in loops for origins in constants)
    assert any(step <= origins for step in steps for origins in lowered)


def test_reused_method_effect_keeps_each_call_site_origin(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="reused_effect",
        source=REUSED_METHOD_EFFECT_PROVENANCE,
    )
    calls = _origin_sets(gfir, "gfir.call")
    observations = _origin_sets(hwir, "ac.observe")
    assert len(calls) == len(observations) == 2
    assert all(
        sum(call <= observation for observation in observations) == 1
        for call in calls
    )
    assert all(
        sum(call <= observation for call in calls) == 1
        for observation in observations
    )


def test_fifo_and_memory_calls_reach_deferred_physical_wiring(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="resource_calls",
        source=RESOURCE_CALL_PROVENANCE,
    )
    calls = [
        frozenset(
            (origin["source"], origin["operation_id"])
            for origin in row["acir_origins"]
        )
        for row in gfir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "gfir.call"
    ]
    deferred = [
        frozenset(
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        )
        for row in hwir["records"]
        if row["record_kind"] == "operation"
        and row["operation"] in {"ac.bits.select", "ac.value.merge"}
    ]
    # The two branch arms contain push, request and write in the same order.
    # Each pair must meet again on a physical wiring operation created after
    # both Rules/arms have finished lowering.
    assert len(calls) == 6
    pairs = ((calls[0], calls[3]), (calls[1], calls[4]), (calls[2], calls[5]))
    assert all(
        any(left <= row and right <= row for row in deferred)
        for left, right in pairs
    )


def test_indexed_write_and_shared_state_composition_keep_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path / "indexed",
        environment,
        name="indexed_write",
        source=INDEXED_WRITE_PROVENANCE,
    )
    writes = _origin_sets(gfir, "gfir.write")
    maps = _origin_sets(hwir, "ac.table.map")
    assert writes and maps
    assert all(any(write <= lowered for lowered in maps) for write in writes)

    gfir, hwir = _carry_debug_documents(
        tmp_path / "shared",
        environment,
        name="shared_state",
        source=SHARED_STATE_PROVENANCE,
    )
    writes = _origin_sets(gfir, "gfir.write")
    composed = {
        origins
        for operation in ("ac.struct.create", "ac.value.merge")
        for origins in _origin_sets(hwir, operation)
    }
    assert len(writes) == 2 and composed
    assert any(all(write <= lowered for write in writes) for lowered in composed)


def test_raw_fifo_admission_keeps_call_origins(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="raw_fifo",
        source=RAW_FIFO_PROVENANCE,
    )
    calls = [
        frozenset(
            (origin["source"], origin["operation_id"])
            for origin in row.get("acir_origins", [])
        )
        for row in gfir["records"]
        if row["record_kind"] == "operation" and row["operation"] == "gfir.call"
    ]
    admitted = {
        origins
        for operation in ("ac.value.require", "ac.bits.select")
        for origins in _origin_sets(hwir, operation)
    }
    raw_inputs = {call for call in calls if calls.count(call) > 1}
    assert len(raw_inputs) == 1 and admitted
    assert all(any(call <= lowered for lowered in admitted) for call in raw_inputs)
    physical = _origin_sets(hwir, "ac.instance")
    assert physical
    assert all(any(call <= lowered for lowered in physical) for call in set(calls))


def test_raw_memory_binding_keeps_call_origin(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    gfir, hwir = _carry_debug_documents(
        tmp_path,
        environment,
        name="raw_memory",
        source=RAW_MEMORY_PROVENANCE,
    )
    calls = _origin_sets(gfir, "gfir.call")
    physical = _origin_sets(hwir, "ac.instance")
    assert calls and physical
    assert all(any(call <= lowered for lowered in physical) for call in calls)


def test_refinement_carries_identities_only_on_request(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    path = _source(tmp_path, "plain", PLAIN_OBSERVATION_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_default")
    gfir = _link_gfir(environment, unit, "debug_default.plain.Top")
    gfir_plain = _link_gfir(
        environment, unit, "debug_default.plain.Top", debug=False, name="gfir-plain"
    )

    # Without a GFIR sidecar there are no operation origins to publish.
    final_plain = _refine(environment, gfir_plain, name="final-plain.ac")
    output = _emit(environment, final_plain, "cpp", name="cpp-plain")
    debug = _assert_document(output / "debug.json", "hwir")
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    assert operations
    assert all("acir_origins" not in row for row in operations)
    assert "ac.debug_origins" not in final_plain.read_text(encoding="utf-8")

    # The default refinement stays byte-compatible with a design that never had
    # debug information: no private identities enter the final artifact.
    final = _refine(environment, gfir)
    assert "ac.debug_origins" not in final.read_text(encoding="utf-8")
    assert final.read_bytes() == final_plain.read_bytes()
    output = _emit(environment, final, "cpp")
    debug = _assert_document(output / "debug.json", "hwir")
    operations = [row for row in debug["records"] if row["record_kind"] == "operation"]
    assert operations
    assert all("acir_origins" not in row for row in operations)

    # Carrying identities requires a GFIR package that actually has debug info.
    bare_path = _source(tmp_path / "bare", "nodebug", BARE_TOP)
    bare = _compile(
        environment, bare_path.parent, bare_path, prefix="debug_nodebug", debug=False
    )
    bare_gfir = _link_gfir(environment, bare, "debug_nodebug.nodebug.Top", debug=False)
    completed = _rejected(
        environment,
        "link",
        "--from-gfir",
        bare_gfir,
        "--target",
        "final",
        "-o",
        tmp_path / "bare" / "final.ac",
        "--carry-debug-identities",
    )
    assert "requires a GFIR package with debug info" in completed.stderr


def test_debug_integrity_and_emission_neutrality(
    tmp_path: Path, environment: dict[str, str]
) -> None:
    # A short operation inventory is a hard optimizer error.
    root = tmp_path / "short"
    path = _source(root, "short", BARE_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_short")
    gfir = _link_gfir(environment, unit, "debug_short.short.Top")
    document = json.loads((gfir / "debug.json").read_text(encoding="utf-8"))
    operations = [
        row for row in document["records"] if row["k"] == "operation"
    ]
    authored = [
        row for row in document["records"] if row["k"] == "authored_site"
    ]
    document["records"] = operations[:-1] + authored
    shortened = root / "short.json"
    _write_canonical(shortened, document)
    output = root / "final.ac"
    completed = subprocess.run(
        [
            environment["PYCIRCUIT_OPT"],
            str(gfir / "design.gfir.mlir"),
            f"--attach-gfir-debug-origins=file={shortened}",
            "--gfir-to-hwir",
            "--ac-verify-hardware",
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode != 0
    assert "inventory is shorter" in completed.stderr
    assert not output.exists()

    # Standalone GFIR lowering rejects malformed private origins before any
    # comparator can inspect their fields. This is a diagnostic, never a crash.
    attached = root / "attached.gfir.mlir"
    completed = subprocess.run(
        [
            environment["PYCIRCUIT_OPT"],
            str(gfir / "design.gfir.mlir"),
            f"--attach-gfir-debug-origins=file={gfir / 'debug.json'}",
            "-o",
            str(attached),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    attached_text = attached.read_text(encoding="utf-8")
    malformed_text, replacements = re.subn(
        r"ac\.debug_origins = \[\{[^\]]+\}\]",
        'ac.debug_origins = ["bad", "worse"]',
        attached_text,
        count=1,
    )
    assert replacements == 1
    malformed_origins = root / "malformed-origins.gfir.mlir"
    malformed_origins.write_text(malformed_text, encoding="utf-8")
    completed = subprocess.run(
        [
            environment["PYCIRCUIT_OPT"],
            str(malformed_origins),
            "--gfir-to-hwir",
            "-o",
            str(root / "malformed-origins.ac"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode != 0
    assert "ac.debug_origins" in completed.stderr
    assert "invalid identity" in completed.stderr
    assert "PLEASE submit a bug report" not in completed.stderr

    # A tampered sidecar is rejected even when its manifest digest is rebound.
    root = tmp_path / "tamper"
    path = _source(root, "tamper", BARE_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_tamper")
    gfir = _link_gfir(environment, unit, "debug_tamper.tamper.Top")
    original = (gfir / "debug.json").read_text(encoding="utf-8")
    document = json.loads(original)
    operations = [
        row for row in document["records"] if row["k"] == "operation"
    ]
    operations[1]["op"] = "gfir.tampered"
    tampered = json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
    assert tampered != original
    (gfir / "debug.json").write_text(tampered, encoding="utf-8")
    _rebind_gfir_debug(gfir)
    completed = _rejected(
        environment,
        "link",
        "--from-gfir",
        gfir,
        "--target",
        "final",
        "-o",
        root / "final.ac",
        "--carry-debug-identities",
    )
    assert "digest does not match its package" in completed.stderr
    assert not (root / "final.ac").exists()

    # Private identities never leak into emitted artifacts without debug info,
    # and carrying them must not change a single emitted byte.
    root = tmp_path / "neutral"
    path = _source(root, "neutral", NEUTRAL_TOP)
    unit = _compile(environment, path.parent, path, prefix="debug_neutral")
    gfir = _link_gfir(environment, unit, "debug_neutral.neutral.Top")
    plain = _refine(environment, gfir, name="plain.ac")
    carry = _refine(environment, gfir, carry=True, name="carry.ac")
    assert "ac.debug_origins" not in plain.read_text(encoding="utf-8")
    assert "ac.debug_origins" in carry.read_text(encoding="utf-8")

    for name, target, mode in (
        ("cpp", "cpp", "managed"),
        ("verilog", "verilog", "managed"),
        ("physical", "verilog", "physical"),
    ):
        for variant, final in (("plain", plain), ("carry", carry)):
            _emit(
                environment,
                final,
                target,
                mode=mode,
                debug=False,
                name=f"{name}-{variant}",
            )
        left_digest, left_names = _tree_digest(root / f"{name}-plain")
        right_digest, right_names = _tree_digest(root / f"{name}-carry")
        assert left_names == right_names
        assert left_digest == right_digest
        # Without --emit-debug-info nothing is registered and nothing leaks.
        for variant in ("plain", "carry"):
            output = root / f"{name}-{variant}"
            assert not (output / "debug.json").exists()
            receipt = _load(output / "generated.json")
            assert "debug" not in receipt
            for emitted in output.rglob("*"):
                if emitted.is_file():
                    assert b"ac.debug_origins" not in emitted.read_bytes()
                    assert b"ac.debug_operation_id" not in emitted.read_bytes()
