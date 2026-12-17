# ruff: noqa: E501 -- expected diagnostic text is deliberately line-wrapped
"""Assert capture-time rejects report the offending Python expression location.

The importer must point source-scoped diagnostics at ``loc("file.py":line:col)``
rather than the private transport file. Regression guard: changing any of these
rejects back to an unlocated ``error()`` would make the note below fail.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
for name in ("repo", "source-compiler", "linker", "emitter", "scratch"):
    parser.add_argument("--" + name, required=True)
args = parser.parse_args()
repo = Path(args.repo).resolve()
scratch = Path(args.scratch).resolve()
scratch.mkdir(parents=True, exist_ok=True)
build = Path(tempfile.mkdtemp(prefix="source-scope-", dir=scratch))
env = dict(
    os.environ,
    PYTHONPATH=str(repo / "python"),
    PYTHONDONTWRITEBYTECODE="1",
    PYCIRCUIT_SOURCE_COMPILER=args.source_compiler,
    PYCIRCUIT_LINKER=args.linker,
    PYCIRCUIT_EMITTER=args.emitter,
)
commands = []
PACKAGE = "source_scope"


def run(command, accepted):
    command = list(map(str, command))
    result = subprocess.run(
        command, env=env, cwd=repo, capture_output=True, text=True, timeout=300
    )
    record = {
        "command": command,
        "exit_status": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
    commands.append(record)
    (build / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    assert "Assertion failed" not in result.stderr, record
    assert "Traceback" not in result.stderr, record
    assert result.returncode == (0 if accepted else 1), record
    return result


def cli(arguments, accepted=True):
    record = run([sys.executable, "-m", "pycircuit.cli", *arguments], accepted)
    if accepted:
        assert record.stdout == "", record
    return record


def compile_variant(name, text, accepted):
    folder = build / name
    folder.mkdir()
    (folder / (name + ".py")).write_text(text)
    unit = folder / "unit"
    record = cli(
        [
            "compile",
            "-c",
            folder / (name + ".py"),
            "--source-root",
            folder,
            "--package-prefix",
            PACKAGE,
            "-o",
            unit,
        ],
        accepted,
    )
    if not accepted:
        assert not unit.exists(), "a rejected source must not publish a unit"
    return record, unit


def site(text, expression):
    assert text.count(expression) == 1, expression
    offset = text.index(expression)
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rindex("\n", 0, offset) + 1) + 1
    return line, column


def refused_on_expression(name, text, expression, message, column_adjustment=0):
    line, column = site(text, expression)
    column += column_adjustment
    expected = (
        "pycircuit compile: native source compiler rejected the source: "
        f'loc("{name}.py":{line}:{column}): error: {message}\n'
    )
    record, _ = compile_variant(name, text, False)
    # Negative guards make the failure mode explicit: accepting only the error
    # text would let the diagnostic regress to the private capture transport or
    # to a nearby AST node while this test still appeared to pass.
    assert ".transport.mlir" not in record.stderr, record
    assert f'loc("{name}.py":1:1)' not in record.stderr, record
    assert record.stderr == expected, record
    return record


def case_static_literal():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(count: ac.u8) -> ac.u8:\n"
        "    value: ac.u8 = \"not_an_integer\"\n"
        "    return value\n"
    )
    refused_on_expression(
        "static_literal", text, '"not_an_integer"',
        "static literal must be bool or integer")


def case_module_statement():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(count: ac.u8) -> ac.u8:\n"
        "    count += 1\n"
        "    return count\n"
    )
    refused_on_expression(
        "module_statement", text, "count += 1",
        "unsupported Source ACIR module statement 'AugAssign'")


def case_return_not_final():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(count: ac.u8) -> ac.u8:\n"
        "    return count\n"
        "    late = count\n"
    )
    refused_on_expression(
        "return_not_final", text, "late = count",
        "Source ACIR module return must be the final statement")


def case_static_binary_operator():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(value: ac.bits[8 / 2]) -> ac.u8:\n"
        "    return value\n"
    )
    refused_on_expression(
        "static_binary_operator", text, "8 / 2",
        "unsupported static binary operator")


def case_port_type():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(value: int) -> ac.u8:\n"
        "    return value\n"
    )
    refused_on_expression(
        "port_type", text, "int",
        "ports require bool or Annotated[int, range(1 << WIDTH)]")


def case_rule_expression_statement():
    text = (
        "import pycircuit as ac\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(value: ac.u8) -> ac.u8:\n"
        "    @ac.rule\n"
        "    def inspect():\n"
        "        missing(value)\n"
        "    return value\n"
    )
    refused_on_expression(
        "rule_expression_statement", text, "missing(value)",
        "the initial Source ACIR Rule slice accepts expression statements only for log/report")


def case_boundary_actual():
    text = (
        "import pycircuit as ac\n"
        "from typing import Annotated\n"
        "\n"
        "\n"
        "@ac.module\n"
        "def Bad(payload: bool) -> Annotated[int, range(1 << 1)]:\n"
        "    return payload\n"
    )
    refused_on_expression(
        "boundary_actual", text, "payload\n",
        "source Boolean and Integer kinds cannot be implicitly converted")


case_static_literal()
case_static_binary_operator()
case_port_type()
case_rule_expression_statement()
case_boundary_actual()
case_module_statement()
case_return_not_final()
print("source-scope diagnostics: all capture-time rejects report authored locations")
