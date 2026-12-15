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


def refused_on_expression(name, text, expression, message):
    line, column = site(text, expression)
    expected = (
        "pycircuit compile: native source compiler rejected the source: "
        f'loc("{name}.py":{line}:{column}): error: {message}\n'
    )
    record, _ = compile_variant(name, text, False)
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


case_static_literal()
case_module_statement()
case_return_not_final()
print("source-scope diagnostics: all capture-time rejects report authored locations")