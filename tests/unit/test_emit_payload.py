"""Focused checks for the native emit response boundary."""

from __future__ import annotations

import pytest
from pycircuit._driver import _DriverError
from pycircuit._emit import _decode_native_payload

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("payload", [b"not json", b"[]", b"{}"])
def test_native_emit_success_requires_a_complete_json_payload(payload: bytes) -> None:
    with pytest.raises(
        _DriverError, match="native emit returned an invalid JSON payload"
    ):
        _decode_native_payload(payload, "cpp")
