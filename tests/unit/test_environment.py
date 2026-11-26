from __future__ import annotations

import unittest
from unittest.mock import patch

from cardiomegaly import environment


class HardwareMetadataTests(unittest.TestCase):
    def test_missing_windows_dll_returns_no_ram_measurement(self) -> None:
        with (
            patch.object(environment.ctypes, "windll", None, create=True),
            patch.object(environment.os, "name", "nt"),
        ):
            self.assertIsNone(environment._ram_total_bytes())
