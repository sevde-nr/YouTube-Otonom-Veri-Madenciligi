import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hw_guard as hw


class TestMemoryGuard(unittest.TestCase):

    def test_normal_ram(self):
        p = hw.MemoryPolicy({})
        self.assertEqual(p.update({"ram_available_mb": 5000}, {}), (False, []))

    def test_ram_warning(self):
        p = hw.MemoryPolicy({})
        stop, warnings = p.update({"ram_available_mb": 900}, {})
        self.assertFalse(stop)
        self.assertTrue(warnings)

    def test_critical_ram_latches(self):
        p = hw.MemoryPolicy({})
        self.assertFalse(p.update({"ram_available_mb": 400}, {})[0])
        self.assertTrue(p.update({"ram_available_mb": 300}, {})[0])
        self.assertTrue(p.update({"ram_available_mb": 6000}, {})[0])

    def test_recovery_resets_counter(self):
        p = hw.MemoryPolicy({})
        p.update({"ram_available_mb": 400}, {})
        p.update({"ram_available_mb": 2000}, {})
        self.assertFalse(p.update({"ram_available_mb": 400}, {})[0])

    def test_vram_warning_not_stop(self):
        p = hw.MemoryPolicy({})
        stop, warnings = p.update(
            {"ram_available_mb": 5000},
            {"vram_used_mib": 6000, "vram_total_mib": 6144}
        )
        self.assertFalse(stop)
        self.assertTrue(warnings)

    def test_low_ram_blocks_start(self):
        result = hw.check_start(
            query=lambda: {"gpu_temp_c": 50, "gpu_util_percent": 0},
            limits={}, sleep=lambda x: None,
            ram_query=lambda: {"ram_available_mb": 2000}
        )
        self.assertFalse(result["ok"])

    def test_enough_ram_allows_start(self):
        result = hw.check_start(
            query=lambda: {"gpu_temp_c": 50, "gpu_util_percent": 0},
            limits={}, sleep=lambda x: None,
            ram_query=lambda: {"ram_available_mb": 6000}
        )
        self.assertTrue(result["ok"])

    def test_missing_ram_blocks_start(self):
        result = hw.check_start(
            query=lambda: {"gpu_temp_c": 50, "gpu_util_percent": 0},
            limits={}, sleep=lambda x: None,
            ram_query=lambda: None
        )
        self.assertFalse(result["ok"])

    def test_monitor_stops_once_on_critical_ram(self):
        fired = []
        with tempfile.TemporaryDirectory() as tmp:
            mon = hw.Monitor(
                query=lambda: {"gpu_temp_c": 50},
                limits={},
                state_path=Path(tmp) / "state.json",
                on_emergency=lambda state, reason: fired.append(state)
            )
            with patch.object(hw, "ram_status",
                              return_value={"ram_available_mb": 300}):
                self.assertEqual(mon.sample_once(), "ok")
                self.assertEqual(mon.sample_once(), "stop")
                self.assertEqual(mon.sample_once(), "stop")
            self.assertEqual(fired, ["stop"])
            with self.assertRaises(hw.ThermalStop):
                mon.wait_until_safe()


if __name__ == "__main__":
    unittest.main()
