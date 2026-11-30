"""Unit tests for the GNN panic guard and evidence-based cold start (no Mininet needed).

    ~/kgzt-venv/bin/python test_controller_logic.py
"""
import csv
import io
import logging
import warnings
from collections import deque

warnings.filterwarnings("ignore")
from kgzt_controller import PANIC_MAX_POLLS, KGZTController  # noqa: E402
from kgzt_core import DeviceTrust  # noqa: E402


class _NullFile(io.StringIO):
    def flush(self):
        pass


def controller():
    c = object.__new__(KGZTController)       # skip the OpenFlow start-up; only the logic is tested
    c.devtrust, c.panic_streak = DeviceTrust(), 0
    c.counts = {"gnn_panics": 0}
    c.audit, c.audit_f = deque(maxlen=40), _NullFile()
    c.audit_w = csv.writer(c.audit_f)
    c.logger = logging.getLogger("test")
    return c


def warm(c, devices, now):
    for d in devices:
        for k in range(15):
            c.devtrust.observe(d, 0.97, now - 30 + k)


def flows(devices):
    return [{"device": d} for d in devices]


def test_panic_guard():
    c, now = controller(), 1000.0
    good = [f"192.168.20.{i}@02:00:00:00:00:{i:02x}" for i in range(10, 16)]
    warm(c, good, now)
    # 1) one compromised trusted device among six: a real attack, the GNN must be believed
    out = c._panic_guard(flows(good), [0.02] + [0.95] * 5, now)
    assert out[0] == 0.02 and c.counts["gnn_panics"] == 0, out
    # 2) five of six suddenly "attackers": a model failure, fall back to device history
    out = c._panic_guard(flows(good), [0.01] * 5 + [0.9], now)
    assert all(t >= 0.8 for t in out[:5]) and c.counts["gnn_panics"] == 1, out   # = device history
    # 3) a new (untrusted) device keeps its GNN score even during a panic
    stranger = "198.51.100.23@02:00:c6:33:64:17"
    out = c._panic_guard(flows(good + [stranger]), [0.01] * 6 + [0.03], now)
    assert out[-1] == 0.03, out
    # 4) distrust that persists beyond PANIC_MAX_POLLS is believed (could be a coordinated compromise)
    for _ in range(PANIC_MAX_POLLS + 2):
        out = c._panic_guard(flows(good), [0.01] * 6, now)
    assert all(t == 0.01 for t in out), out
    print("panic guard: OK (fires on mass distrust, ignores single-device attacks, keeps GNN for "
          f"untrusted devices, releases after {PANIC_MAX_POLLS} polls)")


def test_cold_after_long_gap():
    dt, now = DeviceTrust(), 1000.0
    for k in range(20):
        dt.observe("pc", 0.95, now + k)
    assert not dt.cold("pc", now + 20)
    later = now + 4 * 3600                    # e.g. the laptop slept for four hours
    assert abs(dt.value("pc", later) - 0.5) < 0.01
    assert dt.cold("pc", later), "a device whose evidence has faded must be on probation again"
    print("cold start after a long gap: OK (trust back at 0.5 and treated as cold -> probation, not drop)")


if __name__ == "__main__":
    test_panic_guard()
    test_cold_after_long_gap()
