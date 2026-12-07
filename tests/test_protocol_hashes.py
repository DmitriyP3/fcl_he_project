"""The protocol files themselves must never change after their commit (their sha256 is recorded next to them)."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_no_protocol_file_changed():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_protocol_hashes.py")],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "protocol files hashed:" in r.stdout
