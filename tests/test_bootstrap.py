"""Installed package smoke checks."""

import subprocess
import sys


def test_bootstrap_import_without_cupy():
    code = """
import sys
sys.modules['cupy'] = None
import NRSS_XRD
assert NRSS_XRD.__version__
"""
    subprocess.run([sys.executable, "-c", code], check=True)
