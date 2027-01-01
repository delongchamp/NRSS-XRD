"""Installed package smoke checks."""

import inspect
from pathlib import Path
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


def test_public_api_has_documentation_and_signatures():
    import NRSS_XRD

    api = Path(__file__).resolve().parents[1] / "docs" / "api.rst"
    entries = {line.strip() for line in api.read_text().splitlines() if line.strip().startswith("NRSS_XRD.")}
    assert entries == {f"NRSS_XRD.{name}" for name in NRSS_XRD.__all__}
    for name in NRSS_XRD.__all__:
        value = getattr(NRSS_XRD, name)
        assert inspect.getdoc(value), name
        assert isinstance(inspect.signature(value), inspect.Signature), name


        if inspect.isclass(value):
            for member, definition in vars(value).items():
                if member.startswith("_"):
                    continue
                if isinstance(definition, (property, classmethod, staticmethod)) or inspect.isfunction(definition):
                    assert inspect.getdoc(getattr(value, member)), f"{name}.{member}"
