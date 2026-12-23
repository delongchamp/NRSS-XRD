"""Readers for native VESTA structure factors and RIETAN-FP powder listings."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class VestaReflection:
    """A signed VESTA row with source line, spacing, amplitude and displayed intensity."""

    hkl: tuple[int, int, int]
    line: int
    d_A: float
    amplitude_e: complex
    magnitude_e: float
    two_theta_deg: float | None
    display_intensity: float | None
    multiplicity: int


@dataclass(frozen=True, slots=True)
class RietanReflection:
    """One powder line in the native setting with the listing's scale and multiplicity."""

    number: int
    hkl: tuple[int, int, int]
    line: int
    d_A: float
    magnitude_e: float
    two_theta_deg: float
    integrated_Ical: int
    multiplicity: int
    code: str


def read_vesta_factors(path):
    """Read the VESTA 3.5.8 ``-calcf`` text table by signed reciprocal index.

    Amplitudes use the native complex sign convention, spacing is in Å,
    and intensity uses the program's displayed 0–100 scale. Nonelastic
    angles and intensities are ``None``. Source line numbers start at one.
    """
    path = Path(path)
    rows = {}
    with path.open(encoding="utf-8-sig") as handle:
        header = handle.readline().split()
        if header[:3] != ["h", "k", "l"] or not {"F(real)", "F(imag)", "|F|"}.issubset(header):
            raise ValueError(f"{path} does not have a VESTA structure-factor header")
        for number, text in enumerate(handle, 2):
            fields = text.split()
            if not fields:
                continue
            if len(fields) != 10:
                raise ValueError(f"{path}:{number} has an invalid VESTA row")
            hkl = tuple(map(int, fields[:3]))
            spacing, real, imag, magnitude, angle, display = map(float, fields[3:9])
            if hkl in rows or not all(map(isfinite, (spacing, real, imag, magnitude))) or spacing <= 0 or magnitude < 0:
                raise ValueError(f"{path}:{number} repeats a reflection or has invalid values")
            rows[hkl] = VestaReflection(hkl, number, spacing, complex(real, imag), magnitude,
                                       angle if isfinite(angle) else None, display if isfinite(display) else None, int(fields[9]))
    if not rows:
        raise ValueError(f"{path} contains no VESTA reflections")
    return rows


def read_rietan_reflections(path):
    """Read the RIETAN-FP 3.12 monochromatic single-phase reflection summary.

    Return lines in listing order. The native signed index is preserved
    directly, with ``code`` available separately. The integer integrated
    intensity includes multiplicity and the configured corrections and uses
    the program's normalized 0–100000 scale. Source line numbers start at one.
    """
    path = Path(path)
    table = False
    rows = []
    with path.open(encoding="latin-1") as handle:
        for number, text in enumerate(handle, 1):
            fields = text.split()
            if not table:
                table = fields[:6] == ["No.", "Phase", "h", "k", "l", "Code"] and "Ical" in fields
                continue
            if fields and fields[0].isdecimal():
                if len(fields) != 15 or fields[1] != "1" or fields[5] not in ("+1", "-1"):
                    raise ValueError(f"{path}:{number} has an unsupported RIETAN-FP row")
                index, angle, spacing = int(fields[0]), float(fields[6]), float(fields[7])
                hkl = tuple(map(int, fields[2:5]))
                integrated, magnitude, multiplicity = int(fields[8]), float(fields[9]), int(fields[13])
                if index != len(rows) + 1 or not all(map(isfinite, (angle, spacing, magnitude))) or spacing <= 0:
                    raise ValueError(f"{path}:{number} has invalid reflection indices or values")
                rows.append(RietanReflection(index, hkl, number, spacing, magnitude, angle, integrated, multiplicity, fields[5]))
            elif rows:
                break
    if not rows:
        raise ValueError(f"{path} contains no supported RIETAN-FP reflection summary")
    return tuple(rows)
