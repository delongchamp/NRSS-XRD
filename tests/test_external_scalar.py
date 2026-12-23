from NRSS_XRD import read_rietan_reflections, read_vesta_factors


def test_external_scalar_vesta_signed_and_nonelastic(tmp_path):
    control = tmp_path / "sf.txt"
    control.write_text(
        " h k l d (Å) F(real) F(imag) |F| 2θ I M\n"
        " -2 0 0 2.5 -3 4 5 -nan -nan 1\n"
        "  2 0 0 2.5 -2 0 2 -nan -nan 1\n"
        "  1 0 0 5.0  1 0 1 60.0 100.0 1\n",
        encoding="utf-8",
    )
    rows = read_vesta_factors(control)
    assert rows[-2, 0, 0].line == 2 and rows[-2, 0, 0].amplitude_e == -3 + 4j
    assert rows[-2, 0, 0].two_theta_deg is None and rows[-2, 0, 0].display_intensity is None
    assert rows[2, 0, 0].amplitude_e == -2
    assert rows[1, 0, 0].display_intensity == 100.0


def test_external_scalar_rietan_preserves_signed_index_and_intensity(tmp_path):
    control = tmp_path / "powder.lst"
    control.write_text(
        "RIETAN-FP v3.12\n\n"
        "No. Phase h k l Code 2-theta d Ical |F(crys)| |F(magn)| POF FWHM m Dd/d\n"
        "1 1 -1 1 0 -1 34.5 8.1 100000 3.5 - 1.0 0.12 2 0.0031\n"
        "2 1  1 1 0 +1 34.5 8.1 25500 1.1 - 1.0 0.12 2 0.0031\n\n"
        "1 following table starts here\n",
        encoding="ascii",
    )
    first, second = read_rietan_reflections(control)
    assert first.hkl == (-1, 1, 0) and first.code == "-1" and first.line == 4
    assert first.integrated_Ical == 100000 and first.multiplicity == 2
    assert second.hkl == (1, 1, 0) and second.integrated_Ical == 25500
