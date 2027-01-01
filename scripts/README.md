# Repository scripts

| Purpose | Commands | Inputs and support |
| --- | --- | --- |
| Execute and publish tutorials | `run_tutorials.py` | Maintained. Install the tutorials extra and add md for lesson 08. See the [tutorial guide](../docs/tutorials.rst). |
| Verify panel, layer and spectral controls | `check_panel_scaling.py`, `check_layer_fields.py`, `check_spectral_screen.py` | Development controls. Inspect each script's arguments and use NumPy unless a CUDA check is requested. |
| Check coherence, termination and azimuth calculations | `check_sp2_*.py`, `check_optical_edits.py`, `check_axial_pairs.py`, `check_texture.py` | Development controls. Some cases use a private fixture or explicit CUDA setup. |
| Replay P3HT and pgBTTT studies | `check_p3ht*.py`, `check_pgbttt*.py` | Optional study analyses. Supply the cited structure, spectra or trajectory inputs with permission to use them. The teaching examples use synthetic inputs. |
| Measure resource use and qualify recipes | `qualify_*.py`, `screen_*.py`, `run_*campaign.py`, `run_fc_qualification.py`, `run_born_recovery.sh`, `check_born*.py`, `cuda_*trace*` | Maintainer tools for allocated hosts and devices. Inspect workspace, CUDA and fixture arguments before launching. See the [performance guide](../docs/performance.rst). |
