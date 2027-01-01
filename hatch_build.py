"""Put clean versions of the canonical tutorial notebooks in the wheel."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if version != "standard":
            return
        package = Path(self.root) / "src" / "NRSS_XRD"
        spec = spec_from_file_location("_nrss_xrd_notebook", package / "_notebook.py")
        notebooks = module_from_spec(spec)
        spec.loader.exec_module(notebooks)
        source = package / "data" / "tutorials"
        self._staging = TemporaryDirectory(prefix="nrss-xrd-wheel-")
        for name, assets in notebooks.lesson_assets(source).items():
            for asset in assets:
                if not (source / asset).is_file():
                    raise FileNotFoundError(f"{name} asset {asset}")
            document = json.loads((source / name).read_bytes())
            target = Path(self._staging.name) / name
            target.write_bytes(notebooks.notebook_bytes(notebooks.clean_notebook(document)))
            build_data["force_include"][str(target)] = f"NRSS_XRD/data/tutorials/{name}"

    def finalize(self, version, build_data, artifact_path):
        if version == "standard":
            self._staging.cleanup()
