"""Configuration for the NRSS-XRD API guide."""

project = "NRSS-XRD"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon"]
autodoc_typehints = "description"
autosummary_generate = True
templates_path = ["_templates"]
exclude_patterns = ["_build"]
html_theme = "alabaster"


def _tutorial_links(app, docname, source):
    if docname == "tutorials":
        # GitHub resolves the source links. Sphinx copies the same files to
        # the generated site's download directory.
        import re

        source[0] = re.sub(
            r"`([^<]+) <(\.\./src/NRSS_XRD/data/tutorials/[^>]+)>`_",
            r":download:`\1 <\2>`",
            source[0],
        )


def setup(app):
    app.connect("source-read", _tutorial_links)
