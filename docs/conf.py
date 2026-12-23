"""Configuration for the NRSS-XRD API guide."""

project = "NRSS-XRD"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.autosummary", "sphinx.ext.napoleon"]
autodoc_typehints = "description"
autosummary_generate = True
exclude_patterns = ["_build"]
html_theme = "alabaster"
