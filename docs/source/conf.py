# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib.metadata import PackageNotFoundError, version as pkg_version

# -- Project information -----------------------------------------------------

project = "boolmore"
copyright = "2025, Kyu Hyong Park, Jordan C. Rozum, Réka Albert"
author = "Kyu Hyong Park, Jordan C. Rozum, Réka Albert"

try:
    release = pkg_version("boolmore")
except PackageNotFoundError:  # pragma: no cover
    release = "0.0.0+unknown"
version = release

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.intersphinx",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
]

templates_path = ["_templates"]
exclude_patterns = []

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
