"""Build optional Cython extensions for boolmore."""

from __future__ import annotations

from setuptools import Extension, setup

try:
    from Cython.Build import cythonize
except ImportError:
    import warnings

    warnings.warn(
        "Cython is not installed; building boolmore without optional "
        "extensions (_get_uni_rr, _ldoi_closure). Pure-Python fallbacks "
        "will be used. Install Cython (and a C compiler) and reinstall "
        "boolmore for faster get_uni_rr / LDOI kernels. "
        "See the Install section of the README.",
        UserWarning,
        stacklevel=1,
    )
    print(
        "WARNING: Cython not found — skipping optional boolmore "
        "extensions (_get_uni_rr, _ldoi_closure). "
        "Install with: pip install Cython  then reinstall boolmore."
    )
    ext_modules = []
else:
    ext_modules = cythonize(
        [
            Extension(
                "boolmore._get_uni_rr",
                sources=["src/boolmore/_get_uni_rr.pyx"],
            ),
            Extension(
                "boolmore._ldoi_closure",
                sources=["src/boolmore/_ldoi_closure.pyx"],
            ),
        ],
        language_level=3,
    )

setup(ext_modules=ext_modules)
