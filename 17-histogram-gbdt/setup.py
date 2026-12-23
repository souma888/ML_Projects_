import os
import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

openmp = os.environ.get("HISTGBDT_OPENMP", "1" if sys.platform != "darwin" else "0")
compile_args = []
link_args = []
if openmp == "1":
    if sys.platform == "win32":
        compile_args = ["/openmp"]
    else:
        compile_args = ["-fopenmp"]
        link_args = ["-fopenmp"]

setup(
    ext_modules=[
        Pybind11Extension(
            "histgbdt._core",
            ["src/bindings.cpp", "src/gbdt.cpp"],
            depends=["src/gbdt.hpp"],
            cxx_std=17,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]
)
