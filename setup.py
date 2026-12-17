#!/usr/bin/env python3
# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import sys

from setuptools import Extension, find_packages, setup


if sys.version_info < (3, 6):
    sys.exit("Sorry, Python >= 3.6 is required for fairseq.")


if sys.platform == "darwin":
    extra_compile_args = ["-stdlib=libc++", "-O3"]
else:
    extra_compile_args = ["-std=c++11", "-O3"]


class NumpyExtension(Extension):
    """Source: https://stackoverflow.com/a/54128391"""

    def __init__(self, *args, **kwargs):
        self.__include_dirs = []
        super().__init__(*args, **kwargs)

    @property
    def include_dirs(self):
        import numpy

        return self.__include_dirs + [numpy.get_include()]

    @include_dirs.setter
    def include_dirs(self, dirs):
        self.__include_dirs = dirs


setup(
    name="fairseq",
    version="0.10.2",
    description="fairseq 0.10.2, reduced to the parts needed for DCA and JCA",
    url="https://github.com/pytorch/fairseq",
    classifiers=[
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.6",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    setup_requires=["cython", "numpy", "setuptools>=18.0"],
    install_requires=[
        "cffi",
        "cython",
        "dataclasses",
        "hydra-core",
        "numpy",
        "regex",
        "sacrebleu>=1.4.12",
        "torch",
        "tqdm",
    ],
    packages=find_packages(include=["fairseq", "fairseq.*", "fairseq_cli"]),
    ext_modules=[
        Extension(
            "fairseq.libbleu",
            sources=["fairseq/clib/libbleu/libbleu.cpp", "fairseq/clib/libbleu/module.cpp"],
            extra_compile_args=extra_compile_args,
        ),
        NumpyExtension(
            "fairseq.data.data_utils_fast",
            sources=["fairseq/data/data_utils_fast.pyx"],
            language="c++",
            extra_compile_args=extra_compile_args,
        ),
    ],
    entry_points={
        "console_scripts": [
            "fairseq-generate = fairseq_cli.generate:cli_main",
            "fairseq-preprocess = fairseq_cli.preprocess:cli_main",
            "fairseq-train = fairseq_cli.train:cli_main",
        ],
    },
    zip_safe=False,
)
