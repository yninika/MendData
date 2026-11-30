"""Packaging script for MendData (TestPyPI / PyPI)."""

from pathlib import Path

from setuptools import find_packages, setup

# Keep the version in sync with MendData/__init__.py. TestPyPI and PyPI reject
# re-uploads of the same version, so bump it before every new upload.
VERSION = "0.1.0"

README = Path(__file__).parent / "README.md"
LONG_DESCRIPTION = README.read_text(encoding="utf-8") if README.exists() else ""

setup(
    name="menddata",  # [fill in] confirm this name is free on pypi.org and test.pypi.org
    version=VERSION,
    description=(
        "A beginner-friendly data cleaning library for pandas: scan, fix, "
        "score and explain every change in plain English."
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="Group 4 (DS2C): Ferolino, Coniendo, Jusol, Obrador",
    author_email="ferolino.analynica23@gmail.com",  # [fill in] a contact email
    url="https://github.com/yninika/MendData",
    license="MIT",
    packages=find_packages(exclude=("tests", "tests.*")),
    python_requires=">=3.9",
    install_requires=["pandas", "numpy"],
    extras_require={"dev": ["pytest"]},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Education",
        "Topic :: Scientific/Engineering",
    ],
)

