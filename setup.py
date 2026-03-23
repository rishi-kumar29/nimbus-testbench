import os
import subprocess
import sys
from pathlib import Path
import re
from setuptools import find_packages, setup


ROOT = Path(__file__).parent.resolve()


# def check_or_install_java17():
#     try:
#         java_version = subprocess.getoutput("java -version 2>&1")
#         if "17" not in java_version and "21" not in java_version:
#             print("⚠️ Java 17 or higher not found. Please install Java 17+ manually.")
#             sys.exit(1)
#         else:
#             print("✅ Using Java version:\n", java_version)
#     except Exception as e:
#         sys.exit(f"Failed to verify Java installation: {e}")


# check_or_install_java17()


def read_long_description() -> str:
    readme_path = ROOT / "readme.md"
    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8").strip()
        if content:
            return content
    # Fallback short description
    return "Nimbus SDK: models and testing utilities for ML/time-series analysis."


def read_requirements(requirements_file: str = "requirement.txt") -> list[str]:
    req_path = ROOT / requirements_file
    if not req_path.exists():
        return []
    requirements: list[str] = []
    for line in req_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Allow inline comments after packages
        line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
        if line:
            requirements.append(line)
    return requirements


def read_version() -> str:
    # Prefer a single source of truth if present
    version_file = ROOT / "models" / "mixture_of_experts" / "_version.py"
    if version_file.exists():
        text = version_file.read_text(encoding="utf-8")
        match = re.search(r"__version__\s*=\s*\"([^\"]+)\"", text)
        if match:
            return match.group(1)
    # Fallback
    return "0.1.0"


PACKAGE_NAME = "nimbus_testbench"


setup(
    name=PACKAGE_NAME,
    version=read_version(),
    description="Nimbus SDK: ML models, robustness testing, and analytics utilities",
    long_description=read_long_description(),
    long_description_content_type="text/markdown",
    url="https://example.com/nimbus_testbench",
    author="Nimbus Testbench Team",
    author_email="noreply@example.com",
    license="MIT",
    packages=find_packages(include=["models*", "testing*", "genai_evalkit*"]),
    include_package_data=True,
    package_data={
        "genai_evalkit.gaurdrails": ["*.txt"],
        "genai_evalkit.summerization_metrics": ["*.bin"],
    },
    install_requires=read_requirements(),
    python_requires=">=3.10",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    keywords="nimbus_testbench sdk machine-learning time-series robustness testing",
    project_urls={
        "Source": "https://example.com/nimbus_testbench",
        "Issues": "https://example.com/nimbus_testbench/issues",
    },
)
