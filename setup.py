from setuptools import setup, find_packages

setup(
    name="molego",
    version="0.1.0",
    description="MoLego: Interaction-driven Geometric Molecular World Model",
    author="DiffDynamic",
    python_requires=">=3.11",
    packages=find_packages(),
    install_requires=[
        "torch>=2.1.0",
        "torch-geometric>=2.4.0",
        "rdkit>=2023.9.1",
        "hydra-core>=1.3.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
    ],
    entry_points={
        "console_scripts": [
            "molego=scripts.main:main",
        ],
    },
)
