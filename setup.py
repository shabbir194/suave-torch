from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="suave-torch",
    version="0.1.0",
    author="Shabbir",
    description="SUAVE: Sparse Uncertainty-Aware Vector Encoding — A novel LLM algorithm that solves hallucination at the architectural level",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/shabbir194/suave-torch",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
    ],
)
