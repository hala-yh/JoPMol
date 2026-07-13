from setuptools import find_packages, setup

setup(
    name="jopmol",
    version="0.1.0",
    description="Jointly controlled molecular generation with gene, text, and property conditions",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=["blobfile", "numpy", "torch", "tqdm", "transformers"],
)
