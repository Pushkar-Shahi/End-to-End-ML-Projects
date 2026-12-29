from setuptools import find_packages, setup

with open("requirements.txt", encoding="utf-8") as stream:
    requirements = [line.strip() for line in stream if line.strip()]

setup(
    name="mlproject",
    version="0.1.0",
    packages=find_packages(),
    install_requires=requirements,
    python_requires=">=3.12",
)
