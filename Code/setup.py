"""
Setup script for MNIST Custom Classifier project.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="mnist-custom-classifier",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Custom SVM and KNN implementations for MNIST digit classification",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/mnist-custom-classifier",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Education",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    keywords="machine-learning svm knn mnist classification computer-vision",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/mnist-custom-classifier/issues",
        "Source": "https://github.com/yourusername/mnist-custom-classifier",
        "Documentation": "https://github.com/yourusername/mnist-custom-classifier#readme",
    },
)
