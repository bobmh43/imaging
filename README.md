# my_img_lib
`my_img_lib` is a python package that provides basic digital image processing functionalities. It follows the topics of Principles of Digital Image Processing - Fundamental Techniques by Burger and Burge and references the worksheets of HIPR of the University of Edinburgh ([link](https://homepages.inf.ed.ac.uk/rbf/HIPR2/index.htm)). The images used are also from HIPR.


## Package structure
my_img_lib/            
├─ filt.py \
├─ edges.py  \
└─ morph.py 

Details:
- filt (linear_filt and rank_filt)
- edges (various edge detection operators such as the Canny filter)
- morph (morphological operators)

## Installation
As of now, this project is not yet available on PyPI. Feel free to interact with it through the Development Setup outlined below.

## Development Setup
Clone this repo and install with pip (editable install):
```
git clone https://github.com/bobmh43/imaging.git
cd imaging
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```
Note that as of now, `pytest` is not used, so it does not appear in requirements-dev.txt

## A Primer on Packaging Practices
imaging/            ← contains setup.cfg, setup.py, .venv/\
├─ my_img_lib/      ← contains source code\
├─ setup.cfg \
├─ setup.py \
└─ .venv/

`imaging` is the project root (repository root, source tree, distribution project). `my_img_lib` is the package (python importable module).

This project does an editable installation of the `my_img_lib` package. When you run `pip install -e .`, setuptools creates an `*.egg-info` directory under the project root to store some lightweight metadata (for building source distributions and for editable installs). Pip then creates a `*.dist-info` directory under `/.venv`, which is crucial for pip uninstall and more importantly importlib.

The usual development lifecycle involves building a distribution, uploading it to PyPI and having users install the package from PyPI.
```
# ensure that you have pyproject.toml and setup.cfg and setup.py
cd <project>
pip install --upgrade build


# creates a source distribution (sdist) and a build distribution (wheel)
python -m build

# test local install
pip install dist/my_img_lib-0.1.0-py3-none-any.whl
python -c "import my_img_lib; print(my_img_lib.__version__)"

# upload to TestPyPI
python -m pip install --upgrade twine
python -m twine upload --repository testpypi dist/*
pip install -i https://test.pypi.org/simple/ my-img-lib

# publish to PyPI
python -m twine upload dist/*
```

    