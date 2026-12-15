from setuptools import setup

setup_kwargs = {
    'name': 'pypermut',
    'version': '0.3.0',
    'description': 'Python package for permutation tests, for statistics and machine learning',
    'long_description': 'Python package for permutation tests, for statistics and machine learning',
    'author': 'Quentin Barthelemy',
    'url': 'https://github.com/qbarthelemy/PyPermut',
    'packages': ['pypermut'],
    'platforms': 'any',
    'python_requires': '>=3.11',
    'install_requires': [
        'matplotlib',
        'numpy>=2.0.0',
        'scipy>=1.17.0',
    ],
    'extras_require': {
        'docs': [
            'sphinx',
            'sphinx-gallery',
            'numpydoc',
            'scikit-learn',
        ],
        'tests': [
            'flake8',
            'pytest',
        ],
    },
}


setup(**setup_kwargs)
