"""Shared set-up for the tests. Run all tests from the project folder with:  python -m pytest -q tests_sparse"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope='session')
def fake_cache(tmp_path_factory):
    """A small folder of made-up features (50 images per class, 6 versions each)."""
    pytest.importorskip('torch')
    from data.fake_features import make_fake_cache
    folder = tmp_path_factory.mktemp('fake_cache')
    make_fake_cache(str(folder), images_per_class=50, test_images=20, separation=0.8)
    return str(folder)
