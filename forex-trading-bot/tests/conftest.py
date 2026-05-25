import os
import sys


def pytest_configure(config):
    # Ensure the package source dir is importable during tests
    tests_dir = os.path.dirname(__file__)
    src_dir = os.path.abspath(os.path.join(tests_dir, "..", "src"))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
