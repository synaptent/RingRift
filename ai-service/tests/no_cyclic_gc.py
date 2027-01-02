"""Pytest plugin: run the tests with Python's cyclic garbage collector off.

Use it as `-p tests.no_cyclic_gc`. It is for commands whose tests parse every
Python file of the service. Each parse makes enough objects to start full
collections, which walk the whole imported app and find next to nothing to free.
"""

import gc


def pytest_collection_finish():
    gc.disable()
