"""Hides this machine's Tailscale addresses from a process that a test starts.

Python runs this file first when its folder is on PYTHONPATH (see child_env in
conftest.py). It imports nothing else, as some tests check which packages are missing.
"""

import sys
from importlib.machinery import PathFinder


class _WithoutTailscale:
    @staticmethod
    def find_spec(name, path=None, target=None):
        spec = PathFinder.find_spec(name, path) if name == "app.p2p.tailscale_address" else None
        if spec:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                module._find = lambda network: ""

            spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _WithoutTailscale)
