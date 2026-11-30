"""ModularML can be imported without PyTorch."""

import subprocess
import sys
from textwrap import dedent

import pytest


@pytest.mark.unit
def test_import_modularml_without_torch():
    code = dedent("""
        import sys
        from importlib.abc import MetaPathFinder

        class WithoutTorch(MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ModuleNotFoundError(f"No module named {fullname!r}")

        sys.meta_path.insert(0, WithoutTorch())
        import modularml
    """)
    result = subprocess.run(  # noqa: S603 - fixed code string, current interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
