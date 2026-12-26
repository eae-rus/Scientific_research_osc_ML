"""Run DatasetManager smoke test with disposable local copies of its inputs."""
from contextlib import chdir
from pathlib import Path
import shutil
import tempfile

import pytest


def main():
    repo = Path(__file__).resolve().parents[1]
    test = "tests/integration/test_dataset_manager_integration.py"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        if root.is_relative_to(repo / "data"):
            raise ValueError("Choose a temporary directory outside data")
        for relative in (test, "data/ml_datasets/labeled_2025_12_03.csv",
                         "data/norm_coef_all_v1.4.csv"):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / relative, target)
        with chdir(root):
            return pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", test])


if __name__ == "__main__":
    raise SystemExit(main())
