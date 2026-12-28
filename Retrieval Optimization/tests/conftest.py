from pathlib import Path


def pytest_configure(config):
    if config.option.basetemp is None:
        folder = Path(__file__).resolve().parents[1] / "data"
        folder.mkdir(exist_ok=True)
        config.option.basetemp = str(folder / "pytest-current")
