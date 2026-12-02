from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/v4"
DATA = ROOT / "data/v4"
LEGACY_MODELS = ROOT / "data/models"
LEGACY_PREPARED = ROOT / "data/prepared"


def display_path(path, root=ROOT):
    path = Path(path).absolute()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()
