"""Repository-relative configuration."""
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
def load_config():
    return yaml.safe_load((ROOT / "configs/data_config.yaml").read_text())
