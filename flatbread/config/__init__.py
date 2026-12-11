from pathlib import Path

from flatbread.config.service import ConfigService


DEFAULTS = ConfigService(".flatbread.json", Path(__file__).parent / "config.defaults.json")
