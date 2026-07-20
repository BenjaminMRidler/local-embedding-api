"""Models package for the local embedding API."""
from .catalog import PresetProfile, get_preset, list_presets, load_catalog

__all__ = [
    "PresetProfile",
    "get_preset",
    "list_presets",
    "load_catalog",
]
