"""Load and validate embedding model presets from catalog.yaml."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)

CATALOG_PATH = Path(__file__).resolve().parent / "catalog.yaml"
PRESET_DIM_SUFFIX = re.compile(r":(\d+)$")


@dataclass(frozen=True)
class PresetProfile:
    """Resolved preset configuration for model load and encode."""

    preset_id: str
    hf_id: str
    dimensions: int
    description: str = ""
    cpu_tier: str = "viable"
    min_ram_gb: int = 4
    license: str = ""
    mteb: Dict[str, Any] = field(default_factory=dict)
    mrl: Optional[Dict[str, int]] = None
    min_sentence_transformers: Optional[str] = None
    min_transformers: Optional[str] = None
    load: Dict[str, Any] = field(default_factory=dict)
    encode: Dict[str, Any] = field(default_factory=dict)
    input_roles: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    device: str = "cpu"
    cache_dir: str = "/app/models"

    def resolve_encode_kwargs(self, input_role: Optional[str] = None) -> Dict[str, Any]:
        """Merge base encode kwargs with optional input role overrides."""
        kwargs = dict(self.encode)
        if input_role:
            role_key = input_role.strip().lower()
            role_overrides = self.input_roles.get(role_key)
            if role_overrides is None:
                valid = ", ".join(sorted(self.input_roles)) if self.input_roles else "(none)"
                raise ValueError(
                    f"Unknown input_role {input_role!r} for preset {self.preset_id!r}. "
                    f"Valid roles: {valid}"
                )
            kwargs.update(role_overrides)
        return kwargs

    def public_metadata(self) -> Dict[str, Any]:
        """Metadata safe to expose via GET /models."""
        return {
            "id": self.preset_id,
            "hf_id": self.hf_id,
            "dimensions": self.dimensions,
            "description": self.description,
            "cpu_tier": self.cpu_tier,
            "min_ram_gb": self.min_ram_gb,
            "license": self.license,
            "mteb": self.mteb,
            "mrl": self.mrl,
            "supports_input_roles": bool(self.input_roles),
            "input_roles": sorted(self.input_roles.keys()),
        }


def _parse_version(version_str: str) -> tuple:
    parts = []
    for piece in version_str.strip().split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _check_min_version(package_name: str, minimum: Optional[str], preset_id: str) -> None:
    if not minimum:
        return
    try:
        installed = pkg_version(package_name)
    except Exception as exc:
        raise ValueError(
            f"Preset {preset_id!r} requires {package_name}>={minimum}, "
            f"but the package is not installed: {exc}"
        ) from exc
    if _parse_version(installed) < _parse_version(minimum):
        raise ValueError(
            f"Preset {preset_id!r} requires {package_name}>={minimum}, "
            f"but {installed} is installed."
        )


def _validate_preset_id_suffix(preset_id: str, dimensions: int) -> None:
    match = PRESET_DIM_SUFFIX.search(preset_id)
    if match and int(match.group(1)) != dimensions:
        raise ValueError(
            f"Preset {preset_id!r} declares dimensions={dimensions}, "
            f"but the :suffix implies {match.group(1)}."
        )


def _merge_defaults(defaults: Dict[str, Any], preset: Dict[str, Any], preset_id: str) -> PresetProfile:
    dimensions = int(preset["dimensions"])
    _validate_preset_id_suffix(preset_id, dimensions)

    mrl = preset.get("mrl")
    truncate_dim = preset.get("load", {}).get("truncate_dim")
    if mrl:
        min_dim = int(mrl["min"])
        max_dim = int(mrl["max"])
        if not (min_dim <= dimensions <= max_dim):
            raise ValueError(
                f"Preset {preset_id!r}: dimensions={dimensions} outside mrl range "
                f"[{min_dim}, {max_dim}]"
            )
        if truncate_dim is not None and int(truncate_dim) != dimensions:
            raise ValueError(
                f"Preset {preset_id!r}: load.truncate_dim={truncate_dim} must match dimensions={dimensions}"
            )

    profile = PresetProfile(
        preset_id=preset_id,
        hf_id=preset["hf_id"],
        dimensions=dimensions,
        description=preset.get("description", ""),
        cpu_tier=preset.get("cpu_tier", "viable"),
        min_ram_gb=int(preset.get("min_ram_gb", defaults.get("min_ram_gb", 4))),
        license=preset.get("license", ""),
        mteb=dict(preset.get("mteb", {})),
        mrl=dict(mrl) if mrl else None,
        min_sentence_transformers=preset.get("min_sentence_transformers"),
        min_transformers=preset.get("min_transformers"),
        load=dict(preset.get("load", {})),
        encode={
            "normalize_embeddings": defaults.get("normalize_embeddings", True),
            "batch_size": defaults.get("batch_size", 32),
            **preset.get("encode", {}),
        },
        input_roles={
            role: dict(values)
            for role, values in preset.get("input_roles", {}).items()
        },
        device=defaults.get("device", "cpu"),
        cache_dir=defaults.get("cache_dir", "/app/models"),
    )

    return profile


@lru_cache(maxsize=1)
def load_catalog(catalog_path: Optional[str] = None) -> Dict[str, PresetProfile]:
    """Load preset catalog from YAML."""
    path = Path(catalog_path) if catalog_path else CATALOG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Catalog not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not raw or "presets" not in raw:
        raise ValueError(f"Invalid catalog: missing presets in {path}")

    defaults = raw.get("defaults", {})
    profiles: Dict[str, PresetProfile] = {}
    for preset_id, preset in raw["presets"].items():
        profiles[preset_id] = _merge_defaults(defaults, preset, preset_id)

    logger.info("Loaded %d preset(s) from %s", len(profiles), path)
    return profiles


def get_preset(preset_id: str, catalog_path: Optional[str] = None) -> PresetProfile:
    """Return a preset profile by id."""
    catalog = load_catalog(catalog_path)
    if preset_id not in catalog:
        valid = ", ".join(sorted(catalog))
        raise ValueError(f"Unknown preset {preset_id!r}. Valid presets: {valid}")
    profile = catalog[preset_id]
    _check_min_version("sentence-transformers", profile.min_sentence_transformers, preset_id)
    _check_min_version("transformers", profile.min_transformers, preset_id)
    return profile


def list_presets(catalog_path: Optional[str] = None) -> List[PresetProfile]:
    """Return all presets sorted by id."""
    catalog = load_catalog(catalog_path)
    return [catalog[key] for key in sorted(catalog)]
