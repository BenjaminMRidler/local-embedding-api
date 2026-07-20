"""Model loading for embedding generation."""
import logging
from typing import Any, Dict, Optional

from sentence_transformers import SentenceTransformer

from models.catalog import PresetProfile

logger = logging.getLogger(__name__)


class ModelLoader:
    """Loads and manages a sentence-transformers model for a preset profile."""

    def __init__(self, profile: PresetProfile, device: Optional[str] = None):
        self.profile = profile
        self.device = device or profile.device
        self.model: Optional[SentenceTransformer] = None
        self._loaded = False
        self._dimensions = profile.dimensions

    def load_model(self) -> None:
        if self._loaded:
            logger.info("Model already loaded")
            return

        load_cfg = dict(self.profile.load)
        truncate_dim = load_cfg.pop("truncate_dim", None)
        trust_remote_code = load_cfg.pop("trust_remote_code", False)
        tokenizer_kwargs = load_cfg.pop("tokenizer_kwargs", None)
        model_kwargs = load_cfg.pop("model_kwargs", None)

        if load_cfg:
            logger.warning("Ignoring unsupported load config keys: %s", sorted(load_cfg))

        st_kwargs: Dict[str, Any] = {
            "device": self.device,
            "cache_folder": self.profile.cache_dir,
        }
        if truncate_dim is not None:
            st_kwargs["truncate_dim"] = int(truncate_dim)
        if trust_remote_code:
            st_kwargs["trust_remote_code"] = True
        if tokenizer_kwargs:
            st_kwargs["tokenizer_kwargs"] = tokenizer_kwargs
        if model_kwargs:
            st_kwargs["model_kwargs"] = model_kwargs

        logger.info(
            "Loading preset=%s hf_id=%s device=%s cache_dir=%s",
            self.profile.preset_id,
            self.profile.hf_id,
            self.device,
            self.profile.cache_dir,
        )

        try:
            self.model = SentenceTransformer(self.profile.hf_id, **st_kwargs)
            self._probe_dimensions()
            self._loaded = True
            logger.info(
                "Model loaded preset=%s dimensions=%s",
                self.profile.preset_id,
                self._dimensions,
            )
        except Exception as exc:
            logger.error("Error loading model: %s", exc, exc_info=True)
            raise

    def _probe_dimensions(self) -> None:
        if not self.model:
            return
        try:
            probe = self.model.encode(
                "dimension probe",
                normalize_embeddings=self.profile.encode.get("normalize_embeddings", True),
                show_progress_bar=False,
            )
            actual_dims = len(probe)
            if actual_dims != self.profile.dimensions:
                raise ValueError(
                    f"Preset {self.profile.preset_id!r} expected dimensions="
                    f"{self.profile.dimensions}, probe returned {actual_dims}"
                )
            self._dimensions = actual_dims
        except ValueError:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to probe embedding dimensions (%s); using configured value %s",
                exc,
                self.profile.dimensions,
            )
            self._dimensions = self.profile.dimensions

    def get_model(self) -> SentenceTransformer:
        if not self._loaded:
            self.load_model()
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        return self.model

    def get_dimensions(self) -> int:
        return self._dimensions

    def get_model_name(self) -> str:
        return self.profile.hf_id

    def get_preset_id(self) -> str:
        return self.profile.preset_id

    def is_loaded(self) -> bool:
        return self._loaded
