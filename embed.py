"""Core embedding generation logic."""
import logging
from typing import List, Optional

from models.catalog import PresetProfile
from models.loader import ModelLoader

logger = logging.getLogger(__name__)

_embedding_engine: Optional["EmbeddingEngine"] = None


class EmbeddingEngine:
    """Handles embedding generation for a loaded preset."""

    def __init__(self, model_loader: ModelLoader):
        self.model_loader = model_loader
        self.model = None
        self._initialized = False

    @property
    def profile(self) -> PresetProfile:
        return self.model_loader.profile

    def initialize(self) -> None:
        if self._initialized:
            return
        self.model = self.model_loader.get_model()
        self._initialized = True
        logger.info("Embedding engine initialized for preset=%s", self.profile.preset_id)

    def generate_embedding(self, text: str, input_role: Optional[str] = None) -> List[float]:
        if not self.model:
            self.initialize()

        if not text or not text.strip():
            logger.warning("Empty text provided, returning zero vector")
            return [0.0] * self.model_loader.get_dimensions()

        encode_kwargs = self.profile.resolve_encode_kwargs(input_role)
        encode_kwargs.setdefault("show_progress_bar", False)

        try:
            embedding = self.model.encode(text, **encode_kwargs)
            return embedding.tolist()
        except ValueError:
            raise
        except Exception as exc:
            logger.error("Error generating embedding: %s", exc, exc_info=True)
            raise

    def generate_embeddings(
        self, texts: List[str], input_role: Optional[str] = None
    ) -> List[List[float]]:
        if not self.model:
            self.initialize()

        if not texts:
            return []

        valid_texts = [text for text in texts if text and text.strip()]
        if not valid_texts:
            logger.warning("No valid texts provided, returning empty list")
            return []

        encode_kwargs = self.profile.resolve_encode_kwargs(input_role)
        encode_kwargs.setdefault("show_progress_bar", False)
        if "batch_size" not in encode_kwargs:
            encode_kwargs["batch_size"] = self.profile.encode.get("batch_size", 32)

        try:
            embeddings = self.model.encode(valid_texts, **encode_kwargs)
            return embeddings.tolist()
        except ValueError:
            raise
        except Exception as exc:
            logger.error("Error generating embeddings: %s", exc, exc_info=True)
            raise


def initialize_embedding_engine(model_loader: ModelLoader) -> None:
    global _embedding_engine
    _embedding_engine = EmbeddingEngine(model_loader)
    logger.info("Global embedding engine initialized")


def get_embedding_engine(model_loader: Optional[ModelLoader] = None) -> EmbeddingEngine:
    global _embedding_engine
    if model_loader is not None:
        return EmbeddingEngine(model_loader)
    if _embedding_engine is None:
        raise RuntimeError("Embedding engine is not initialized")
    return _embedding_engine


def generate_embedding(
    text: str,
    model_loader: Optional[ModelLoader] = None,
    input_role: Optional[str] = None,
) -> List[float]:
    engine = get_embedding_engine(model_loader)
    if not engine._initialized:
        engine.initialize()
    return engine.generate_embedding(text, input_role=input_role)


def generate_embeddings(
    texts: List[str],
    model_loader: Optional[ModelLoader] = None,
    input_role: Optional[str] = None,
) -> List[List[float]]:
    engine = get_embedding_engine(model_loader)
    if not engine._initialized:
        engine.initialize()
    return engine.generate_embeddings(texts, input_role=input_role)
