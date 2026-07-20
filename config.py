"""Configuration for the local embedding API."""
import logging
import os

from models.catalog import PresetProfile, get_preset

logger = logging.getLogger(__name__)

DEFAULT_PRESET = "multilingual-e5-small"


class Config:
    """Service configuration loaded from environment variables."""

    PRESET_ID = os.getenv("EMBEDDING_PRESET", DEFAULT_PRESET)
    DEVICE = os.getenv("EMBEDDING_DEVICE") or os.getenv("EmbeddingService__Device", "cpu")
    HOST = os.getenv("EMBEDDING_HOST") or os.getenv("EmbeddingService__Host", "0.0.0.0")
    PORT = int(os.getenv("EMBEDDING_PORT") or os.getenv("EmbeddingService__Port", "8000"))
    LOG_LEVEL = os.getenv("EMBEDDING_LOG_LEVEL") or os.getenv("EmbeddingService__LogLevel", "INFO")
    MODEL_CACHE_DIR = os.getenv("EMBEDDING_MODEL_CACHE_DIR") or os.getenv(
        "EmbeddingService__ModelCacheDir", "/app/models"
    )
    CATALOG_PATH = os.getenv("EMBEDDING_CATALOG_PATH")

    API_KEY = os.getenv("EMBEDDING_API_KEY") or os.getenv("EmbeddingService__ApiKey", "")
    REQUIRE_API_KEY = (
        os.getenv("EMBEDDING_REQUIRE_AUTH") or os.getenv("EmbeddingService__RequireApiKey", "false")
    ).lower() == "true"
    PUBLIC_KEY = (
        os.getenv("EMBEDDING_HMAC_SECRET")
        or os.getenv("EmbeddingService__HmacSecret")
        or os.getenv("EMBEDDING_HMAC_SECRET", "")
    )
    USE_SIGNED_AUTH = (
        os.getenv("EMBEDDING_USE_SIGNED_AUTH") or os.getenv("EmbeddingService__UseSignedAuth", "false")
    ).lower() == "true"

    _profile: PresetProfile | None = None

    @classmethod
    def get_profile(cls) -> PresetProfile:
        if cls._profile is None:
            profile = get_preset(cls.PRESET_ID, cls.CATALOG_PATH)
            cls._profile = PresetProfile(
                preset_id=profile.preset_id,
                hf_id=profile.hf_id,
                dimensions=profile.dimensions,
                description=profile.description,
                cpu_tier=profile.cpu_tier,
                min_ram_gb=profile.min_ram_gb,
                license=profile.license,
                mteb=profile.mteb,
                mrl=profile.mrl,
                min_sentence_transformers=profile.min_sentence_transformers,
                min_transformers=profile.min_transformers,
                load=profile.load,
                encode=profile.encode,
                input_roles=profile.input_roles,
                device=cls.DEVICE,
                cache_dir=cls.MODEL_CACHE_DIR,
            )
        return cls._profile

    @classmethod
    def validate_configuration(cls) -> None:
        cls.get_profile()

        if cls.USE_SIGNED_AUTH and not cls.PUBLIC_KEY:
            raise ValueError(
                "EMBEDDING_USE_SIGNED_AUTH is true but EMBEDDING_HMAC_SECRET is not set. "
                "Either disable signed auth or provide a shared secret."
            )

        if cls.USE_SIGNED_AUTH:
            logger.info("Signed authentication ENABLED")
        elif cls.REQUIRE_API_KEY:
            logger.info("API key authentication ENABLED")
        else:
            logger.warning("Authentication DISABLED")

        logger.info("Active preset: %s", cls.PRESET_ID)
