"""FastAPI server for the local embedding API."""
import logging
import os
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from auth import verify_api_key, verify_signed_request
from config import Config
from embed import generate_embedding, generate_embeddings, initialize_embedding_engine
from models import list_presets
from models.loader import ModelLoader

os.makedirs("/app/logs", exist_ok=True)

file_handler = RotatingFileHandler(
    "/app/logs/local-embedding-api.log",
    maxBytes=10 * 1024 * 1024,
    backupCount=5,
)
file_handler.setLevel(getattr(logging, Config.LOG_LEVEL.upper()))
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
)

console_handler = logging.StreamHandler()
console_handler.setLevel(getattr(logging, Config.LOG_LEVEL.upper()))
console_handler.setFormatter(
    logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
)

logging.basicConfig(level=getattr(logging, Config.LOG_LEVEL.upper()), handlers=[file_handler, console_handler])
logger = logging.getLogger(__name__)

model_loader: Optional[ModelLoader] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_loader
    logger.info("Starting local embedding API")

    try:
        Config.validate_configuration()
    except ValueError as exc:
        logger.error("Configuration validation failed: %s", exc)
        raise

    profile = Config.get_profile()
    try:
        model_loader = ModelLoader(profile, device=Config.DEVICE)
        model_loader.load_model()
        logger.info(
            "Loaded preset=%s hf_id=%s dimensions=%s",
            profile.preset_id,
            profile.hf_id,
            model_loader.get_dimensions(),
        )
        initialize_embedding_engine(model_loader)
    except Exception as exc:
        logger.error("Failed to load model at startup: %s", exc, exc_info=True)
        model_loader = None
        raise

    yield
    logger.info("Shutting down local embedding API")


app = FastAPI(
    title="Local Embedding API",
    description="Self-hosted text embedding service with declarative model presets",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmbedRequest(BaseModel):
    text: str = Field(..., description="Text to embed")
    input_role: Optional[Literal["query", "document"]] = Field(
        default=None,
        description="Optional input role for presets that define query/document encode profiles",
    )


class EmbeddingsRequest(BaseModel):
    texts: List[str] = Field(..., description="Texts to embed")
    input_role: Optional[Literal["query", "document"]] = Field(
        default=None,
        description="Optional input role for presets that define query/document encode profiles",
    )


class EmbedResponse(BaseModel):
    embedding: List[float]
    dimensions: int
    model: str
    preset: str


class EmbeddingsResponse(BaseModel):
    embeddings: List[List[float]]
    dimensions: int
    model: str
    preset: str


class ModelInfoResponse(BaseModel):
    preset: str
    model_name: str
    dimensions: int
    device: str
    loaded: bool
    cpu_tier: str
    min_ram_gb: int
    supports_input_roles: bool
    input_roles: List[str]
    encode_defaults: dict


class ModelsResponse(BaseModel):
    active_preset: str
    presets: List[dict]


def _auth_dependency():
    return verify_signed_request if Config.USE_SIGNED_AUTH else verify_api_key


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": model_loader.is_loaded() if model_loader else False,
        "preset": Config.PRESET_ID,
    }


@app.get("/models", response_model=ModelsResponse)
async def get_models(verified: bool = Depends(_auth_dependency())):
    return ModelsResponse(
        active_preset=Config.PRESET_ID,
        presets=[preset.public_metadata() for preset in list_presets(Config.CATALOG_PATH)],
    )


@app.get("/model", response_model=ModelInfoResponse)
async def get_model_info(verified: bool = Depends(_auth_dependency())):
    if not model_loader:
        raise HTTPException(status_code=503, detail="Model loader not initialized")

    profile = Config.get_profile()
    return ModelInfoResponse(
        preset=profile.preset_id,
        model_name=model_loader.get_model_name(),
        dimensions=model_loader.get_dimensions(),
        device=Config.DEVICE,
        loaded=model_loader.is_loaded(),
        cpu_tier=profile.cpu_tier,
        min_ram_gb=profile.min_ram_gb,
        supports_input_roles=bool(profile.input_roles),
        input_roles=sorted(profile.input_roles.keys()),
        encode_defaults=profile.encode,
    )


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest, verified: bool = Depends(_auth_dependency())):
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        embedding = generate_embedding(request.text, input_role=request.input_role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Error generating embedding: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {exc}") from exc

    return EmbedResponse(
        embedding=embedding,
        dimensions=model_loader.get_dimensions(),
        model=model_loader.get_model_name(),
        preset=model_loader.get_preset_id(),
    )


@app.post("/embeddings", response_model=EmbeddingsResponse)
async def embeddings(request: EmbeddingsRequest, verified: bool = Depends(_auth_dependency())):
    if not model_loader or not model_loader.is_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        vectors = generate_embeddings(request.texts, input_role=request.input_role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Error generating embeddings: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {exc}") from exc

    return EmbeddingsResponse(
        embeddings=vectors,
        dimensions=model_loader.get_dimensions(),
        model=model_loader.get_model_name(),
        preset=model_loader.get_preset_id(),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=Config.HOST, port=Config.PORT)
