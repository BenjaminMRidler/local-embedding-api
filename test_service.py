"""Smoke tests for the local embedding API."""
import math
import os
import sys

import requests

BASE_URL = os.getenv("EMBEDDING_TEST_BASE_URL", "http://localhost:8000")


def cosine_similarity(vec1, vec2):
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def test_health():
    response = requests.get(f"{BASE_URL}/health", timeout=30)
    response.raise_for_status()
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_loaded"] is True


def test_models():
    response = requests.get(f"{BASE_URL}/models", timeout=30)
    response.raise_for_status()
    payload = response.json()
    assert "presets" in payload
    assert len(payload["presets"]) >= 5
    assert payload["active_preset"]


def test_model_info():
    response = requests.get(f"{BASE_URL}/model", timeout=30)
    response.raise_for_status()
    payload = response.json()
    assert payload["loaded"] is True
    assert payload["dimensions"] > 0
    assert payload["preset"]


def test_single_embedding():
    response = requests.post(
        f"{BASE_URL}/embed",
        json={"text": "This is a test sentence for embedding generation."},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    assert len(payload["embedding"]) == payload["dimensions"]
    assert payload["preset"]


def test_batch_embeddings():
    texts = [
        "First sentence.",
        "Second sentence.",
        "Third sentence.",
    ]
    response = requests.post(f"{BASE_URL}/embeddings", json={"texts": texts}, timeout=60)
    response.raise_for_status()
    payload = response.json()
    assert len(payload["embeddings"]) == len(texts)


def test_deterministic_embedding():
    text = "Deterministic embedding test sentence."
    first = requests.post(f"{BASE_URL}/embed", json={"text": text}, timeout=60)
    second = requests.post(f"{BASE_URL}/embed", json={"text": text}, timeout=60)
    first.raise_for_status()
    second.raise_for_status()
    e1 = first.json()["embedding"]
    e2 = second.json()["embedding"]
    assert cosine_similarity(e1, e2) > 0.999


def main():
    tests = [
        test_health,
        test_models,
        test_model_info,
        test_single_embedding,
        test_batch_embeddings,
        test_deterministic_embedding,
    ]
    for test in tests:
        print(f"Running {test.__name__}...")
        test()
        print(f"  OK")
    print("All smoke tests passed.")


if __name__ == "__main__":
    try:
        main()
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Could not connect to {BASE_URL}. Is the service running?")
        sys.exit(1)
    except Exception as exc:
        print(f"TEST FAILURE: {exc}")
        sys.exit(1)
