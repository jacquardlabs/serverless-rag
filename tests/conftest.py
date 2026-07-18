import urllib.request
from pathlib import Path

import pytest

MODEL_CACHE = Path(__file__).resolve().parents[1] / ".model_cache"
BASE_URL = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/main"
FILES = {
    "tokenizer.json": f"{BASE_URL}/tokenizer.json",
    "model_int8.onnx": f"{BASE_URL}/onnx/model_int8.onnx",
}


@pytest.fixture(scope="session")
def bge_model_files() -> dict[str, Path]:
    MODEL_CACHE.mkdir(exist_ok=True)
    paths = {}
    for name, url in FILES.items():
        path = MODEL_CACHE / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths
