import ipaddress
import os
import socket
from io import BytesIO
from urllib.parse import urlsplit
import pickle
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import urllib3
from PIL import Image, UnidentifiedImageError
from scipy import sparse
from torch import nn
from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor, CLIPModel

from preprocess import TEXT_COLS, preprocess_frame, tagged_text
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


class Card(BaseModel):
    name: str
    description: str
    model: str
    type_prefix: str
    vendor: str
    url: str
    image_url: str


def download_image(url):
    # Connect to the checked public address. Never follow redirects to a private host.
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return None
        https = parts.scheme == "https"
        port = parts.port or (443 if https else 80)
        addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
        ip = addresses[0][4][0]
        if not ipaddress.ip_address(ip).is_global:
            return None
        if https:
            pool = urllib3.HTTPSConnectionPool(ip, port, server_hostname=parts.hostname,
                                               assert_hostname=parts.hostname)
        else:
            pool = urllib3.HTTPConnectionPool(ip, port)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        with pool, pool.urlopen("GET", path, headers={"Host": parts.netloc, "User-Agent": "Mozilla/5.0"},
                                retries=False, redirect=False, preload_content=False,
                                timeout=urllib3.Timeout(connect=1, read=2)) as response:
            if response.status != 200:
                return None
            limit = 8 * 1024 * 1024
            data = response.read(limit + 1)
            if len(data) > limit:
                return None
        with Image.open(BytesIO(data)) as image:
            if min(image.size) >= 16 and image.width * image.height <= 20_000_000:
                return image.convert("RGB")
    except (OSError, ValueError, urllib3.exceptions.HTTPError, Image.DecompressionBombError,
            UnidentifiedImageError):
        pass
    return None


def load_heads():
    with (ARTIFACTS / "best_model.pkl").open("rb") as file:
        best = pickle.load(file)
    with (ARTIFACTS / "baseline_bundle.pkl").open("rb") as file:
        baseline = pickle.load(file)
    classes = best["label_encoder"].classes_
    if not np.array_equal(classes, baseline["label_encoder"].classes_):
        raise ValueError("Class order differs between checkpoints")
    if not set(classes).issubset(pd.read_csv(ROOT / "tree.csv").category_ind):
        raise ValueError("Model predicts unknown categories")
    head = nn.Sequential(nn.BatchNorm1d(best["input_dim"]), nn.Linear(best["input_dim"], 512),
                         nn.GELU(), nn.Dropout(0.3), nn.Linear(512, len(classes)))
    head.load_state_dict({k.removeprefix("net."): v for k, v in best["model_state_dict"].items()})
    return best, head.eval(), baseline


@torch.inference_mode()
def image_vector(state, image):
    pixels = state.processor(images=image, return_tensors="pt").pixel_values
    pooled = state.vision.vision_model(pixel_values=pixels).pooler_output
    vector = state.vision.visual_projection(pooled)
    return nn.functional.normalize(vector, dim=-1).numpy()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    state.best, state.head, state.baseline = load_heads()
    text_model = state.best["text_model"]
    image_model = state.best["image_model"]
    if os.environ.get("ENCODERS_DIR"):
        directory = Path(os.environ["ENCODERS_DIR"])
        text_model, image_model = directory / "rubert", directory / "clip"
    state.tokenizer = AutoTokenizer.from_pretrained(text_model)
    state.text = AutoModel.from_pretrained(text_model).eval()
    state.processor = CLIPImageProcessor.from_pretrained(image_model)
    state.vision = CLIPModel.from_pretrained(image_model).eval()
    state.white = image_vector(state, Image.new("RGB", (224, 224), "white"))
    with ThreadPoolExecutor(max_workers=4) as state.downloads:
        yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@torch.inference_mode()
def classify(state, frame, features):
    mlp = state.head(torch.from_numpy(features)).softmax(dim=1).numpy()
    matrix = sparse.hstack([vec.transform(frame[col]) for col, vec in
                            state.baseline["vectorizers"].values()], format="csr")
    model = state.baseline["model"]
    url = np.zeros_like(mlp)
    url[:, model.classes_] = model.predict_proba(matrix)
    alpha = state.best["best_alpha_mlp"]
    codes = (alpha * mlp + (1 - alpha) * url).argmax(axis=1)
    return state.best["label_encoder"].inverse_transform(codes)


@app.post("/predict")
@torch.inference_mode()
def predict(card: Card):
    state = app.state
    frame = preprocess_frame(pd.DataFrame([card.model_dump()]))
    batch = state.tokenizer(tagged_text(frame).tolist(), truncation=True, max_length=128,
                            return_tensors="pt")
    text = nn.functional.normalize(state.text(**batch).last_hidden_state[:, 0], dim=-1).numpy()
    image = None
    if frame.image_url.iat[0]:
        pending = state.downloads.submit(download_image, frame.image_url.iat[0])
        try:
            image = pending.result(timeout=3)
        except TimeoutError:
            pending.cancel()
    visual = state.white if image is None else image_vector(state, image)
    flags = [[image is not None, *(bool(frame[col].iat[0]) for col in TEXT_COLS)]]
    features = np.hstack([text, flags, visual]).astype(np.float32)
    return {"category_ind": int(classify(state, frame, features)[0])}
