FROM python:3.13-slim
WORKDIR /app
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_XET=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('cointegrated/rubert-tiny2', revision='e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae', allow_patterns=['config.json','model.safetensors','tokenizer*.json','special_tokens_map.json','vocab.txt'], local_dir='/opt/encoders/rubert'); snapshot_download('openai/clip-vit-base-patch32', revision='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268', allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin'], local_dir='/opt/encoders/clip')"
ENV HF_HUB_OFFLINE=1 ENCODERS_DIR=/opt/encoders
COPY app.py preprocess.py tree.csv ./
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
