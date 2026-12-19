FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=7860

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY config.yaml config.py ./
COPY web_app ./web_app
COPY classifier ./classifier
COPY embeddings ./embeddings
COPY vector_db ./vector_db
COPY llm ./llm
COPY models ./models
COPY data ./data

# GitHub repo omits the 308MB safetensors weights; fetch them from HF Space repo if absent.
RUN if [ ! -f /app/models/adaptive_rag_flan_t5_small/model.safetensors ]; then \
      python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='argho001/UniAssist', repo_type='space', filename='models/adaptive_rag_flan_t5_small/model.safetensors', local_dir='/app')"; \
    fi

RUN mkdir -p /app/data/cache /app/data/index

EXPOSE 7860

CMD ["sh", "-c", "uvicorn web_app.app:app --host 0.0.0.0 --port ${PORT}"]
