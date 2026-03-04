FROM python:3.12-slim

# Устанавливаем системные зависимости для sentence-transformers, chromadb и git
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Папка для персистентного хранения ChromaDB монтируется снаружи
VOLUME ["/app/chroma_db"]

# Папка с корпусом знаний монтируется снаружи
VOLUME ["/app/knowledge"]

CMD ["python", "main.py"]
