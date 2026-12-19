FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src
COPY scripts ./scripts
COPY data ./data

RUN uv pip install --system --no-cache .

EXPOSE 8501
CMD ["streamlit", "run", "src/fireline/viz/dashboard.py"]
