# Build stage for React + Vite + TypeScript frontend + Python FastAPI backend
FROM node:22-slim AS web-builder
WORKDIR /web
COPY web/package*.json ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY configs ./configs
COPY src ./src
COPY scripts ./scripts
COPY --from=web-builder /web/dist ./web/dist
RUN uv pip install --system --no-cache .
EXPOSE 8000
CMD ["uvicorn", "fireline.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
