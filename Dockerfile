FROM python:3.13-slim
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-default-groups --no-editable
RUN useradd --system app
USER app
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "agentic_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
