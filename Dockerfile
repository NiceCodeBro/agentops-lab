FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache --link-mode copy

ARG AGENTOPS_COMMIT_SHA
ENV AGENTOPS_COMMIT_SHA=${AGENTOPS_COMMIT_SHA}

USER 10001:10001
EXPOSE 8080
CMD ["/app/.venv/bin/uvicorn", "agentops_lab.server:app", "--host", "0.0.0.0", "--port", "8080"]
