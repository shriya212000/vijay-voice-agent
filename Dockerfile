# Hugging Face Space (Docker): web page + Vijay voice agent in one container
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv

# Hugging Face runs Spaces as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/app/.venv/bin:$PATH \
    FASTEMBED_CACHE=/home/user/app/.cache/fastembed PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY --chown=user . .

# Open-source Piper voices (English "ryan", Hindi "rohan")
RUN mkdir -p voices && cd voices && \
    for v in en/en_US/ryan/medium/en_US-ryan-medium hi/hi_IN/rohan/medium/hi_IN-rohan-medium; do \
      n=$(basename $v); \
      curl -sfL -o $n.onnx      https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx && \
      curl -sfL -o $n.onnx.json https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx.json; \
    done

# Pre-download the speech detector and the multilingual search model at build time
RUN python agent.py download-files && python -c "import kb; kb.KnowledgeBase()"


CMD ["python", "agent.py", "start"]
