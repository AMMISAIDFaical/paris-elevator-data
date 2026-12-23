# Image that pulls the dataset into /data (mount a volume to keep it).
#   docker run --rm -v "$PWD/data:/data" ghcr.io/ammisaidfaical/paris-elevator-data
FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/AMMISAIDFaical/paris-elevator-data"
LABEL org.opencontainers.image.description="Pull Paris elevators/escalators real-time status (opendata.paris.fr) into a versioned raw store"
LABEL org.opencontainers.image.licenses="MIT"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-cache

ENV PATH="/app/.venv/bin:$PATH" \
    PARIS_ELEV_DATA_DIR=/data
VOLUME /data

ENTRYPOINT ["paris-elev-pull"]
