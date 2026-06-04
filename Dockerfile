# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

ARG INSTALL_EXTRAS=ml
ARG DEBIAN_MIRROR=deb.debian.org

WORKDIR /app

COPY pyproject.toml README.md /app/

RUN set -eux; \
  if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
    sed -i "s|http://deb.debian.org|https://${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
  fi; \
  apt-get -o Acquire::Retries=5 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 update \
  && apt-get install -y --no-install-recommends \
    libexpat1 \
    libstdc++6 \
    libgomp1 \
    libjpeg62-turbo \
    libopenjp2-7 \
  && rm -rf /var/lib/apt/lists/*

COPY app /app/app
COPY config /app/config

RUN --mount=type=cache,target=/root/.cache/pip \
  pip install --upgrade pip \
  && pip install ".[${INSTALL_EXTRAS}]"
