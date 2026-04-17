# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

ARG INSTALL_EXTRAS=ml

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY app /app/app

RUN --mount=type=cache,target=/root/.cache/pip \
  pip install --upgrade pip \
  && pip install ".[${INSTALL_EXTRAS}]"

COPY data /app/data
