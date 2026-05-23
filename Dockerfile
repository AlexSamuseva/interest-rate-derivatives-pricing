# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY docs ./docs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app


FROM base AS streamlit

USER appuser

EXPOSE 8501

CMD ["streamlit", "run", "src/interest_rate_derivatives/app.py", "--server.address=0.0.0.0", "--server.port=8501"]


FROM base AS report-build

USER root

# If quarto-cli in pip is not enough in your environment, replace this with a Quarto install step.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir quarto-cli matplotlib

WORKDIR /app/docs/reports

RUN quarto render "hull_white_swaption_pricing.qmd" --to html --output-dir /app/report-output \
    && find /app/report-output -name 'hull_white_swaption_pricing.html' -exec cp {} /app/report-output/index.html \;

FROM nginx:1.27-alpine AS report

COPY --from=report-build /app/report-output /usr/share/nginx/html

EXPOSE 80
