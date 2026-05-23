FROM python:3.12-slim

# Keep Python output unbuffered and avoid writing .pyc files.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Create an unprivileged runtime user.
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser --create-home --shell /usr/sbin/nologin appuser

# Copy only packaging metadata first for better build caching.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Install the project package (src-layout) and all runtime dependencies.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

# Ensure app files are owned by the runtime user.
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

# Run Streamlit app.
CMD ["streamlit", "run", "src/interest_rate_derivatives/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
