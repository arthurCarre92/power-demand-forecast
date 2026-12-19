FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY config ./config

# data/, reports/ and models/ are mounted as volumes
ENTRYPOINT ["python", "-m", "power_forecast"]
CMD ["all"]
