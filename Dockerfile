FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends make libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check
COPY . .
RUN useradd -m researcher && chown -R researcher:researcher /app
USER researcher
ENV HOST_BIND=0.0.0.0
RUN make all
EXPOSE 8000 8501
CMD ["make","api"]
