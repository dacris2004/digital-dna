FROM python:3.12-slim
WORKDIR /app
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt && useradd --create-home --uid 10001 dna && mkdir /data && chown dna:dna /data
COPY *.py ./
COPY web ./web
USER dna
EXPOSE 8765
CMD ["python", "-c", "import uvicorn; from web_server import create_app; uvicorn.run(create_app('/data/world.sqlite3'),host='0.0.0.0',port=8765)"]
