FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends g++ make && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN make all && pip install --no-cache-dir pytest numpy

CMD ["sh", "-c", "make test && make bench && PYTHONPATH=python pytest -v"]
