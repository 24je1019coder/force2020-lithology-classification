# Runs the lithology prediction CLI. Build after `python src/train.py` has written models/.
#   docker build -t force2020-litho .
#   docker run --rm -v "$PWD/data:/app/data" force2020-litho \
#       --input data/raw/hidden_test.csv --well "16/2-7" --out data/pred_16_2-7.csv
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-predict.txt .
RUN pip install --no-cache-dir -r requirements-predict.txt

COPY src/common.py src/prepare.py src/predict.py src/
COPY models/ models/

RUN useradd --create-home app && chown -R app /app
USER app

ENTRYPOINT ["python", "src/predict.py"]
