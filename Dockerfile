FROM python:3.10-slim
WORKDIR /qc
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py *.html *.js *.json ./
COPY review-guide.md ./
RUN mkdir -p golden raw runtime
ENV QC_HOST=0.0.0.0 YOLO_CONFIG_DIR=/qc/runtime/yolo OPENBLAS_NUM_THREADS=1
CMD ["python","app.py"]


