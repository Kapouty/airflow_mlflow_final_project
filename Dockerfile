FROM apache/airflow:2.8.1-python3.10

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements.txt /requirements.txt

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir \
    torch==2.1.2 \
    torchvision==0.16.2 \
 && pip install --no-cache-dir \
    ultralytics==8.1.9 \
 && pip install --no-cache-dir -r /requirements.txt
