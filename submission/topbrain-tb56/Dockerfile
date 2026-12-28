# Build from the repository root: docker build -f submission/topbrain-tb56/Dockerfile .
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /opt/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r user \
    && useradd -m --no-log-init -r -g user user

COPY submission/topbrain-tb56/requirements.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    torch==2.8.0+cu126 \
    -r /opt/app/requirements.txt

COPY src/arterytrace/__init__.py src/arterytrace/geometry.py /opt/app/arterytrace/
COPY submission/topbrain-tb56/*.py /opt/app/
USER user

RUN python -c "import inference, torch; assert torch.version.cuda == '12.6'"

ENTRYPOINT ["python", "main.py"]
