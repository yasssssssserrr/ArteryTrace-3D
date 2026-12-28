# Adds the grading step to the TB56 image. Build that one first, with submission/topbrain-tb56/test_run.ps1.
# Build from the repository root: docker build -f submission/topbrain-stenosis/Dockerfile .
FROM arterytrace-tb56:latest

COPY src/arterytrace/stenosis.py /opt/app/arterytrace/
COPY submission/topbrain-stenosis/main.py submission/topbrain-stenosis/stenosis.joblib /opt/app/

RUN python -c "import inference; from main import load_model; load_model('stenosis.joblib')"
