FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/workspace:/workspace/src \
    FRAUD_DEMO=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false HOME=/home/demo
WORKDIR /workspace
COPY deploy/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.txt
RUN useradd -m -u 1000 demo && mkdir -p /workspace/artifacts /workspace/run && \
    chown -R demo:demo /workspace
COPY --chown=demo:demo . .
USER demo
EXPOSE 7860
CMD ["python", "-m", "app.demo", "space"]
