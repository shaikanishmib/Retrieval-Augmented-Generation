FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HOME=/tmp OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY experiments/requirements.txt /app/experiments/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 && pip install --no-cache-dir -r experiments/requirements.txt
COPY experiments/*.py experiments/inputs.json /app/experiments/
COPY ["Advanced RAG/src/", "/app/Advanced RAG/src/"]
COPY ["Agentic RAG/src/", "/app/Agentic RAG/src/"]
COPY ["Retrieval Optimization/src/", "/app/Retrieval Optimization/src/"]
COPY ["RAG Security/src/", "/app/RAG Security/src/"]
COPY ["LLM-as-a-Judge/src/", "/app/LLM-as-a-Judge/src/"]
COPY ["LLM-as-a-Judge/configs/study.json", "/app/LLM-as-a-Judge/configs/"]
USER 10001:10001
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=3s --start-period=90s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8090/live',timeout=2)"
ENTRYPOINT ["python","experiments/service.py","--host","0.0.0.0","--data","/models","--config","/config/registry.json"]
