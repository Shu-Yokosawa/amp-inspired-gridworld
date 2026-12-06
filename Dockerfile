FROM python:3.12-slim
WORKDIR /app
COPY gridworld.py harness.py ./
USER 65534:65534
ENTRYPOINT ["python3", "-E", "-s", "-B", "/app/harness.py"]
