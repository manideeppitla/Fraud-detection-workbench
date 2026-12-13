FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY configs ./configs
COPY fraud_detection ./fraud_detection
COPY results/ieee-summary.json ./results/ieee-summary.json
EXPOSE 8000
CMD ["python","-m","fraud_detection.demo.run","--port","8000","--no-browser","--container"]
