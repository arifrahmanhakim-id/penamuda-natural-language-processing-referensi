FROM python:3.12-slim
WORKDIR /app
COPY requirements-layanan.txt .
RUN pip install --no-cache-dir -r requirements-layanan.txt
COPY layanan.py model_sentimen.joblib model_sentimen.json ./
RUN useradd --no-create-home layanan
USER layanan
EXPOSE 8000
CMD ["uvicorn", "layanan:app", "--host", "0.0.0.0", "--port", "8000"]
