# Assignment
# Telecom Churn ML MLOps Project

Includes:

ML training
FastAPI inference
Docker deployment
CI/CD pipeline
Unit tests

Run training:

python src/train.py

Run API:

uvicorn src.app:app --reload

Build Docker:

docker build -t churn .
