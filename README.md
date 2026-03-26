# SMS Spam Detection Telegram Bot (MLSECOPS)

Turn a trained SMS spam classifier into a Telegram bot that classifies messages in real time and returns spam probabilities. This project is structured like a small MLSECOPS system with reusable inference modules, testing, CI, containerization, and security considerations.

---

# Overview
This project deploys a machine learning SMS spam detection model as a Telegram bot.  
A user sends a message → the bot preprocesses it → the model predicts Spam / Not-Spam → probabilities are returned.

The repository is designed with:
- Reusable ML inference module
- Shared preprocessing for training and inference
- Unit testing with pytest
- Security scanning with Bandit
- CI pipeline
- Docker support
- Environment-based secret handling

This is not just an ML model — it is a mini ML deployment + security engineering project.

---

# How It Works

Pipeline:
User Message (Telegram)
        ↓
Telegram Bot
        ↓
Preprocessing (clean text, tokenize, stem, remove stopwords)
        ↓
CountVectorizer
        ↓
Naive Bayes Model
        ↓
Prediction + Probabilities
        ↓
Telegram Reply

---

# What’s Included

## Core Modules
- spam_preprocessing.py → Shared preprocessing function used for training and inference
- spam_inference.py → Loads model and performs prediction
- telegram_bot.py → Telegram bot entrypoint
- Training_Evaulation.py → Trains model and saves joblib model
- evaluate_new_messages.py → Local script to test predictions

## DevOps / Security / Quality
- tests/test_spam_inference.py → Unit tests
- .github/workflows/ci.yml → CI pipeline
- Dockerfile → Containerized bot
- .env → Environment variables (not committed)

---

# Security Notes (AI Security / MLSECOPS Perspective)

## 1. Secrets Management
Secrets are not stored in code.  
Environment variables are loaded from `.env`.

Required environment variables:
TELEGRAM_BOT_TOKEN
MODEL_PATH=spam_detection_model.joblib

`.env` is ignored using `.gitignore`.

## 2. Untrusted Input
Telegram messages are user-controlled input and should be treated as hostile.

This project:
- Cleans input using regex
- Tokenizes text
- Removes stopwords
- Applies stemming
- Never executes user input as code

Production improvements could include:
- Rate limiting
- Message length limits
- Logging/redaction
- Abuse detection

## 3. Model Loading Risk
The model is loaded using joblib.load().
Joblib uses pickle internally → pickle is unsafe for untrusted files.

Security rule:
Only load models you trust. Never load user-provided model files.

## 4. Dependency Alignment
Scikit-learn models can break if versions differ between training and inference environments.

Recommendation:
- Keep sklearn versions aligned
- Use requirements.txt
- Use Docker for reproducibility

---

# Setup

## 1. Create Virtual Environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

## 2. Configure .env
Create:
Spam_Detection/.env

Add:
TELEGRAM_BOT_TOKEN=YOUR_TELEGRAM_BOT_TOKEN
MODEL_PATH=spam_detection_model.joblib

## 3. Train Model (if not already trained)
python -u Training_Evaulation.py

This will create:
spam_detection_model.joblib

The model file is ignored by git.

---

# Run the Telegram Bot
./.venv/bin/python -u telegram_bot.py

Then in Telegram:
/start
Send any SMS text to classify it.

---

# Testing & CI

## Run Tests Locally
./.venv/bin/python -m pytest -q

## What pytest Does
pytest runs unit tests to verify that:
- Preprocessing function works correctly
- Model inference returns valid predictions
- Edge cases don’t crash the system
- Input handling works properly

pytest ensures that code changes do not break the ML inference pipeline.

## What Bandit Does (Security Scanner)
CI also runs:
bandit -r spam_inference.py telegram_bot.py -lll

Bandit is a Python security scanner that checks for:
- Unsafe pickle usage
- Hardcoded passwords
- Dangerous subprocess calls
- Shell injection risks
- Weak cryptography
- Insecure file handling

Bandit helps ensure the code does not contain common Python security vulnerabilities.

This is why this project is ML + Security + DevOps (MLSECOPS).

---

# Docker Deployment (Optional)

## Build
docker build -t sms-spam-bot .

## Run
docker run --rm -e TELEGRAM_BOT_TOKEN="..." -e MODEL_PATH="spam_detection_model.joblib" sms-spam-bot

---

# Project Structure
Spam_Detection/
│
├── spam_preprocessing.py
├── spam_inference.py
├── telegram_bot.py
├── Training_Evaulation.py
├── evaluate_new_messages.py
├── spam_detection_model.joblib
│
├── tests/
│   └── test_spam_inference.py
│
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── .env
└── README.md

---

# Tech Stack
- Python
- Scikit-learn
- NLTK
- Pandas
- NumPy
- Joblib
- python-telegram-bot
- Pytest
- Bandit
- GitHub Actions CI
- Docker

---

# Short Project Description
MLSECOPS Telegram SMS Spam Classifier deploys a trained Naive Bayes SMS spam detection model as a Telegram bot with shared preprocessing, modular inference, unit testing, CI security scanning, environment-based secret management, and safe model loading practices.

---

# Author
Darsh Dave
