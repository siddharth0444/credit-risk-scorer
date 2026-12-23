# Credit Risk Scorer: Streamlit app served from the committed model.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the app reads at runtime: code, theme, trained model and result tables.
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit
COPY models ./models
COPY reports/tables ./reports/tables

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

ENV PORT=8501
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/_stcore/health')"

CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true"]
