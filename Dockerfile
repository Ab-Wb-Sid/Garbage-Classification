# TrashCan - Streamlit app for Hugging Face Spaces (Docker SDK)
# Python 3.13 matches the Colab training run. If a later notebook run prints a different Python version
# (see artifacts/model_config.json -> python_version), change the tag below accordingly.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Hugging Face Spaces runs the container as user 1000, so we create that user
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .

# CPU-only PyTorch (free Spaces have no GPU; this avoids downloading ~2 GB of CUDA libraries),
# then the other libraries from requirements.txt
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

COPY --chown=user . .
USER user

# Hugging Face Spaces expects the app on the port declared in README.md (app_port: 7860)
EXPOSE 7860

# XSRF/CORS protection is disabled so that file upload works inside the Hugging Face iframe.
CMD ["streamlit", "run", "app.py", \
     "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false", \
     "--server.maxUploadSize=10"]


