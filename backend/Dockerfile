FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" PYTHONUNBUFFERED=1 PORT=7860
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
# Bake the models into the image so cold starts stay fast (needs network at build time, ~1.1 GB)
RUN python scripts/download_models.py
EXPOSE 7860
# --proxy-headers: client IP comes from Caddy's X-Forwarded-For (port 7860 is never published, only Caddy reaches it)
# $PORT lets Render / Cloud Run / Railway inject their own port; Hugging Face Spaces and plain VMs use 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
