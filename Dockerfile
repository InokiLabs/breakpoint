# BreakPoint Stress Lab, hosted. CPU only; the policy engine's jax stack is not installed.
#   docker build -t stress-lab . && docker run -p 8080:8080 -v $PWD/data:/data stress-lab
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY breakpoint_mjx ./breakpoint_mjx
RUN pip install ".[arm]"

RUN useradd --create-home lab && mkdir -p /data && chown lab /data
USER lab
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=4)"
# PORT, BP_ADMIN_TOKEN (for /admin/leads) and BP_LEADS_WEBHOOK (Slack-style) come from the host
CMD ["python", "-m", "breakpoint_mjx.arm.cli", "serve", "--hosted", "--host", "0.0.0.0", \
     "--port", "8080", "--workspace", "/data", "--no-browser"]
