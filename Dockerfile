# Distroless-adjacent by construction: there is nothing to install.
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="TraceMind" \
      org.opencontainers.image.description="Root-cause engine for LLM and agent systems" \
      org.opencontainers.image.source="https://github.com/DARREN-2000/TraceMind" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN useradd --create-home --uid 10001 tracemind
WORKDIR /app

COPY tracemind ./tracemind
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir . && rm -rf /root/.cache

USER tracemind
ENV TRACEMIND_DB=/data/tracemind.db \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 4318

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:4318/healthz', timeout=2).status==200 else 1)"

ENTRYPOINT ["tracemind"]
CMD ["serve", "--host", "0.0.0.0", "--port", "4318"]
