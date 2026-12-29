FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 METER_DATA_DIR=/data
# The source is bind-mounted for the install only: no source tree or build directory stays in the
# image, so the installed package is the one that runs.
RUN --mount=type=bind,source=.,target=/src,rw \
    pip install --no-cache-dir -c /src/constraints.txt "/src[mqtt]" \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin meter \
    && mkdir /data && chown 10001 /data

USER 10001
VOLUME /data
HEALTHCHECK --interval=60s --timeout=10s --start-period=90s CMD ["meter_ocr", "health"]
ENTRYPOINT ["meter_ocr"]
CMD ["poll"]
