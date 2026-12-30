# Sandbox des isaa bench. Kein toolboxv2 im Image: die Arbeitskopie liegt zur Laufzeit in /project.
FROM node:22-slim AS tbjs
WORKDIR /w
COPY ca.crt /tmp/ca.crt
COPY tbjs/ ./
RUN if [ -s /tmp/ca.crt ]; then export NODE_EXTRA_CA_CERTS=/tmp/ca.crt; fi; \
    npm ci --no-audit --no-fund && npm run build && test -s dist/tbjs.css

FROM python:3.12-bookworm
COPY ca.crt /tmp/ca.crt
COPY requirements.txt /tmp/requirements.txt
RUN if [ -s /tmp/ca.crt ]; then export PIP_CERT=/tmp/ca.crt; fi; \
    pip install --no-cache-dir --root-user-action=ignore -r /tmp/requirements.txt && rm /tmp/ca.crt
COPY --from=tbjs /w/dist /opt/tbjs/dist
RUN printf '#!/bin/sh\nexec python -m toolboxv2 "$@"\n' > /usr/local/bin/tb && chmod 755 /usr/local/bin/tb
