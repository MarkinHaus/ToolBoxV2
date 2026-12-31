# The sandbox of isaa plus what the tests and `tb analyze` of the ToolBox need (specs S12). The code comes in at run time.
# A Python of its own in /opt/tb: the one of the sandbox belongs to the sandbox.
ARG BASE
FROM ${BASE}
USER root
COPY ca.crt requirements.txt /tmp/review/
RUN set -e; cd /tmp/review; mkdir -p /opt/python; \
    command -v git >/dev/null || { apt-get update -qq; apt-get install -y -qq --no-install-recommends git; }; \
    if [ -s ca.crt ]; then export SSL_CERT_FILE=$PWD/ca.crt PIP_CERT=$PWD/ca.crt; fi; \
    python3 -m pip install --quiet --target /tmp/review/uv uv; \
    export UV_PYTHON_INSTALL_DIR=/opt/python PYTHONPATH=/tmp/review/uv UV_NO_CACHE=1; \
    python3 -m uv venv --python 3.12 /opt/tb; \
    python3 -m uv pip install --python /opt/tb/bin/python -r requirements.txt; \
    printf '#!/bin/sh\nexec python -m toolboxv2 "$@"\n' > /opt/tb/bin/tb; chmod 755 /opt/tb/bin/tb; \
    chmod -R a+rX /opt/python /opt/tb; rm -rf /tmp/review
