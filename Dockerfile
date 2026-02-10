FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SUPPRESS_MA_PROMPT=1

WORKDIR /workspace

# Build tools for native extensions (e.g., hdbscan)
RUN apt-get update && apt-get install -y \
    build-essential \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

# NOTE:
# - This base image uses conda's Python, but we install project deps via pip.
# - gym==0.18.3 is very old and fails under modern PEP517 build isolation.
#   We therefore install gym with legacy build flags, then install the remaining deps.
RUN pip install --no-cache-dir "setuptools<60" "wheel<0.40" && \
    pip install --no-cache-dir --no-build-isolation --no-use-pep517 "gym==0.18.3" && \
    grep -v '^gym==' requirements.txt > /tmp/requirements_nogym.txt && \
    pip install --no-cache-dir -r /tmp/requirements_nogym.txt

# Copy source code into the container
COPY . .

# Ensure tsom and multiagent-particle-envs-master are importable
ENV PYTHONPATH=/workspace:/workspace/multiagent-particle-envs-master:${PYTHONPATH:-}

# Make the root shell prompt red for easier visual distinction
RUN echo 'export PS1="\[\e[0;31m\]\u@\h:\w\\$ \[\e[0m\]"' >> /root/.bashrc

# Default command: open a shell
CMD ["/bin/bash"]


