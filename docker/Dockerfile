FROM python:3.12.16-trixie

# This hides Tensorflow's verbose info logs.
ENV TF_CPP_MIN_LOG_LEVEL=3
ENV PATH="/home/dev/.local/bin:$PATH"

WORKDIR /app

# Lua installed for testing the scenario.lua reward/done script.
RUN apt-get update && apt-get install -yq lua5.4 \
  && rm -rf /var/lib/apt/lists/*

# Container runs as uid:gid 1000:1000 by default.
RUN groupadd -g 1000 dev && \
  useradd -u 1000 -g dev -m -s /bin/bash dev

USER dev

# RC version of tensorflow used because:
# https://github.com/tensorflow/tensorflow/issues/113541
RUN pip install --upgrade \
  pip \
  stable-retro==1.0.1 \
  "pillow<12.0,>=9.2.0" \
  tensorflow[and-cuda]==2.22.0rc1 \
  gymnasium==1.4.0 \
  opencv-python-headless==5.1.0.95 \
  watchfiles==1.3.0 \
  moviepy==2.2.1 \
  pytest==9.2.0 \
  matplotlib==3.11.2 \
  "numpy<2.6.0"

ENTRYPOINT [ "python" ]
CMD [ "src/main.py", "train" ]
