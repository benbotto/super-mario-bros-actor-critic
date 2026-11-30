FROM python:3.12.16-trixie

# This hides Tensorflow's verbose info logs.
ENV TF_CPP_MIN_LOG_LEVEL=3

# Container runs as uid:gid 1000:1000 by default.
RUN groupadd -g 1000 dev && \
    useradd -u 1000 -g dev -m -s /bin/bash dev

USER dev

# RC version of tensorflow used because:
# https://github.com/tensorflow/tensorflow/issues/113541
RUN pip install --upgrade \
  pip \
  stable-retro==1.0.1 \
  pillow==13.0.0 \
  tensorflow[and-cuda]==2.22.0rc1

RUN python -m stable_retro.import /roms

WORKDIR /app

ENTRYPOINT [ "python" ]
CMD [ "main.py" ]
