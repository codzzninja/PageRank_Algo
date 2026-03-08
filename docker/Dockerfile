FROM ubuntu:22.04

RUN apt update && apt install -y \
    openmpi-bin \
    libopenmpi-dev \
    build-essential \
    openssh-client \
    openssh-server \
    libomp-dev \
    python3 \
    python3-pip

RUN pip install mpi4py numpy

RUN mkdir -p /var/run/sshd
RUN mkdir -p /root/.ssh

RUN sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config
RUN sed -i 's/#PasswordAuthentication yes/PasswordAuthentication no/' /etc/ssh/sshd_config

WORKDIR /app

CMD ["sleep", "infinity"]