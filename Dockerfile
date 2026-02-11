FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel
ENV TORCH_CUDA_ARCH_LIST "8.6"
RUN apt update && apt upgrade -y && apt -y autoremove
RUN DEBIAN_FRONTEND=noninteractive apt install -y python3.11-venv git libaio-dev libmpich-dev build-essential


RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN python -m pip install --upgrade uv pip setuptools wheel
RUN uv pip install -qqq \
    "torch>=2.8.0" numpy torchvision bitsandbytes "transformers==4.56.2" jupyter \
    deepspeed accelerate peft

RUN uv pip install --upgrade --no-deps transformers==4.56.2 tokenizers
RUN uv pip install --no-deps trl==0.22.2

WORKDIR /
RUN mkdir -p /root/.jupyter && touch /root/.jupyter/jupyter_notebook_config.py
RUN echo "c.NotebookApp.ip = '0.0.0.0'" >> /root/.jupyter/jupyter_notebook_config.py && \
 echo c.NotebookApp.open_browser = False >> /root/.jupyter/jupyter_notebook_config.py

WORKDIR /mnt
CMD jupyter notebook --allow-root --NotebookApp.token='' --ServerApp.iopub_msg_rate_limit=2000 --ServerApp.rate_limit_window=10
