FROM vllm/vllm-openai:v0.31.0-cu129
ENV NVIDIA_DISABLE_REQUIRE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1
RUN rm -rf /usr/local/cuda-12.9/compat && ldconfig
RUN python3 -m pip uninstall -y torchcodec
COPY requirements/cpu.txt /tmp/cpu.txt
RUN python3 -m pip install -r /tmp/cpu.txt
ENTRYPOINT ["python3"]
