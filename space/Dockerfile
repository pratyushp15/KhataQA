# Hugging Face Space (Docker SDK, free CPU) for the KhataQA demo.
# It serves the question-answering page from Patram 1.5's saved outputs, so no GPU or token is needed.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user
RUN git clone --depth 1 https://github.com/pratyushp15/KhataQA.git app
RUN pip install --no-cache-dir --user "pillow>=10.1" "langgraph>=0.2" "fastapi>=0.110" "uvicorn>=0.29" "requests>=2.31"

WORKDIR /home/user/app/src
EXPOSE 7860
CMD ["uvicorn", "khataqa.app:app", "--host", "0.0.0.0", "--port", "7860"]
