FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    curl \
    g++ \
    ninja-build \
    python3 \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY . /workspace

RUN ./scripts/fetch_deps.sh && ./scripts/build.sh

ENTRYPOINT ["./build/ceraa-embedd", "--model", "models/model_int8.onnx", "--vocab", "models/vocab.txt"]
