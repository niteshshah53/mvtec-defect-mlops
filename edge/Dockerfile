# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f edge/Dockerfile -t defect-inspect .
FROM debian:trixie-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake g++ libopencv-dev make \
    nlohmann-json3-dev && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 \
    https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz \
    /tmp/onnxruntime.tgz
RUN mkdir /opt/onnxruntime \
    && tar -xzf /tmp/onnxruntime.tgz -C /opt/onnxruntime --strip-components=1
COPY edge /src
RUN cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /build --parallel \
    && ctest --test-dir /build --output-on-failure

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-imgcodecs410 libopencv-imgproc410 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/onnxruntime/lib/libonnxruntime.so.1 /usr/local/lib/
COPY --from=builder /build/defect-inspect /usr/local/bin/
RUN ldconfig && useradd --uid 10001 --no-create-home app
USER 10001
ENTRYPOINT ["defect-inspect"]
