"""Inference service. Needs ONNX Runtime, but neither PyTorch nor Anomalib."""

import os

# ONNX Runtime sends usage data to Microsoft unless this is set before its import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
