"""Send images to the service for some seconds and fail if one request fails.

Runs inside the cluster while Kubernetes replaces all pods.
"""

import io
import json
import os
import socket
import sys
import time
import urllib.request

from PIL import Image


def service_address() -> str:
    """Look up the service once. Its address stays the same when pods change."""
    for _ in range(30):
        try:
            return socket.gethostbyname("defect-api.defect-detection.svc.cluster.local")
        except socket.gaierror:
            time.sleep(1)
    sys.exit("The service name cannot be resolved.")


def request(address: str, gray: int) -> dict:
    """Upload one gray image and return the decision."""
    picture = io.BytesIO()
    Image.new("RGB", (900, 900), (gray, gray, gray)).save(picture, format="PNG")
    boundary = "image-boundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; "
        'name="file"; filename="x.png"\r\n\r\n'
    ).encode() + picture.getvalue()
    body += f"\r\n--{boundary}--\r\n".encode()
    http_request = urllib.request.Request(
        f"http://{address}/v1/inspect/bottle",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "X-API-Key": os.environ["API_KEY"],
        },
    )
    with urllib.request.urlopen(http_request, timeout=10) as response:
        return json.load(response)


address = service_address()
end = time.monotonic() + float(sys.argv[1])
succeeded, errors = 0, []
while time.monotonic() < end:
    try:
        request(address, 20)
        succeeded += 1
    except OSError as error:
        errors.append(repr(error))
    time.sleep(0.05)
print(f"{succeeded} requests succeeded, {len(errors)} failed {errors[:3]}")
sys.exit(1 if errors or not succeeded else 0)
