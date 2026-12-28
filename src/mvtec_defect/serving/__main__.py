"""Start the service with: python -m mvtec_defect.serving."""

import logging

import uvicorn

from mvtec_defect.serving.app import create_app

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Container network rules decide who can reach the port.
    uvicorn.run(create_app(), host="0.0.0.0", port=8000, access_log=False)
