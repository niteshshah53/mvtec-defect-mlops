# Industrial Defect Detection and MLOps

[![CI](https://github.com/niteshshah53/mvtec-defect-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/niteshshah53/mvtec-defect-mlops/actions/workflows/ci.yml)

This project finds defects on photos of industrial parts and shows the complete way from a dataset to a monitored service. The model (PatchCore) only learns from good parts. During inspection it marks everything that looks different.

![Three parts with defects and the areas marked by the models](docs/images/heatmaps.jpg)

*Top: test images. Bottom: the areas that the models mark. Images: MVTec AD, CC BY-NC-SA 4.0.*

## What it does

| Step | Tools |
| --- | --- |
| Check the dataset, train, evaluate | PyTorch, Anomalib, DVC |
| Record experiments, register released models | MLflow |
| Export and stop bad models (quality gate) | ONNX |
| Inspect images through an API | FastAPI, ONNX Runtime |
| Inspect images on a device without Python | C++20, OpenCV, ONNX Runtime |
| Watch the service and the camera images | Prometheus, Grafana |
| Run several copies and update without interruption | Docker, Kubernetes |
| Test everything on each change | GitHub Actions |

```text
images -> check -> train -> export -> quality gate -> registry
                                          |
                          +---------------+---------------+
                          |                               |
                  API on Kubernetes               C++ program on a device
                          |
              Prometheus -> alerts, Grafana
```

## Results

Measured with the exported models and the service code, on test images that were used neither for training nor for choosing the threshold.

| Category | Test images | Image AUROC | Missed defects | False alarms |
| --- | --- | --- | --- | --- |
| Bottle | 42 | 1.000 | 0 of 32 | 0 of 10 |
| Capsule | 67 | 0.985 | 3 of 55 | 2 of 12 |
| Screw | 81 | 0.975 | 2 of 60 | 5 of 21 |

One image takes about 70 ms on four threads of a laptop CPU (Intel i9-14900HX).

**Fast or accurate?** PatchCore compares each image with a memory of good image patches. Three runs with different seeds per setting:

| Patches kept | Time per image | Model size | Capsule AUROC | Screw AUROC |
| --- | --- | --- | --- | --- |
| 1% (used here) | 67 to 73 ms | 113 to 120 MB | 0.983 | 0.970 |
| 10% | 203 to 277 ms | 231 to 301 MB | 0.989 | 0.979 |

## What happens when the camera changes?

A model does not notice that a lamp is broken. It just returns wrong results. I changed all test images in the same way and counted the good parts that were rejected:

| Change | Bottle | Capsule | Screw | Drift alert |
| --- | --- | --- | --- | --- |
| None | 0 of 10 | 2 of 12 | 5 of 21 | no |
| 10% darker | 0 of 10 | 2 of 12 | 4 of 21 | screw only |
| 30% darker | 0 of 10 | 2 of 12 | 10 of 21 | yes |
| 30% brighter | 0 of 10 | **12 of 12** | 12 of 21 | yes |
| Out of focus | 0 of 10 | **12 of 12** | **21 of 21** | yes |

So the service compares brightness, contrast and sharpness of the last 50 images with the training images. In this demo, the light gets weaker after 100 seconds and the alert follows:

![Dashboard: the drift value rises above the limit when the light gets weaker](docs/images/dashboard.png)

## Try it

You need the [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) in `data/mvtec_ad`, [uv](https://docs.astral.sh/uv/), Docker and an NVIDIA GPU for the training.

```bash
uv sync                                  # install everything
uv run dvc repro                         # train, export and test all models
docker compose up --build -d             # start API, Prometheus and Grafana
uv run python monitoring/demo_traffic.py # simulate a production line
```

| Address | Content |
| --- | --- |
| http://localhost:8000/docs | API with a form to upload images |
| http://localhost:3000 | Dashboard |
| http://localhost:9090/alerts | Alerts |

```bash
curl -F "file=@part.png" http://localhost:8000/v1/inspect/bottle
# {"category": "bottle", "is_defective": true, "score": 0.9657, "threshold": 0.5, ...}

curl -F "file=@part.png" http://localhost:8000/v1/inspect/bottle/heatmap -o marked.png
```

**Without dataset and GPU:** the tests use a tiny artificial model.

```bash
uv sync --no-group train
uv run --no-sync pytest
```

**C++ program:**

```bash
docker build -f edge/Dockerfile -t defect-inspect .
docker run --rm -v "$PWD:/data:ro" defect-inspect /data/models/bottle /data/part.png
```

**Kubernetes:** build the `release` image (`docker build --target release -t defect-api:local .`), load it into your cluster and run `deploy/smoke-test.sh`. The script replaces all pods while a client sends requests. In my local test with the tiny test models, 627 of 627 requests succeeded.

**Model registry:** `uv run python -m mvtec_defect.register` adds the tested models to MLflow and marks them as `champion`.

## Problems I found and solved

- **Test images were used twice.** By default, Anomalib chooses the threshold on the test images, which makes the F1 score too good. Now validation and test images are separate, and the code rejects the old setting.
- **The library sent usage data.** ONNX Runtime 1.32 for Linux connects to a Microsoft server. It is switched off here, and I checked that with a local listener.
- **Different resizing changes scores.** The C++ program copies the resize method of the Python service. Both make the same decision for all 375 test images of the three categories.
- **The first drift test was too sensitive.** It raised alerts for tiny differences that do not matter. The new rule reacts to changes that cause mistakes.

All decisions are explained in [docs/decisions.md](docs/decisions.md).

## Limits

- Public research images and three of 15 categories, not a real factory.
- Small test sets: one image more or less changes the result visibly. The settings were compared on test images, so that comparison is slightly optimistic.
- Screws are the weakest category: 5 of 21 good parts are rejected.
- The heatmap shows roughly where a defect is, not its exact outline (pixel F1 0.38 for screws).
- Tested on local and CI clusters, not in a cloud. The API key is one shared key, without user accounts.

## License

The code has the MIT license. The dataset and the images in this README have the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license and may not be used commercially. The example images were resized and the marked areas were added.
