# Malaria Cell Classifier

This project classifies microscopic blood smear cell images as either **Parasitized** or **Uninfected**. It is based on the Kaggle malaria cell images dataset and is prepared for model training and ONNX-based serving.

## Dataset


```text
data/
  cell_images/
    Parasitized/
    Uninfected/
  cell_images.zip
```

## Setup

Python 3.11 or newer is required. [uv](https://docs.astral.sh/uv/) is recommended.

```bash
uv sync
```

To install only the serving dependencies:

```bash
python -m pip install -r requirements-serve.txt
```

To install the training dependencies:

```bash
python -m pip install -r requirements.txt
```

## Project Files

- `data/cell_images/` - malaria cell images
- `data/cell_images.zip` - archived dataset
- `requirements.txt` - training and development dependencies
- `requirements-serve.txt` - lightweight ONNX serving dependencies
- `pyproject.toml` - project and dependency configuration