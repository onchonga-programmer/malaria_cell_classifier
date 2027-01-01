# Malaria Cell Classifier

Classifies an image of a single red blood cell from a thin blood smear as **parasitized** or **uninfected**. It is meant as a screening aid, **not a diagnosis**.

**Live demo:** https://malaria-cell-classifier-94oz.onrender.com/docs

The demo runs on Render's free plan and sleeps after 15 minutes without traffic, so the first request may be slow.
![Project Screenshot](images/render_screenshot.png)

## Problem

Microscopy is a standard way to diagnose malaria, but checking cells by eye is slow and depends on the skill of the reader. This project tests how well a small model can flag infected cells for a person to review.

## Data

[NLM Malaria Cell Images](https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip): 27,558 PNGs, 13,779 per class.

The data is split about 70/15/15 **by patient**, so no patient appears in more than one split. Patient IDs are inferred from filenames and were checked against NLM's patient-to-cell mapping. An earlier image-level split leaked patients and was discarded.

Exploration is in `notebooks/01_eda.ipynb`.

## Results

A baseline CNN, MobileNetV2 and EfficientNet-B0 were compared on validation data, at a threshold chosen for 0.97 recall.

| Model | PR-AUC | Precision | False positives |
|---|---|---|---|
| Baseline CNN | 0.9932 | 0.9574 | 98 |
| MobileNetV2 | 0.9961 | 0.9839 | 36 |
| EfficientNet-B0 | 0.9969 | 0.9796 | 46 |

MobileNetV2 was chosen: it is smaller (9.1 MB against 16.3 MB), had fewer false positives at this threshold, and scored nearly the same PR-AUC.

### Final test (run once)

4,137 images from 30 patients, threshold 0.5695.

| Metric | Value | 95% interval |
|---|---|---|
| Recall | 0.9526 | 0.902 to 0.982 |
| Precision | 0.9822 | 0.929 to 0.992 |
| ROC-AUC | 0.9883 | |
| PR-AUC | 0.9915 | |

There were 99 false negatives and 36 false positives. **The 0.97 recall target was missed on the test set.**

## Run it

### Docker

```bash
docker build -t malaria-classifier .
docker run --rm -p 8000:8000 malaria-classifier
```

Then open http://localhost:8000/docs.

### Example request

```bash
curl -F "file=@path/to/cell.png" http://localhost:8000/predict
```

The response contains `probability`, `parasitized`, `threshold` and `disclaimer`. Uploads must be PNG or JPEG, up to 5 MB and 4 million pixels.

## Reproduce the training

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group train
make data
uv run --group train python -m src.make_splits
uv run --group train python -m src.train      # baseline CNN
uv run --group train python -m src.evaluate --target-recall 0.97
```

Transfer learning was run on a Kaggle GPU: upload `data/splits.csv` as a Kaggle dataset, add it and the cell images to a notebook, then run `python -m src.train_transfer`. To export the model, place the downloaded `mobilenet_v2.pt` in `models/` and the validation predictions in `reports/mobilenet_v2/`, then run:

```bash
uv run --group train python -m src.export_onnx
uv run --group train python -m src.test_onnx
```

## Tests

```bash
uv run pytest
```

The tests check that the API works, not how accurate the model is.

## Project layout

```
app/        FastAPI service
src/        data splits, preprocessing, training, evaluation, export
models/     ONNX model and metadata (input size, threshold)
notebooks/  exploratory analysis
reports/    evaluation outputs
tests/      API tests
```

## Limitations

- **Not a diagnostic tool.** A trained microscopist or clinician must confirm results.
- **It scores any image**, including ones that are not blood cells, and the output is then meaningless.
- **It expects single-cell crops**, not whole smear images.
- **Precision depends on how common infection is.** If only 1% of cells were infected and test recall and specificity held, precision would be about 35%.
- **One dataset, few patients.** Performance on other microscopes, stains or clinics is unknown.
- **Possible label noise:** some cells labelled parasitized show no visible parasite.
- **Errors cluster** in a few patients.