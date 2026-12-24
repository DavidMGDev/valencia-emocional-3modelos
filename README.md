# Reading emotional valence from a face: three models compared

Emotional valence is how positive or negative a person's expression is, from -1 to +1. This project predicts it from video and compares three neural networks on the same task. The models that look at several frames in a row did much better than the one that looks at a single frame.

This is research with Instituto Tecnológico de Costa Rica (TEC) and UNAD (Colombia). **The paper is still in preparation**, so treat these results as preliminary.

*[Versión en español](README.es.md). The app is in Spanish.*

## What was measured

Each video frame becomes 12 numbers called Action Units, which describe facial movements such as raising the eyebrows or the corners of the mouth. The models predict valence from those numbers, and the prediction is compared with the labels in the dataset.

| Model | Sees | CCC (higher is better) | R² (higher is better) | MSE (lower is better) |
|---|---|---|---|---|
| MLP | 1 frame | 0.344 ± 0.131 | 0.168 ± 0.125 | 0.057 ± 0.009 |
| LSTM | 5 frames | 0.786 ± 0.036 | 0.554 ± 0.084 | 0.038 ± 0.008 |
| **BiGRU with attention** | 5 frames | **0.840 ± 0.034** | **0.691 ± 0.067** | **0.026 ± 0.005** |

These are the mean and standard deviation over K-fold cross-validation, from [`comparacion_modelos.csv`](comparacion_modelos.csv). CCC, the concordance correlation coefficient, measures how closely the predictions follow the labels, both in shape and in value. A perfect match is 1.

## The app

Upload a video of a face. The app extracts the Action Units with MediaPipe, runs the three models and draws valence over time for each one. It also shows how much the models agree with each other, and can draw the facial points over the video.

You need Python 3.12. The MediaPipe version in `requirements.txt` (0.10.14) is no longer on PyPI, so **change that line to `mediapipe==0.10.35` first**. Then:

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Linux, also install the system packages listed in `packages.txt`.

With that version, the app opens and the three models and the face detector load. The full analysis of a video has not been checked again with it.

## Privacy

The dataset shows children's faces, so no videos or images are in this repository. It only holds the trained models and the valence labels of 12 videos, under coded names. The app processes an uploaded video in a temporary file on the machine that runs it.

## Limits

- The training code and the dataset are not here, so the table cannot be reproduced from this repository alone.
- The repository does not say whether videos of the same person were kept in the same fold. If they were not, results on new people could be lower.
- An app prediction has no error estimate. It is not a clinical or diagnostic tool.
