# Multi-scale Template Matching on Pascal VOC

This project uses multi-scale template matching to recognize ten object classes from the Pascal VOC dataset. Training images are used as templates, and validation samples are evaluated at several template sizes and confidence thresholds.

## Classes

Aeroplane, bicycle, bird, boat, bus, car, cat, chair, dog and person.

## Setup

```bash
pip install -r requirements.txt
```

Place the prepared dataset in `dataset_voc_recognition/`, then run:

```bash
python main.py
python test.py
```

The dataset is not included in the repository.
