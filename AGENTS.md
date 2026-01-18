# AGENTS.md - Agentic Coding Guidelines

This document provides guidelines for AI coding agents working in this repository.

## Project Overview

Portfolio ML models repository containing:
- **Sentiment Analysis**: Fine-tuned TinyBERT/LSTM for text sentiment classification
- **Doodle Classification**: CNN trained on Google QuickDraw dataset

Models are exported to TensorFlow.js for web deployment on a portfolio website.

## Tech Stack

- **Python**: 3.11 (see `.python-version`)
- **Package Manager**: uv
- **ML Frameworks**: TensorFlow 2.19+, PyTorch 2.7+, Transformers
- **Data Processing**: pandas, numpy, scikit-learn, opencv-python
- **Export**: TensorFlow.js (tensorflowjs)

## Build & Environment Commands

```bash
# Install dependencies
uv sync

# Activate virtual environment (if needed)
source .venv/bin/activate
```

## Training Commands

```bash
# Train sentiment model
python sentiment/train_lstm_sentiment.py

# Train doodle CNN model
python doodle/train_cnn.py

# Prepare sentiment data (requires IMDB Dataset.csv)
python sentiment/prep_imdb_data.py

# Convert QuickDraw data to PNG
python doodle/quickdraw_to_png.py

# Split doodle dataset
python doodle/split_png_dataset.py
```

## Test Commands

```bash
# Test doodle model (visual, requires matplotlib display)
python test_doodle_model.py

# Test sentiment model
python test_sentiment_model.py

# Run a single test file
python <test_file.py>
```

Note: Tests are script-based, not using pytest or unittest frameworks.

## Model Export

```bash
# Convert all SavedModels to TensorFlow.js format
python utils/convert_to_tfjs.py
```

## Project Structure

```
portfolio_models/
├── doodle/                    # Doodle classification model
│   ├── quickdraw_to_png.py    # Data conversion script
│   ├── split_png_dataset.py   # Dataset splitting
│   └── train_cnn.py           # CNN training script
├── sentiment/                 # Sentiment analysis model
│   ├── prep_imdb_data.py      # Data preparation
│   └── train_lstm_sentiment.py # LSTM training script
├── utils/                     # Utility scripts
│   ├── __init__.py
│   ├── convert_to_tfjs.py     # TF.js conversion
│   └── preprocess_doodle.py   # Doodle preprocessing
├── outputs/                   # Trained models (gitignored)
│   ├── doodle/
│   │   ├── doodle_cnn_model.keras
│   │   ├── saved_model/
│   │   └── tfjs_model/
│   └── sentiment/
│       ├── sentiment_model.keras
│       ├── saved_model/
│       └── tfjs_model/
├── test_doodle_model.py       # Doodle model testing
├── test_sentiment_model.py    # Sentiment model testing
└── explore.ipynb              # Jupyter notebook for exploration
```

## Code Style Guidelines

### Imports

Order imports as follows (separated by blank lines):
1. Standard library imports (`os`, `json`, `random`, `shutil`)
2. Third-party imports (`numpy`, `pandas`, `tensorflow`, `cv2`, `tqdm`)
3. Local imports (from `utils/` or other project modules)

```python
import os
import json
import shutil

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential

from utils.preprocess_doodle import some_function
```

### Configuration

Use SCREAMING_SNAKE_CASE for configuration constants at module level:

```python
# ---- CONFIG ----
DATA_DIR = "sentiment/data"
MODEL_OUT = "outputs/sentiment/saved_model"
VOCAB_SIZE = 10000
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 6
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Constants | SCREAMING_SNAKE_CASE | `IMG_SIZE`, `BATCH_SIZE` |
| Functions | snake_case | `load_data()`, `build_model()` |
| Variables | snake_case | `train_ds`, `class_names` |
| Classes | PascalCase | `Sequential`, `Tokenizer` |
| Files | snake_case | `train_cnn.py`, `prep_imdb_data.py` |

### Type Hints

Type hints are not commonly used in this codebase. When adding new code, type hints are optional but welcome for complex function signatures.

Use `# type: ignore` comments for Keras imports that cause IDE warnings:

```python
from tensorflow.keras.utils import image_dataset_from_directory  # type: ignore
from tensorflow.keras import layers, Sequential  # type: ignore
```

### String Formatting

Prefer f-strings for string formatting:

```python
print(f"Loaded {NUM_CLASSES} classes: {class_names}")
print(f"Test accuracy: {test_acc:.4f}")
```

### Path Handling

Use `os.path.join()` for path construction:

```python
train_path = os.path.join(DATA_DIR, "train")
model_path = os.path.join(MODEL_OUT, "saved_model")
```

### Error Handling

Use try-except with specific exception types and informative messages:

```python
try:
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
except subprocess.CalledProcessError as e:
    print(f"ERROR converting [{model_name}]:\n{e.stderr.decode()}")
```

For data processing, log warnings and continue:

```python
except Exception as e:
    print(f"  [WARN] Could not process line {i}: {e}")
```

### Progress Logging

Use tqdm for long-running loops:

```python
from tqdm import tqdm
for line in tqdm(f, total=n, desc="Processing"):
    ...
```

Use emoji-prefixed status messages for visibility:
- `[OK]` or checkmark for success
- `[WARN]` or warning sign for non-fatal issues
- `[ERROR]` or X for failures

### Model Training Pattern

Follow this structure for training scripts:

1. Configuration constants at top
2. Data loading function
3. Model building function
4. Training with callbacks (EarlyStopping)
5. Evaluation
6. Model export (Keras + SavedModel)
7. Save auxiliary files (class names, tokenizer config)

```python
# ---- CONFIG ----
...

# ---- DATA LOAD ----
def get_datasets():
    ...

# ---- MODEL ----
def build_model():
    ...

# ---- TRAIN ----
callbacks = [tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)]
history = model.fit(...)

# ---- EVALUATE ----
test_loss, test_acc = model.evaluate(test_ds)

# ---- SAVE MODEL ----
model.save(KERAS_OUT)
model.export(SAVEDMODEL_DIR)
```

## Important Notes

1. **GPU Setup**: Training scripts may set CUDA paths at the top of the file
2. **Data Files**: Large data files are gitignored - see `.gitignore` for excluded paths
3. **Outputs**: All trained models go in `outputs/` directory (gitignored)
4. **Web Export**: Models must be exported to TensorFlow.js format for the portfolio website
5. **Random Seeds**: Use seed=42 for reproducibility in data splits and shuffling
