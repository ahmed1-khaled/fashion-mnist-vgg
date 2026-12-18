# Fashion-MNIST VGG — VGG16-Style vs VGG19-Style Classification

[![Training workflow](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/fashion-mnist-training.yml/badge.svg)](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/fashion-mnist-training.yml)
[![Model publishing](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/publish-trained-models.yml/badge.svg)](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/publish-trained-models.yml)

**A reproducible image-classification experiment comparing custom VGG16-style and VGG19-style convolutional networks on Fashion-MNIST.**

The project uses the same dataset split, preprocessing, optimizer, callbacks, and training configuration for both models, then compares their validation and held-out test performance. Both trained Keras checkpoints and the latest comparison report are included in the repository.

![Fashion-MNIST VGG model workflow](assets/fashion-mnist-architecture.svg)

## Table of contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Preprocessing and data split](#preprocessing-and-data-split)
- [Model architectures](#model-architectures)
- [Training configuration](#training-configuration)
- [Latest verified results](#latest-verified-results)
- [Notebook walkthrough](#notebook-walkthrough)
- [Repository contents](#repository-contents)
- [Installation](#installation)
- [Train the models](#train-the-models)
- [Load a trained checkpoint](#load-a-trained-checkpoint)
- [Automated training and publishing](#automated-training-and-publishing)
- [Reproducibility notes](#reproducibility-notes)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License and author](#license-and-author)

## Project overview

This repository explores how network depth affects a compact CNN classifier on Fashion-MNIST.

Two custom architectures are implemented:

- **VGG16-style:** 13 convolutional layers grouped into five convolution blocks.
- **VGG19-style:** 16 convolutional layers grouped into five convolution blocks.

Both networks are trained from scratch. They are not ImageNet-pretrained VGG models. The implementation uses reduced channel widths so the experiments can run on common development hardware, while keeping the two architectures comparable.

The experiment is intentionally controlled: both variants use the same training and validation examples, the same preprocessing, the same optimization setup, and the same callback strategy.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is a grayscale image-classification dataset containing 70,000 fashion product images across 10 classes. Each original image is 28 × 28 pixels.

### Class labels

The label order used by the dataset is:

| Class ID | Label |
|---:|---|
| 0 | T-shirt / top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

The TensorFlow Keras dataset loader downloads the dataset automatically during the first training run; a separate dataset download step is not required.

## Preprocessing and data split

The preprocessing implementation is in `train.py`.

1. Load the official Fashion-MNIST training and test partitions.
2. Add a single grayscale channel to each image.
3. Resize each image from 28 × 28 to 32 × 32.
4. Convert pixel values to `float32` and scale them to the 0–1 range.
5. Use the first 50,000 official training examples for model fitting and the final 10,000 official training examples for validation.
6. Keep the official 10,000-example test split separate for final evaluation.

| Split | Number of images | Purpose |
|---|---:|---|
| Training | 50,000 | Gradient updates |
| Validation | 10,000 | Epoch selection and learning-rate scheduling |
| Test | 10,000 | Final held-out evaluation |
| **Total** | **70,000** | |

The validation set is taken from the tail of the official training partition by the script. The official test partition is not used for gradient updates.

## Model architectures

Both networks use five convolution blocks. Every convolution uses a 3 × 3 kernel, same padding, He-normal initialization, batch normalization, and ReLU activation. A 2 × 2 max-pooling layer follows each block.

### VGG16-style

Convolution counts per block:

`[2, 2, 3, 3, 3]` — 13 convolutional layers in total.

### VGG19-style

Convolution counts per block:

`[2, 2, 4, 4, 4]` — 16 convolutional layers in total.

### Shared classifier head

After the five convolution blocks, both networks use:

1. Global average pooling.
2. Dense layer with 512 ReLU units.
3. Dropout with rate 0.40.
4. Dense layer with 256 ReLU units.
5. Dropout with rate 0.30.
6. Softmax output with 10 class probabilities.

### Channel widths

The base filters are `[32, 64, 128, 192, 192]`. The verified run uses a width multiplier of 0.5, giving effective filters `[16, 32, 64, 96, 96]`.

This width reduction is part of the experiment configuration and is one reason these models have fewer parameters than canonical full-width VGG networks.

## Training configuration

| Setting | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss | Sparse categorical cross-entropy |
| Metric | Accuracy |
| Random seed | 42 |
| Epoch limit | 12 |
| Batch size | 64 |
| Width multiplier | 0.5 |
| Early stopping | Monitor validation accuracy; patience 3; restore best weights |
| Learning-rate scheduler | Reduce learning rate on validation-loss plateau; factor 0.5; patience 2; minimum 0.00001 |

The script clears the Keras session and resets the random seed before training each variant. The same preprocessed split is used for both networks.

## Latest verified results

Both models completed the 12-epoch GitHub Actions training run. The checkpoints were saved from the best validation-accuracy epoch, and the test metrics were then calculated on the held-out 10,000-image test split.

| Metric | VGG16-style | VGG19-style |
|---|---:|---:|
| Best epoch | 9 | 10 |
| Training accuracy at best epoch | 95.74% | 95.66% |
| Validation accuracy | 92.15% | **92.25%** |
| Test accuracy | 91.76% | **91.87%** |
| Test loss | 0.2820 | **0.2787** |
| Trainable parameters | 765,466 | 969,242 |

VGG19-style has a 0.11 percentage-point higher test accuracy in this recorded run, at the cost of approximately 203,776 additional parameters.

![Fashion-MNIST VGG16-style and VGG19-style comparison](assets/model-results.svg)

The chart is generated from the committed `reports/model-comparison.csv`. It shows the saved validation/test accuracy and parameter counts from the same completed training run.


**Interpretation:** the recorded gap is small. These values describe one run with seed 42, not an average across multiple independent seeds. A more robust model comparison should repeat the experiment across several seeds and report variation, per-class metrics, and a confusion matrix.

### Downloadable model files

| Model | Checkpoint | Size |
|---|---|---:|
| VGG16-style | [`models/vgg16_fashion_mnist.keras`](models/vgg16_fashion_mnist.keras) | 9.39 MB |
| VGG19-style | [`models/vgg19_fashion_mnist.keras`](models/vgg19_fashion_mnist.keras) | 11.87 MB |

The recorded metrics are also available in [`reports/model-comparison.csv`](reports/model-comparison.csv).

## Notebook walkthrough

The [Fashion-MNIST VGG16/VGG19 comparison notebook](notebooks/fashion_mnist_vgg16_vgg19_comparison.ipynb) provides a notebook-based walkthrough of the experiment. The saved result chart shown above is generated from the committed comparison CSV rather than an invented training-history curve.

## Repository contents

~~~text
fashion-mnist-vgg/
├── .github/workflows/
│   ├── fashion-mnist-training.yml
│   └── publish-trained-models.yml
├── assets/
│   ├── fashion-mnist-architecture.svg
│   └── model-results.svg
├── models/
│   ├── vgg16_fashion_mnist.keras
│   └── vgg19_fashion_mnist.keras
├── notebooks/
│   └── fashion_mnist_vgg16_vgg19_comparison.ipynb
├── reports/
│   ├── model-comparison.csv
│   └── smoke-test-status.txt
├── requirements.txt
├── train.py
└── README.md
~~~

### Important files

- `train.py` contains the dataset loader, preprocessing, model builders, callbacks, training loop, checkpoint saving, and comparison CSV export.
- [`notebooks/fashion_mnist_vgg16_vgg19_comparison.ipynb`](notebooks/fashion_mnist_vgg16_vgg19_comparison.ipynb) contains the companion experiment walkthrough, including data loading, preprocessing, model construction, and the training/evaluation flow.
- `models/` contains the published full-run Keras checkpoints.
- `reports/model-comparison.csv` contains the metrics used in the result table.
- `.github/workflows/` contains the automated training and checkpoint-publishing workflows.

## Installation

Use Python 3.11 for the same Python version used by the verified GitHub Actions training run.

Create and activate an environment:

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**
```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file includes TensorFlow, NumPy, Pandas, Matplotlib, and scikit-learn. The training script primarily uses TensorFlow and NumPy; the additional libraries support notebook exploration and analysis.

A compatible CUDA-enabled TensorFlow environment can accelerate local training where supported. CPU training is also possible.

## Train the models

### Quick pipeline smoke test

```bash
python train.py --smoke
```

The smoke mode intentionally uses a reduced subset: 1,024 training images, 512 validation images, 512 test images, and one epoch per model. It checks that the pipeline executes; it is **not** a benchmark and does not save model checkpoints.

### Full VGG16 / VGG19 comparison

```bash
python train.py --epochs 12 --batch-size 64 --width-multiplier 0.5
```

The script:

- Loads and preprocesses Fashion-MNIST.
- Trains VGG16-style and VGG19-style models with the same split.
- Applies early stopping and learning-rate reduction.
- Restores the weights from the best validation-accuracy epoch.
- Evaluates each selected model on the held-out test split.
- Saves the full-run Keras files under `artifacts/`.
- Writes the comparison table to `reports/model-comparison.csv`.

The script accepts the following arguments:

| Argument | Default | Description |
|---|---:|---|
| `--epochs` | 12 | Maximum training epochs |
| `--batch-size` | 64 | Number of images per batch |
| `--width-multiplier` | 0.5 | Scales the base convolution filter counts |
| `--smoke` | disabled | Runs a small one-epoch pipeline check |

## Load a trained checkpoint

The committed checkpoints can be loaded with Keras. Example:

```python
import numpy as np
import tensorflow as tf
from PIL import Image

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

model = tf.keras.models.load_model("models/vgg19_fashion_mnist.keras")

image = Image.open("sample.png").convert("L").resize((32, 32))
x = np.asarray(image, dtype=np.float32)[None, ..., None] / 255.0

probabilities = model.predict(x, verbose=0)[0]
class_id = int(np.argmax(probabilities))

print("Predicted class:", CLASS_NAMES[class_id])
print("Model score:", float(probabilities[class_id]))
```

The input must use the same preprocessing as training: grayscale, resized to 32 × 32, with pixel values scaled to 0–1. The returned softmax score is a model output, not a calibrated confidence guarantee.

## Automated training and publishing

Two GitHub Actions workflows are configured:

1. **Fashion-MNIST Training** runs the full comparison when the training source, requirements, notebook, or workflow changes on `main`, and can also be started manually. It uploads the checkpoints and CSV as a workflow artifact.
2. **Publish Trained Fashion-MNIST Models** downloads the artifact from a successful training run and commits the two `.keras` checkpoints to `models/`.

This keeps the model-generation process traceable while making the latest successful checkpoints directly available to repository visitors.

- [Training workflow history](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/fashion-mnist-training.yml)
- [Model publishing workflow history](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/publish-trained-models.yml)

## Reproducibility notes

- The script sets the TensorFlow/Keras random seed to 42 for each model.
- Both model variants use the same fixed train/validation/test partition.
- The final comparison is based on one recorded full run.
- Hardware, TensorFlow version, CUDA/cuDNN versions, and backend kernels can affect runtime and may produce small numerical differences.
- The checkpoints are committed to the repository; a separate full dataset copy is not stored here because Keras downloads Fashion-MNIST using its dataset loader.

## Limitations

- These are compact VGG-style models, not the original full-width VGG16/VGG19 architectures.
- The experiment reports aggregate accuracy and loss; per-class precision/recall, macro F1, and a confusion matrix are not yet part of the committed comparison report.
- The published table represents one random seed and should not be treated as a statistical comparison across repeated runs.
- The result is specific to Fashion-MNIST and does not imply performance on real-world retail photos or other image datasets.
- The repository does not include a hosted inference API or deployed demo.

## Contributing

Improvements are welcome. Useful contributions include repeated-seed experiments, per-class metrics, confusion-matrix visualizations, architecture ablations, training-time comparisons, and reproducibility fixes.

For a meaningful model comparison, keep the data split and evaluation protocol identical across variants and document any change to the seed, architecture, preprocessing, optimizer, or callbacks.

## License and author

No `LICENSE` file is currently included in this repository. Do not assume the code or trained checkpoints are released under a particular open-source licence until the project owner adds one.

Maintainer: [Ahmed Khaled](https://github.com/ahmed1-khaled).
