# Fashion-MNIST VGG

[![Training](https://github.com/ahmed1-khaled/fashion-mnist-vgg-comparison/actions/workflows/fashion-mnist-training.yml/badge.svg)](https://github.com/ahmed1-khaled/fashion-mnist-vgg-comparison/actions/workflows/fashion-mnist-training.yml)

A small image-classification project that compares VGG16-style and VGG19-style convolutional networks on Fashion-MNIST.

![Fashion-MNIST model workflow](assets/fashion-mnist-architecture.svg)

## Models

- VGG16-style network with 13 convolution layers.
- VGG19-style network with 16 convolution layers.
- Batch normalization, dropout, and global average pooling.
- Both models use the same data split and training settings.

The networks use reduced channel widths for common GPUs and modern CPUs. They are custom models trained from scratch, not ImageNet-pretrained models.

## Dataset

Fashion-MNIST contains 70,000 grayscale images across 10 clothing categories. Images are resized to 32 by 32 pixels and scaled to the 0-to-1 range. The training script uses 50,000 training images, 10,000 validation images, and 10,000 test images for a full run.

## Run locally

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run a small pipeline check:

```bash
python train.py --smoke
```

Run the full comparison:

```bash
python train.py --epochs 12 --batch-size 64 --width-multiplier 0.5
```

A CUDA-enabled TensorFlow setup or Google Colab GPU is recommended for faster local training. The self-contained notebook is in the `notebooks/` folder.

## Automated training

The GitHub Actions workflow runs the 12-epoch comparison when training source files are updated on `main`, and can also be started manually from the Actions tab. On success, it uploads both trained model files and `reports/model-comparison.csv` as a downloadable workflow artifact. The workflow uses a hosted CPU runner; runtime depends on runner load.

Model files are kept as workflow artifacts rather than committed to the repository.

## Outputs

A full run saves trained models in `artifacts/` and metrics in `reports/model-comparison.csv`. The small smoke test only checks that the training pipeline runs; it is not a performance benchmark.

## Previous version

The previous notebook in the local Downloads folder reported about 10% test accuracy for both VGG16 and VGG19. Those results were not retained as valid model results. This repository contains a clean training implementation; use the full comparison to produce current metrics.

## Author

Ahmed Khaled
