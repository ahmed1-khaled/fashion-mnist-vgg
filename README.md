# Fashion-MNIST VGG

[![Training](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/fashion-mnist-training.yml/badge.svg)](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/workflows/fashion-mnist-training.yml)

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

The GitHub Actions workflow runs the 12-epoch comparison when training source files are updated on `main`, and can also be started manually from the Actions tab. On success, it uploads both trained model files and the comparison report as a workflow artifact. A second workflow automatically publishes the trained checkpoints into `models/` after each successful training run. The training runner uses hosted CPU resources, so runtime depends on runner load.

## Outputs

A full training run publishes these files:

- [VGG16 checkpoint](models/vgg16_fashion_mnist.keras)
- [VGG19 checkpoint](models/vgg19_fashion_mnist.keras)
- [Model comparison report](reports/model-comparison.csv)

The training workflow also keeps a downloadable artifact for reproducibility. The small smoke test only checks that the training pipeline runs; it is not a performance benchmark.

## Previous version

## Latest verified results

Both models completed the full 12-epoch GitHub Actions training run using batch size 64 and width multiplier 0.5. The reported test accuracy is measured on the held-out 10,000-image test split.

| Model | Best epoch | Validation accuracy | Test accuracy | Parameters |
|---|---:|---:|---:|---:|
| VGG16-style | 9 | 92.15% | **91.76%** | 765,466 |
| VGG19-style | 10 | 92.25% | **91.87%** | 969,242 |

The reproducible comparison values are committed in [`reports/model-comparison.csv`](reports/model-comparison.csv). The two trained `.keras` checkpoints are available in the [successful GitHub Actions run artifact](https://github.com/ahmed1-khaled/fashion-mnist-vgg/actions/runs/50246406502).

These values are from one completed run; they are not a multi-seed average.

## Author

Ahmed Khaled
