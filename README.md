# Fashion-MNIST VGG16 and VGG19 Comparison

A small image-classification project that compares VGG16-style and VGG19-style convolutional networks on Fashion-MNIST.

## Models
- VGG16-style network with 13 convolution layers.
- VGG19-style network with 16 convolution layers.
- Batch normalization, dropout, and global average pooling.
- Both models use the same data split and training settings.

The networks use reduced channel widths for common GPUs and modern CPUs. They are custom models trained from scratch, not ImageNet-pretrained models.

## Dataset
Fashion-MNIST contains 70,000 grayscale images across 10 clothing categories. Images are resized to 32 by 32 pixels and scaled to the 0-to-1 range.

## Run
Install packages with: pip install -r requirements.txt

Run a small pipeline check: python train.py --smoke

Run the full comparison: python train.py --epochs 12 --batch-size 64

A CUDA-enabled TensorFlow setup or Google Colab GPU is recommended for full training. The self-contained notebook is in the notebooks folder.

## Outputs
A full run saves trained models in artifacts and metrics in reports/model-comparison.csv. The small smoke test only checks the pipeline; it is not a performance benchmark.

## Previous version
The previous notebook in the local Downloads folder reported about 10% test accuracy for both VGG16 and VGG19. Those results were not retained as valid model results. This repository contains a clean training implementation; run the full comparison to produce current metrics.

## Author
Ahmed Khaled
