# Jigsaw Puzzle Image Reconstruction

Project for the **Deep Learning** course in the MSc in Artificial Intelligence at the University of Bologna (2026).

## The task

Each image from STL-10 (96×96 RGB) is cut into a 3×3 grid. The model receives the **9 patches of 28×28 pixels in random order**, with part of their borders removed, and has to produce the full **96×96 image**. So it has to work out where each patch belongs and also fill in the missing border pixels.

Rules from the assignment:
- the solution has to be purely neural (no hand-written matching or search)
- no pretrained models
- fewer than 6 million trainable parameters
- quality is measured with **Mean Absolute Error (MAE)** on the test set

## Model

About **2.1M parameters**, built in Keras:

1. **Patch encoder**: a small CNN, applied to each patch separately, that turns every patch into a 256-dimensional token.
2. **Self-attention**: two Transformer blocks let the 9 patch tokens look at each other, so each token can "see" which patches it might border.
3. **Cross-attention to a position grid**: 9 learned query vectors, one for each cell of the 3×3 grid, attend to the patch tokens. This lets the model pick which content goes in each position without needing an explicit permutation.
4. **Convolutional decoder**: upsamples the ordered grid back to a 96×96 image, which also fills in the eroded borders.

Training used 80k / 10k / 10k images for train / validation / test, the Adam optimizer with MAE loss, early stopping, and learning-rate reduction on plateau.

## Results

| Method | Test MAE (± std) |
|--------|------------------|
| Baseline: every position filled with the mean patch | 0.182 ± 0.001 |
| **My model** | **0.103 ± 0.005** |

The notebook also shows side-by-side plots of the scrambled input, the reconstruction and the original image, and the learning curves.

## Files

- `patches_to_image_spec.ipynb`: data loading, patch generator, baseline, model, training and evaluation
- `best_jigsaw_model.keras`, `jigsaw_model.keras`: saved models

## Running

Open the notebook in Jupyter or Google Colab and run the cells in order. STL-10 (about 2.6 GB) is downloaded automatically by `tf.keras.utils.get_file`.

Requirements: TensorFlow / Keras, NumPy, Matplotlib.
