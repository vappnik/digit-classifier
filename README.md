# Handwritten Digit Classifier (Pure NumPy)

I built this project as a college student to learn how neural networks actually work under the hood without relying on PyTorch, TensorFlow, or Keras. Every forward pass, activation function, gradient calculation, and weight update was written by hand in Python using only NumPy, and the exported weights run locally in plain JavaScript inside the browser with no backend server.

## Architectures & 10,000-Image Test Benchmarks

I implemented four different neural network families from scratch and saved three checkpoints per architecture (a 1-epoch weak model, a medium model, and a stronger model, 12 models total). Below are the strongest checkpoints evaluated on the 10,000 held-out MNIST test digits:

| Architecture | Notebook | Checkpoint | Weights | Train Acc | 10k Test Acc | Test Mistakes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **RNN (GRU)** | `RNN_model.ipynb` | 15 epochs, 48 hidden units | 11,578 | 99.68% | **98.62%** | 138 |
| **CNN** | `CNN_model.ipynb` | 30 epochs, 8 conv filters (3x3) | 13,610 | 99.22% | **97.88%** | 212 |
| **MLP** | `MLP_model.ipynb` | 30 epochs, 128 hidden neurons | 101,770 | 99.60% | **97.05%** | 295 |
| **ViT** | `ViT_model.ipynb` | 20 epochs, 32 embed dim (16 patches) | 9,706 | 97.36% | **96.25%** | 375 |

## What Is Inside the Web App

Everything in `web/` runs locally in your browser using the exported weights in `web/models_data.js`:

- **Homepage (`web/homepage.html`):** Overview of the four architectures, dataset preview, and navigation into the sandboxes, training guide, and benchmarks.
- **Single Digit (`web/single.html`):** Draw any digit from 0 to 9, switch across all 12 checkpoints, inspect live hidden neuron weight maps, CNN feature maps, ViT self-attention, or row-by-row GRU memory, compare models side by side, review drawing history, and run a live correction step if a model guesses wrong.
- **Multi-Digit (`web/multi.html`):** Write multi-digit numbers (side by side, diagonal, or stacked), segmented in 2D and classified with a separate mini network graph per digit.
- **How Training Works (`web/training.html`):** Step-by-step interactive guide covering dataset preparation, forward propagation, backpropagation, gradient descent, convolutions, self-attention, and GRU gates.
- **Compare Models (`web/single.html#compare`):** Draw a digit once and pit any combination of your 12 checkpoints side by side across MLP, CNN, ViT, and RNN.
- **Benchmarks (`web/benchmarks.html`):** Interactive 10x10 confusion matrices for all 12 checkpoints, a Mistake Explorer for the hardest digits in the 10k test set (including the 32 digits that fooled all 4 best models), and an accuracy vs. model size plot.
- **60,000 Images (`web/dataset.html`):** Browse real handwritten MNIST training digits.

## Running Locally

Since the web app is static HTML, CSS, and JavaScript, you can run it locally with Python's built-in server:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/web/homepage.html` in your browser.

### Re-exporting Models or Benchmarks (Optional)

If you retrain models in the notebooks (`*.ipynb`) and save new `.npz` files into `models/`:

```bash
python3 web/export_models.py
python3 web/export_benchmarks.py
```

Note: The raw MNIST CSV files (`mnist_train_60000.csv` and `mnist_test_10000.csv`) are not committed to this repository because of GitHub's 100 MB file size limit. If you want to retrain or re-export locally, place them in a `../data/` folder next to the cloned repository.

## Project Structure

```text
digit-classifier/
├── MLP_model.ipynb          # Multilayer Perceptron built from scratch in NumPy
├── CNN_model.ipynb          # Convolutional Neural Network in NumPy
├── ViT_model.ipynb          # Mini Vision Transformer in NumPy
├── RNN_model.ipynb          # Gated Recurrent Unit (GRU) in NumPy
├── models/                  # 12 trained .npz checkpoints (3 tiers x 4 architectures)
├── web/                     # Static browser app, JS inference engine, and export scripts
├── LICENSE
└── README.md
```

## Disclaimer & Credits

- **Educational project:** I built this as a learning sandbox, not a production OCR system or formal scientific benchmark. Small models will misread unusual handwriting, and Softmax always forces a guess between 0 and 9.
- **Dataset:** Trained and evaluated on the MNIST handwritten digit dataset by Yann LeCun, Corinna Cortes, and Christopher J.C. Burges.
- **License:** All rights reserved. This code is public for viewing and portfolio review only (no commercial use or redistribution without permission). See [LICENSE](LICENSE).
