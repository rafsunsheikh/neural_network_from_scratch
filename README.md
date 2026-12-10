# Neural network from scratch

Python and NumPy code I wrote while working through chapters 2 to 9 of
*Neural Networks from Scratch in Python* by Harrison Kinsley and Daniel Kukieła
(https://nnfs.io). It starts with one neuron and ends with a small network that
computes its gradients by backpropagation. It is study code: useful if you are
reading the same book and want to compare notes or run each step.

Project page: https://rafsunsheikh.github.io/neural_network_from_scratch/

## What each chapter builds

| Folder | What it builds |
| --- | --- |
| `chapter_2_coding_first_neurons` | One neuron, then a layer of neurons, in plain Python and in NumPy, then a batch of inputs |
| `chapter_3_adding_layers` | Two layers in a row, the spiral training data, and a `Layer_Dense` class |
| `chapter_4_activation_function` | ReLU and softmax, including the trick that stops softmax overflowing |
| `chapter_5_calculating_network_error_with_loss` | Categorical cross-entropy loss and accuracy |
| `chapter_6_introduction_to_optimizations` | Training by random tweaks to the weights, on simple vertical data |
| `chapter_7_Derivatives` | Slopes and numerical derivatives, with plots of tangent lines |
| `chapter_9_backpropagation` | The backward pass for dense layers, ReLU, softmax and the loss, ending in a full forward and backward run |

There is no chapter 8 folder. The code stops before chapter 10 (optimizers).

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib nnfs pytest

python chapter_9_backpropagation/9.12_full_code_upto_backpropagation.py
python -m pytest -q
```

Last run: 43 tests passed on Python 3.14.6 with NumPy 2.5.5, Matplotlib 3.11.2,
nnfs 0.5.1 and pytest 9.2.0.

Two helper scripts make the numbers and pictures on the project page:

- `python tools/run_all.py` runs every chapter script and saves its printed
  output to `docs/outputs.json` and its plots to `docs/img/`.
- `python tools/ch6_loss_curves.py` runs the chapter 6 script before and after
  the fix and saves both loss curves to `docs/ch6-loss.json`.

## Fixes made when tidying up

- `9.12` was cut off part way through a loop. It now has the full softmax
  backward step, the loss classes and a short demo run.
- `9.7` used the wrong array for the weight gradient (`dvalues` instead of `drelu`).
- `9.8` used names that did not exist in `Layer_Dense`, and ReLU did not keep its inputs.
- `9.9` was missing `import numpy as np`.
- `6.1` kept every random tweak, even the bad ones, so the loss rose to about
  10.7. It now goes back to the best weights, and the loss ends at about 0.17
  with 93% accuracy.
- `4.4`, `5.3`, `5.4` and `6.1` now call `nnfs.init()` so each run gives the same numbers.

## Credits

- The book: *Neural Networks from Scratch in Python* by Harrison Kinsley and
  Daniel Kukieła, https://nnfs.io. Most of this code follows the book's
  listings closely, often line for line. The book's code is published at
  https://github.com/Sentdex/nnfs_book under the MIT licence; its notice is in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The `nnfs` package (`spiral_data`, `vertical_data`, `nnfs.init`):
  https://github.com/Sentdex/nnfs, MIT licence, copyright 2020 Harrison Kinsley.
- Page fonts: Newsreader and JetBrains Mono, both under the SIL Open Font Licence 1.1.

## Licence

This repository does not have a licence yet. Until one is added, the default
copyright rules apply to my own changes. The code that follows the book stays
under the book's MIT licence (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
