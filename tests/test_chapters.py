"""Small checks for the chapter scripts.

Run with:  python -m pytest -q
Each chapter file is loaded with runpy, so the scripts stay plain scripts.
"""
import os
import pathlib
import runpy
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted(ROOT.glob("chapter_*/*.py"))


def load(relative_path):
    """Run a chapter script and return its global names."""
    return runpy.run_path(str(ROOT / relative_path), run_name="chapter")


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_script_runs(script):
    env = dict(os.environ, MPLBACKEND="Agg")
    result = subprocess.run([sys.executable, str(script)], capture_output=True,
                            text=True, env=env, timeout=120)
    assert result.returncode == 0, result.stderr


def test_chapter_2_single_neuron_gives_4_8(capsys):
    load("chapter_2_coding_first_neurons/2.1_single_neuron.py")
    assert capsys.readouterr().out.strip() == "4.8"


def test_chapter_2_layer_with_numpy_matches_plain_python():
    plain = load("chapter_2_coding_first_neurons/2.3_a_layer_of_neurons.py")["layer_outputs"]
    numpy_version = load("chapter_2_coding_first_neurons/2.5_a_layer_of_neurons_with_numpy.py")["outputs"]
    assert np.allclose(plain, [4.8, 1.21, 2.385])
    assert np.allclose(plain, numpy_version)


def test_chapter_4_softmax_rows_sum_to_one():
    g = load("chapter_4_activation_function/4.4_softmax_activation_on_batch.py")
    softmax = g["Activation_softmax"]()
    softmax.forward(np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]]))
    # The second row would overflow without subtracting the row maximum.
    assert np.allclose(softmax.output.sum(axis=1), 1.0)
    assert np.allclose(softmax.output[1], [1 / 3, 1 / 3, 1 / 3])


def test_chapter_5_loss_of_a_confident_right_answer():
    g = load("chapter_5_calculating_network_error_with_loss/5.1_categorical_cross_entropy_loss.py")
    assert g["loss"] == pytest.approx(-np.log(0.7))


def test_chapter_6_random_search_keeps_the_best_weights():
    # Before the fix the script never updated lowest_loss, so every random
    # change was kept and the loss climbed to about 10.7.
    g = load("chapter_6_introduction_to_optimizations/6.1_optimization_by_random_weights_and_biases.py")
    assert g["lowest_loss"] < 0.5


def test_chapter_9_relu_layer_update_uses_relu_gradient():
    g = load("chapter_9_backpropagation/9.7_backward_pass_relu.py")
    expected = np.dot(g["inputs"].T, g["drelu"])
    start = np.array([[0.2, 0.8, -0.5, 1],
                      [0.5, -0.91, 0.26, -0.5],
                      [-0.26, -0.27, 0.17, 0.87]]).T
    assert np.allclose(g["weights"], start - 0.001 * expected)


def test_chapter_9_dense_and_relu_backward_match_numerical_gradient():
    g = load("chapter_9_backpropagation/9.8_layer_dense_and_activation_relu_with_backward_function.py")
    np.random.seed(1)
    dense, relu = g["Layer_Dense"](3, 4), g["Activation_ReLU"]()
    x = np.random.randn(5, 3)

    def total(w):
        dense.weights = w
        dense.forward(x)
        relu.forward(dense.output)
        return relu.output.sum()

    w0 = dense.weights.copy()
    total(w0)
    relu.backward(np.ones_like(relu.output))
    dense.backward(relu.dinputs)

    numerical = np.zeros_like(w0)
    # nnfs.init() (called by other chapter scripts) makes np.dot work in
    # float32, so use a step that is still accurate in float32. The sum of
    # ReLU outputs is piecewise linear, so a larger step loses nothing.
    h = 1e-3
    for i in np.ndindex(w0.shape):
        up, down = w0.copy(), w0.copy()
        up[i] += h
        down[i] -= h
        numerical[i] = (total(up) - total(down)) / (2 * h)
    assert np.allclose(dense.dweights, numerical, atol=1e-3)


def test_chapter_9_combined_softmax_loss_gradient_matches_separate_steps():
    g = load("chapter_9_backpropagation/9.12_full_code_upto_backpropagation.py")
    softmax_outputs = np.array([[0.7, 0.1, 0.2],
                                [0.1, 0.5, 0.4],
                                [0.02, 0.9, 0.08]])
    class_targets = np.array([0, 1, 1])

    combined = g["Activation_Softmax_Loss_CategoricalCrossentropy"]()
    combined.backward(softmax_outputs, class_targets)

    activation = g["Activation_Softmax"]()
    activation.output = softmax_outputs
    loss = g["Loss_CategoricalCrossEntropy"]()
    loss.backward(softmax_outputs, class_targets)
    activation.backward(loss.dinputs)

    assert np.allclose(combined.dinputs, activation.dinputs)
