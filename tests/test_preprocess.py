"""Tests for the public interface of preprocess.py (Pair 1)."""

import numpy as np
import pytest
from PIL import Image

from drawing import ONE, SEVEN, draw
from preprocess import is_blank, preprocess, preprocess_for_classical, preprocess_for_cnn


def bounding_box(image):
    rows = np.where(image.max(axis=1) > 0)[0]
    cols = np.where(image.max(axis=0) > 0)[0]
    return rows[-1] - rows[0] + 1, cols[-1] - cols[0] + 1


def centre_of_mass(image):
    ys, xs = np.indices(image.shape)
    total = image.sum()
    return (ys * image).sum() / total, (xs * image).sum() / total


# ----- Output shape, type and value range ---------------------------------

def test_cnn_output_is_a_28x28_float32_grid(seven):
    result = preprocess_for_cnn(seven)
    assert result.shape == (28, 28)
    assert result.dtype == np.float32


def test_flat_output_has_784_values_in_the_same_order(seven):
    flat = preprocess_for_classical(seven)
    assert flat.shape == (784,)
    assert flat.dtype == np.float32
    np.testing.assert_array_equal(flat, preprocess_for_cnn(seven).reshape(784))


def test_pixels_are_normalised_between_0_and_1(seven):
    result = preprocess_for_cnn(seven)
    assert result.min() >= 0.0
    assert result.max() == pytest.approx(1.0)


def test_background_is_black_and_ink_is_white(seven):
    result = preprocess_for_cnn(seven)
    corners = [result[0, 0], result[0, -1], result[-1, 0], result[-1, -1]]
    assert corners == [0.0, 0.0, 0.0, 0.0]
    assert (result > 0.5).sum() > 20  # a visible white stroke remains


@pytest.mark.parametrize(
    "mode, expected_shape", [("2d", (28, 28)), ("cnn", (28, 28)), ("flat", (784,)), ("classical", (784,))]
)
def test_mode_names(seven, mode, expected_shape):
    assert preprocess(seven, mode=mode).shape == expected_shape


def test_unknown_mode_is_rejected(seven):
    with pytest.raises(ValueError):
        preprocess(seven, mode="3d")


# ----- MNIST-style framing -------------------------------------------------

def test_digit_fits_the_mnist_20x20_box_and_is_centred(seven):
    result = preprocess_for_cnn(seven)
    height, width = bounding_box(result)
    assert max(height, width) <= 20
    com_y, com_x = centre_of_mass(result)
    assert com_y == pytest.approx(13.5, abs=1.0)
    assert com_x == pytest.approx(13.5, abs=1.0)


def test_position_on_the_canvas_does_not_change_the_result():
    top_left = preprocess_for_cnn(draw(SEVEN, offset=(-50, -40)))
    bottom_right = preprocess_for_cnn(draw(SEVEN, offset=(60, 40)))
    np.testing.assert_allclose(top_left, bottom_right, atol=1e-6)


def test_tall_thin_digit_keeps_its_shape(one):
    height, width = bounding_box(preprocess_for_cnn(one))
    assert height == 20
    assert width < 8


# ----- Different kinds of input --------------------------------------------

def test_transparent_canvas_background_is_treated_as_black(seven):
    transparent = draw(SEVEN, alpha=0)
    np.testing.assert_allclose(preprocess_for_cnn(transparent), preprocess_for_cnn(seven), atol=1e-6)


def test_dark_ink_on_white_paper_is_inverted(seven):
    paper = draw(SEVEN, ink=0, paper=255, mode="L")
    result = preprocess_for_cnn(paper)
    assert result[0, 0] == 0.0
    np.testing.assert_allclose(result, preprocess_for_cnn(seven), atol=1e-6)


def test_file_path_pil_image_and_float_array_give_the_same_result(seven, tmp_path):
    expected = preprocess_for_cnn(seven)
    path = tmp_path / "digit.png"
    Image.fromarray(seven).save(path)
    grey = draw(SEVEN, mode="L")

    np.testing.assert_allclose(preprocess_for_cnn(str(path)), expected, atol=1e-6)
    np.testing.assert_allclose(preprocess_for_cnn(path), expected, atol=1e-6)
    np.testing.assert_allclose(preprocess_for_cnn(Image.fromarray(seven)), expected, atol=1e-6)
    np.testing.assert_allclose(preprocess_for_cnn(grey / 255.0), expected, atol=1e-6)


def test_faint_background_noise_next_to_a_digit_is_removed(seven):
    rng = np.random.default_rng(0)
    noisy = seven.copy()
    background = noisy[:, :, 0] == 0
    noise = rng.integers(0, 20, size=background.sum(), dtype=np.uint8)
    for channel in range(3):
        noisy[:, :, channel][background] = noise
    np.testing.assert_allclose(preprocess_for_cnn(noisy), preprocess_for_cnn(seven), atol=1e-6)


# ----- Blank and invalid input ---------------------------------------------

@pytest.mark.parametrize(
    "blank",
    [
        draw([]),                              # untouched black canvas
        draw([], alpha=0),                     # fully transparent canvas
        draw([], paper=255, mode="L"),         # empty white sheet of paper
    ],
    ids=["black", "transparent", "white"],
)
def test_blank_drawings_become_all_black(blank):
    result = preprocess_for_cnn(blank)
    assert result.shape == (28, 28)
    assert not result.any()
    assert is_blank(blank)


def test_a_drawn_digit_is_not_blank(seven):
    assert not is_blank(seven)


@pytest.mark.parametrize(
    "invalid", [np.zeros(784), np.zeros((28, 28, 2))], ids=["1d-array", "two-channels"]
)
def test_unsupported_array_shapes_raise_value_error(invalid):
    with pytest.raises(ValueError):
        preprocess_for_cnn(invalid)
