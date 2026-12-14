import numpy as np
from PIL import Image

from industrialvision.robustness import corrupt


def test_noise_is_seeded_by_image_and_preserves_input() -> None:
    image = Image.new("L", (32, 32), 128)
    first = corrupt(image, "noise", 0.12, seed=1729, filename="Cr_1.bmp")
    _ = corrupt(image, "noise", 0.12, seed=1729, filename="Cr_2.bmp")
    repeat = corrupt(image, "noise", 0.12, seed=1729, filename="Cr_1.bmp")
    other = corrupt(image, "noise", 0.12, seed=1730, filename="Cr_1.bmp")
    assert np.array_equal(first, repeat)
    assert not np.array_equal(first, other)
    assert np.asarray(image).min() == 128


def test_brightness_saturates_and_gaussian_blur_reduces_an_edge() -> None:
    bright = corrupt(
        Image.new("L", (16, 16), 200), "brightness", 1.5, seed=0, filename="x"
    )
    assert np.asarray(bright).min() == 255
    edge = np.zeros((32, 32), dtype=np.uint8)
    edge[:, 16:] = 255
    blur = corrupt(Image.fromarray(edge), "blur", 1.5, seed=0, filename="x")
    assert 0 < np.asarray(blur)[16, 15] < 128
