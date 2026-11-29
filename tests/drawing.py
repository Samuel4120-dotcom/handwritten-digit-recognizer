"""Synthetic drawings that look like the output of the Streamlit canvas."""

import numpy as np
from PIL import Image, ImageDraw

CANVAS_SIZE = 280  # app.py uses a 280 x 280 canvas

# Stroke coordinates for simple digits drawn on the 280 x 280 canvas.
SEVEN = [(70, 70), (200, 70), (120, 220)]
ONE = [(140, 50), (140, 230)]


def draw(points, *, offset=(0, 0), width=20, ink=255, paper=0, alpha=255, mode="RGBA"):
    """Draw a digit stroke and return it as a numpy array.

    The default is what streamlit-drawable-canvas returns: an RGBA array with
    white ink on a black background. `alpha=0` gives a transparent background.
    """
    if mode == "RGBA":
        image = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (paper, paper, paper, alpha))
        colour = (ink, ink, ink, 255)
    else:
        image = Image.new(mode, (CANVAS_SIZE, CANVAS_SIZE), paper)
        colour = ink
    shifted = [(x + offset[0], y + offset[1]) for x, y in points]
    if shifted:
        ImageDraw.Draw(image).line(shifted, fill=colour, width=width, joint="curve")
    return np.array(image)

