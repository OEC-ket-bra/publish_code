"""The animations' files: their frames, each a figure, written as one looping gif at one speed, or a frame alone as a png."""

from __future__ import annotations

import io

FRAME_MS = 60  # how long a frame of an animation is shown, in milliseconds


def write_frame(fig, path, dpi):
    """One frame alone, ``fig``, as a png at ``dpi`` (closed once written)."""
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def write_gif(figures, path, dpi):
    """The frames ``figures`` (each a figure, drawn when it is asked for and closed once it is read) as a gif at ``dpi`` that
    loops, each frame shown FRAME_MS. Returns the number of frames."""
    import matplotlib.pyplot as plt
    from PIL import Image

    frames = []
    for fig in figures:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    return len(frames)
