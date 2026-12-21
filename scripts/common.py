# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# Helpers shared by the scripts that draw the figures of the README

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.collections  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

out_dir = pathlib.Path(__file__).resolve().parent.parent

background = "#0d1117"
foreground = "#e6edf3"
muted = "#8b949e"
grid = "#30363d"
colours = ["#58a6ff", "#f2a93b", "#56d364", "#f778ba"]

plt.rcParams.update({
    "figure.facecolor": background,
    "axes.facecolor": background,
    "savefig.facecolor": background,
    "text.color": foreground,
    "axes.labelcolor": foreground,
    "axes.edgecolor": grid,
    "xtick.color": muted,
    "ytick.color": muted,
    "font.size": 11,
    "font.family": "DejaVu Sans",
})


def u_f(x):
    """A velocity that turns about the centre of the square [-1, 1]^2."""
    return np.stack((x[1] * (1 - x[0] ** 2), -x[0] * (1 - x[1] ** 2)))


def panels(n, size=3.6, dpi=100):
    """A row of n square panels with no axes over [-1, 1]^2."""
    fig, axs = plt.subplots(1, n, figsize=(n * size, size), dpi=dpi)
    axs = np.atleast_1d(axs)
    for ax in axs:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98,
                        wspace=0.04)
    return fig, axs


def draw_mesh(ax, cell_x, cell_rank=None):
    """Draw the edges of triangles, given as the positions of the three
    vertices of each, over what the axes hold. With the rank of the
    owner of each triangle, the edges between the triangles of two
    processes are drawn heavier."""
    edges = {}
    for i, tri in enumerate(np.round(cell_x, 9)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((tuple(tri[a]), tuple(tri[b]))))
            edges.setdefault(key, []).append(i)
    ax.add_collection(matplotlib.collections.LineCollection(
        list(edges), colors=foreground, linewidths=0.5, alpha=0.45,
        zorder=3))
    if cell_rank is not None:
        between = [e for e, c in edges.items()
                   if len(c) == 2 and cell_rank[c[0]] != cell_rank[c[1]]]
        ax.add_collection(matplotlib.collections.LineCollection(
            between, colors=foreground, linewidths=1.6, zorder=4,
            capstyle="round"))


def dg1_triangulation(V):
    """The triangles of a DG1 space, each with its own three vertices, so
    that Gouraud shading of the DoFs draws the function exactly."""
    x = V.tabulate_dof_coordinates()
    n_cells = V.mesh.topology.index_map(2).size_local
    cells = V.dofmap.list[:n_cells]
    return matplotlib.tri.Triangulation(x[:, 0], x[:, 1], cells)


def frame(fig):
    """The figure as an image."""
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def save_gif(name, frames, fps=12, hold=8, colours=128):
    """Write the frames as a looping GIF that rests on its first frame."""
    palette = [f.quantize(colours, method=Image.Quantize.MEDIANCUT,
                          dither=Image.Dither.NONE) for f in frames]
    durations = [1000 // fps] * len(palette)
    durations[0] *= hold
    palette[0].save(out_dir / name, save_all=True, append_images=palette[1:],
                    duration=durations, loop=0, optimize=True)
    print(name, f"{(out_dir / name).stat().st_size / 1e6:.2f} MB", flush=True)
