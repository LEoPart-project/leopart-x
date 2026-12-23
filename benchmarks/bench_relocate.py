# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Move every particle, then relocate them all.

Methods:
  walk: Particles.relocate, which walks from each particle's cell to the
        cell containing it, hands particles whose walk ends in a ghost
        cell over to the rank owning it, and falls back to the global
        search for particles whose walk fails, e.g. those moving too far.
  bbox: Particles.relocate_bbox, the global bounding box search alone.

Motions:
  small:   up to half a cell, as one Runge-Kutta stage typically moves
           particles. Most stay in their cell or move to a neighbour.
  reflect: through the centre of the domain, so most particles change
           rank, most further than a walk may go. This exercises the
           global search and communication.

The particles carry --num-properties scalar properties, which relocation
communicates along with the positions."""

import common
import numpy as np

import leopart

DEFAULT_PPC = 10


def small_step(x, gdim, h):
    # Up to h/2 in each component, vanishing on the boundary of the unit
    # square or cube, and monotone, so particles stay in the domain
    a = 0.5 * h
    y = x.copy()
    for i in range(gdim):
        j = (i + 1) % gdim
        y[:, i] += (a * 4.0 * x[:, i] * (1.0 - x[:, i])
                    * np.sin(2.0 * np.pi * x[:, j]))
    return y


def reflect(x, gdim, h):
    return 1.0 - x


MOTIONS = {"small": small_step, "reflect": reflect}
METHODS = {"walk": "relocate", "bbox": "relocate_bbox"}


class Relocate(common.Benchmark):
    name = "relocate"

    def add_arguments(self, parser):
        parser.add_argument("--motion", choices=MOTIONS, default="small")
        parser.add_argument("--method", choices=METHODS, default="walk")
        parser.add_argument("--num-properties", type=int, default=2,
                            help="Scalar properties carried by each particle")

    def setup(self, mesh, args, state):
        state["trees"] = leopart.relocate.create_relocation_trees(mesh)

    def create_particles(self, mesh, args, state):
        ptcls = common.fill_mesh(
            mesh, common.default_np_per_cell(args, DEFAULT_PPC))
        for i in range(args.num_properties):
            ptcls.add_property(f"f{i}", ())
            ptcls.property(f"f{i}").array[:] = float(i)
        return ptcls

    def prepare(self, mesh, args, state):
        ptcls = state["ptcls"]
        x = ptcls.x().array
        x[:] = MOTIONS[args.motion](x, mesh.geometry.dim, 1.0 / state["n"])

    def run(self, mesh, args, state):
        ptcls = state["ptcls"]
        getattr(ptcls, METHODS[args.method])(mesh,
                                             *state["trees"])

    def config(self, args, state):
        return {"ppc": common.default_np_per_cell(args, DEFAULT_PPC),
                "motion": args.motion, "method": args.method,
                "num_properties": args.num_properties}


if __name__ == "__main__":
    common.main(Relocate())
