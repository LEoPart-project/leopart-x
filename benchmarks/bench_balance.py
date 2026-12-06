# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Bounding the number of particles in each cell
(leopart.cpp.balance_particles_per_cell). Of the cells, a fraction hold
half the particles of the others and are filled, the new particles
taking a vector CG function's value, and the same fraction hold twice
as many and are cut down. With ``--fraction 0`` every cell is within
the bounds, which is the cost of a call that finds nothing to do."""

import common
import numpy as np

import leopart.cpp as pyleopart

DEFAULT_PPC = 10


class Balance(common.Benchmark):
    name = "balance"

    def add_arguments(self, parser):
        parser.add_argument(
            "--fraction", type=float, default=0.1,
            help="Fraction of the cells to fill, and of the cells to "
                 "cut down")

    def setup(self, mesh, args, state):
        state["u"] = common.velocity_function(mesh, args.degree)
        ppc = common.default_np_per_cell(args, DEFAULT_PPC)
        tdim = mesh.topology.dim
        num_cells = mesh.topology.index_map(tdim).size_local
        np_per_cell = np.full(num_cells, ppc, dtype=np.int32)
        stride = round(1 / args.fraction) if args.fraction > 0 else 0
        if stride > 0:
            np_per_cell[0::2 * stride] = ppc // 2
            np_per_cell[stride::2 * stride] = 2 * ppc
        state["ppc"] = ppc
        state["np_per_cell"] = np_per_cell
        state["cells"] = np.arange(num_cells, dtype=np.int32)

    def create_particles(self, mesh, args, state):
        x, cells = pyleopart.mesh_fill(
            mesh._cpp_object, state["np_per_cell"], state["cells"], seed=1)
        ptcls = pyleopart.Particles(mesh.comm, x, cells)
        ptcls.add_field("u", [mesh.geometry.dim])
        return ptcls

    def prepare(self, mesh, args, state):
        # The kernel leaves every cell within the bounds
        state["ptcls"] = None
        state["ptcls"] = self.create_particles(mesh, args, state)

    def run(self, mesh, args, state):
        ppc = state["ppc"]
        pyleopart.balance_particles_per_cell(
            state["ptcls"], mesh._cpp_object, ppc - ppc // 4,
            ppc + ppc // 4, [("u", state["u"]._cpp_object)])

    def config(self, args, state):
        return {"ppc": state["ppc"], "fraction": args.fraction,
                "space": "CG", "value_shape": "gdim"}


if __name__ == "__main__":
    common.main(Balance())
