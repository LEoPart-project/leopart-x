# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""One explicit Runge-Kutta step (leopart.advect.rk) in a steady cellular
flow, with a time step of half a cell. Each stage interpolates the
velocity and relocates every particle."""

import common

import leopart

DEFAULT_PPC = 10

TABLEAUS = {
    1: leopart.advect.tableaus.order1.forward_euler,
    2: leopart.advect.tableaus.order2.heun,
    3: leopart.advect.tableaus.order3.ssp,
    4: leopart.advect.tableaus.order4.classic,
}

LOW_STORAGE_TABLEAUS = {
    1: leopart.advect.tableaus.low_storage.order1.forward_euler,
    2: leopart.advect.tableaus.low_storage.order2.heun,
    3: leopart.advect.tableaus.low_storage.order3.williamson,
    4: leopart.advect.tableaus.low_storage.order4.carpenter_kennedy,
}


class RungeKutta(common.Benchmark):
    name = "rk"

    def add_arguments(self, parser):
        parser.add_argument("--rk-order", type=int, choices=TABLEAUS,
                            default=4)
        parser.add_argument(
            "--low-storage", action="store_true",
            help="Use the low-storage method of the order, which keeps "
                 "one property whatever its number of stages; that of "
                 "order 4 has five stages")

    def setup(self, mesh, args, state):
        state["trees"] = leopart.relocate.create_relocation_trees(mesh)
        state["u"] = common.velocity_function(mesh, args.degree)
        tableaus = LOW_STORAGE_TABLEAUS if args.low_storage else TABLEAUS
        state["tableau"] = tableaus[args.rk_order]()
        # The flow speed is at most 1
        state["dt"] = 0.5 / state["n"]
        state["t"] = 0.0

    def create_particles(self, mesh, args, state):
        ptcls = common.fill_mesh(
            mesh, common.default_np_per_cell(args, DEFAULT_PPC))
        state["tableau"].check_and_create_properties(ptcls)
        return ptcls

    def run(self, mesh, args, state):
        u = state["u"]
        leopart.advect.rk(
            mesh, *state["trees"], state["ptcls"], state["tableau"],
            lambda t: u, state["t"], state["dt"])
        state["t"] += state["dt"]

    def config(self, args, state):
        return {"ppc": common.default_np_per_cell(args, DEFAULT_PPC),
                "rk_order": args.rk_order,
                "low_storage": args.low_storage, "space": "CG",
                "value_shape": "gdim"}


if __name__ == "__main__":
    common.main(RungeKutta())
