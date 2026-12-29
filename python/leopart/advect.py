# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Advection of particles in a velocity field, and evolution of their
properties, by explicit Runge-Kutta methods.

`RungeKutta` advances any properties of the particles together, the
positions among them or not, each by its rate of change. To move
particles with a velocity `u`, a function of the mesh:

    stepper = leopart.advect.RungeKutta(
        particles, leopart.advect.tableaus.order2.explicit_midpoint(),
        {"x": u})
    stepper.step(mesh, tree, global_tree, t, dt)

A rate may also be an expression, here for a deformation gradient that
the particles carry:

    F_p = leopart.forms.ParticleCoefficient(mesh, particles, "F")
    rates = {"x": u,
             "F": leopart.forms.expression(ufl.grad(u) * F_p, particles)}

A method is a `ButcherTableau` or a `LowStorageTableau`, and
`tableaus` holds the predefined ones by their order of accuracy.
"""

from __future__ import annotations

import functools
import types
import typing

import dolfinx
import leopart.cpp as _cpp
from leopart.transfer import accumulate_to_particles, transfer_to_particles

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import numpy as np
    import numpy.typing as npt

    from leopart.forms import Expression
    from leopart.particles import Particles, Property
    from leopart.relocate import PeriodicFacetPairing


class ButcherTableau:
    """The Butcher tableau of an explicit Runge-Kutta method of s
    stages,

        c | a
        -----
          | b

    with a an s by s matrix of coefficients, and b and c vectors of s
    coefficients. For each property that evolves, the positions among
    them, the particles carry a property for its value at the start of a
    step, `<name>_start`, and one for its rate of change at each stage i,
    `<name>_rate_<i>`.
    """

    def __init__(self, a: npt.NDArray[np.float64], b: Sequence[float],
                 c: Sequence[float]) -> None:
        """
        Args:
            a: The matrix, a float64 array of shape (s, s).
            b: The s weights of the stages.
            c: The s times of the stages, as fractions of the step.

        Raises:
            RuntimeError: If the shapes do not match.
        """
        self._cpp_object = _cpp.ButcherTableau(a, b, c)

    @property
    def a(self) -> npt.NDArray[np.float64]:
        """The matrix, a read-only view of shape (s, s)"""
        return self._cpp_object.a

    @property
    def b(self) -> npt.NDArray[np.float64]:
        """The weights of the stages, a read-only view"""
        return self._cpp_object.b

    @property
    def c(self) -> npt.NDArray[np.float64]:
        """The times of the stages, a read-only view"""
        return self._cpp_object.c

    @property
    def order(self) -> int:
        """The number of stages"""
        return self._cpp_object.order

    def property_name_start(self, name: str) -> str:
        """The name of the property that holds the value of a property at
        the start of a step.

        Args:
            name: The property that evolves, `"x"` being the positions.
        """
        return self._cpp_object.property_name_start(name)

    def property_name_substep(self, substep_n: int, name: str) -> str:
        """The name of the property that holds the rate of change of a
        property at a stage, which is the velocity for the positions.

        Args:
            substep_n: The stage, the first being 0.
            name: The property that evolves, `"x"` being the positions.
        """
        return self._cpp_object.property_name_substep(substep_n, name)

    def check_and_create_properties(self, particles: Particles,
                                    names: Iterable[str] = ("x",)) -> None:
        """Add to the particles the properties that a step stores its data
        in, of the value shape and type of the property that evolves.
        Those that exist already are used.

        Args:
            particles: The particles.
            names: The properties that evolve, `"x"` being the positions.

        Raises:
            ValueError: If a property to store data in is one that
                evolves, or exists with another value shape or type. No
                property is added.
        """
        self._cpp_object.check_and_create_properties(
            particles._cpp_object, list(names))


class LowStorageTableau:
    """A Runge-Kutta method in low-storage (2N) form: each stage s sets
    dy = A[s] dy + dt f and y = y + B[s] dy, with f the rate of change of
    the property y at time t + c[s] dt. So for each property that evolves,
    the positions among them, the particles carry its increment dy,
    `<name>_increment`, whatever the number of stages, and `<name>_rate`
    if its rate is an expression, which cannot be accumulated as it is
    evaluated.

    Particles advected by one cannot be stopped at facets (the
    `stop_facets` of `leopart.Particles.relocate`): to stop particles,
    use a `ButcherTableau`.
    """

    def __init__(self, order: int, A: npt.NDArray[np.float64],
                 B: npt.NDArray[np.float64],
                 c: npt.NDArray[np.float64]) -> None:
        """
        Args:
            order: The order of accuracy.
            A: The coefficient of dy at each stage, a float64 array.
                `A[0]` is stored as zero.
            B: The coefficient of the update of the property at each
                stage, a float64 array.
            c: The time of each stage, as a fraction of the step, a
                float64 array.

        Raises:
            RuntimeError: If `A`, `B` and `c` differ in size or are
                empty.
        """
        self._cpp_object = _cpp.LowStorageTableau(order, A, B, c)

    @property
    def A(self) -> npt.NDArray[np.float64]:
        """The coefficient of dy at each stage, a read-only view"""
        return self._cpp_object.A

    @property
    def B(self) -> npt.NDArray[np.float64]:
        """The coefficient of the update of the property at each
        stage, a read-only view"""
        return self._cpp_object.B

    @property
    def c(self) -> npt.NDArray[np.float64]:
        """The times of the stages, a read-only view"""
        return self._cpp_object.c

    @property
    def order(self) -> int:
        """The order of accuracy"""
        return self._cpp_object.order

    @property
    def num_stages(self) -> int:
        """The number of stages"""
        return self._cpp_object.num_stages

    def property_name_increment(self, name: str) -> str:
        """The name of the property that holds the increment dy of a
        property.

        Args:
            name: The property that evolves, `"x"` being the positions.
        """
        return self._cpp_object.property_name_increment(name)

    def property_name_rate(self, name: str) -> str:
        """The name of the property that holds the rate of change of a
        property at a stage, if it is an expression.

        Args:
            name: The property that evolves, `"x"` being the positions.
        """
        return self._cpp_object.property_name_rate(name)

    def check_and_create_properties(self, particles: Particles,
                                    names: Iterable[str] = ("x",),
                                    rate_names: Iterable[str] = ()) -> None:
        """Add to the particles the properties that a step stores its data
        in, of the value shape and type of the property that evolves.
        Those that exist already are used.

        Args:
            particles: The particles.
            names: The properties that evolve, `"x"` being the positions.
            rate_names: Those of `names` whose rate is an expression.

        Raises:
            ValueError: If a property to store data in is one that
                evolves, or exists with another value shape or type. No
                property is added.
        """
        self._cpp_object.check_and_create_properties(
            particles._cpp_object, list(names), list(rate_names))


def _wrap(tableau: _cpp.ButcherTableau | _cpp.LowStorageTableau,
          ) -> ButcherTableau | LowStorageTableau:
    cls = (ButcherTableau if isinstance(tableau, _cpp.ButcherTableau)
           else LowStorageTableau)
    wrapped = cls.__new__(cls)
    wrapped._cpp_object = tableau
    return wrapped


def _predefined(cpp_module: types.ModuleType) -> types.SimpleNamespace:
    """The functions of a module of the bindings that create tableaus,
    and of its submodules, returning the classes above"""
    def wrap(create: Callable) -> Callable:
        @functools.wraps(create)
        def wrapped(*args, **kwargs):
            return _wrap(create(*args, **kwargs))
        return wrapped

    return types.SimpleNamespace(**{
        name: _predefined(member) if isinstance(member, types.ModuleType)
        else wrap(member)
        for name, member in vars(cpp_module).items()
        if not name.startswith("_")})


tableaus = _predefined(_cpp.tableaus)
"""The predefined methods, each a function that creates its tableau:
`ButcherTableau`s by order of accuracy,

- `order1.forward_euler()`;
- `order2.generic_alpha(alpha)`, `order2.explicit_midpoint()`,
  `order2.heun()` and `order2.ralston()`;
- `order3.generic_alpha(alpha)`, `order3.heun()`, `order3.wray()`,
  `order3.ralston()` and `order3.ssp()`;
- `order4.classic()`, `order4.kutta1901()` and `order4.ralston()`;

and `LowStorageTableau`s likewise,

- `low_storage.order1.forward_euler()`;
- `low_storage.order2.heun()`;
- `low_storage.order3.williamson()`;
- `low_storage.order4.carpenter_kennedy()`.
"""


class RungeKutta:
    """Advances properties y of particles together by an explicit
    Runge-Kutta method,

        dy_p/dt = f(y_p, x_p, functions of the mesh, t),

    where the positions x may be one of the properties.

    The particles carry more properties for each one that evolves, which
    the tableau names: s + 1 of them for a `ButcherTableau` of s stages,
    and one or two for a `LowStorageTableau`. Those that exist already
    are used, and a step overwrites them, so steppers of the same
    particles can share them.
    """

    def __init__(self, particles: Particles,
                 tableau: ButcherTableau | LowStorageTableau,
                 rates: Mapping[str, Expression | dolfinx.fem.Function],
                 ) -> None:
        """
        Args:
            particles: The particles, to which the properties that a step
                stores its data in are added.
            tableau: The method.
            rates: The rate of change of each property that evolves, by
                the property's name, `"x"` being the positions. It is one
                of

                - a function of the mesh, of the property's value type,
                  evaluated as by `leopart.transfer.transfer_to_particles`:
                  components of the property past the function's, as
                  the third of positions in a 2D mesh, do not change;
                - an expression that `leopart.forms.expression` compiled
                  for `particles`, with as many components as the property
                  and of its value type.

                For a function alone, giving the function is faster than
                an expression of it, and stores less with a
                `LowStorageTableau`. All rates are evaluated before any
                property changes, so their order does not matter.

        Raises:
            ValueError: If a property that a step would store its data
                in is one that evolves, or exists with another value
                shape or type than the property it is for.
        """
        self._particles = particles
        self._tableau = tableau
        self._rates = dict(rates)
        self._properties = {
            name: particles.x if name == "x" else particles.property(name)
            for name in self._rates}

        if isinstance(tableau, LowStorageTableau):
            rate_names = [name for name, rate in self._rates.items()
                          if not isinstance(rate, dolfinx.fem.Function)]
            tableau.check_and_create_properties(
                particles, self._rates, rate_names)
            self._increments = {
                name: particles.property(tableau.property_name_increment(name))
                for name in self._rates}
            self._stage_rate = {
                name: particles.property(tableau.property_name_rate(name))
                for name in rate_names}
        else:
            tableau.check_and_create_properties(particles, self._rates)
            self._start = {
                name: particles.property(tableau.property_name_start(name))
                for name in self._rates}
            self._stage_rates = {
                name: [
                    particles.property(tableau.property_name_substep(i, name))
                    for i in range(tableau.order)]
                for name in self._rates}

    def step(self, mesh: dolfinx.mesh.Mesh,
             tree: dolfinx.geometry.BoundingBoxTree,
             global_tree: dolfinx.geometry.BoundingBoxTree,
             t: float, dt: float,
             stage_callback: Callable[[int, float], typing.Any] | None = None,
             *, periodic: PeriodicFacetPairing | None = None,
             stop_facets: npt.NDArray[np.int32] | None = None,
             relocate: Callable[..., typing.Any] | None = None) -> None:
        """Advance the properties one time step.

        If the positions evolve, the particles are relocated by
        `particles.relocate(mesh, tree, global_tree)` each time they
        change, and otherwise not at all.

        After the step, what `stage_callback` updated is as it was at the
        last stage, and not at the end of the step.

        Args:
            mesh: The mesh that the particles are in.
            tree: The mesh's relocation tree of its owned cells
                (`leopart.relocate.create_relocation_trees`).
            global_tree: The mesh's global relocation tree.
            t: The time at the start of the step.
            dt: The time step.
            stage_callback: Called as `stage_callback(i, t_i)` at each
                stage i, the first being 0, of time t_i, with the
                particles in the state of the stage and before the rates
                are evaluated. It updates the functions and constants
                that the rates read, ghost values included. It must not
                add particles.
            periodic: Periodic boundaries of the mesh, which the
                particles are relocated with. Of the properties, only
                the positions are translated.
            stop_facets: Exterior facets of the mesh at which particles
                leaving the mesh stop, at a stage or at the end of the
                step, instead of being deleted (see
                `leopart.Particles.relocate`). The stages after a stop
                take the rates where the particle stopped, and its other
                properties go on evolving. With a `ButcherTableau` only.
            relocate: Called as `relocate(particles, mesh, tree,
                global_tree)` in place of `particles.relocate`.
                `periodic` and `stop_facets` are then ignored. On a mesh
                with a geometric dimension above the topological, which
                `particles.relocate` does not support, give
                `leopart.Particles.relocate_bbox`. With a
                `LowStorageTableau` it must not stop particles at
                facets.

        Raises:
            ValueError: If `stop_facets` is given with a
                `LowStorageTableau`.
        """
        low_storage = isinstance(self._tableau, LowStorageTableau)
        if low_storage and stop_facets is not None:
            msg = ("A step of a LowStorageTableau cannot stop particles at "
                   "facets: use a ButcherTableau.")
            raise ValueError(msg)

        def relocate_particles() -> None:
            if "x" not in self._properties:
                return
            if relocate is not None:
                relocate(self._particles, mesh, tree, global_tree)
                return
            # The increment of a low-storage method is a displacement, so
            # is not translated
            self._particles.relocate(
                mesh, tree, global_tree, periodic=periodic,
                translated_properties=(
                    [] if low_storage
                    else [self._tableau.property_name_start("x")]),
                stop_facets=stop_facets)

        with dolfinx.common.Timer("leopart::advect::RungeKutta"):
            advance = (self._step_low_storage if low_storage
                       else self._step_butcher)
            advance(t, dt, stage_callback, relocate_particles)

    def _evaluate(self, name: str, prop: Property) -> None:
        """Set a property to the rate of change of the property of a
        name"""
        rate = self._rates[name]
        if isinstance(rate, dolfinx.fem.Function):
            transfer_to_particles(self._particles, prop, rate)
        else:
            prop.interpolate(rate)

    # In the steps below views of the properties do not survive
    # relocation, so none is kept, and the weights are Python floats, as
    # the product of a NumPy scalar and a float32 array would be float64

    def _step_butcher(
            self, t: float, dt: float,
            stage_callback: Callable[[int, float], typing.Any] | None,
            relocate: Callable[[], None]) -> None:
        def set_state(weights: npt.NDArray[np.float64]) -> None:
            """Set each property to its value at the start of the step
            plus dt times a weighted sum of its rates"""
            for name, prop in self._properties.items():
                values = prop.array
                values[:] = self._start[name].array
                for weight, rate in zip(weights, self._stage_rates[name]):
                    if weight != 0:
                        values += float(dt * weight) * rate.array
            relocate()

        for name, prop in self._properties.items():
            self._start[name].array[:] = prop.array
        tableau = self._tableau
        for i in range(tableau.order):
            if i > 0:
                set_state(tableau.a[i, :i])
            if stage_callback is not None:
                stage_callback(i, t + float(tableau.c[i]) * dt)
            for name in self._rates:
                self._evaluate(name, self._stage_rates[name][i])
        set_state(tableau.b)

    def _step_low_storage(
            self, t: float, dt: float,
            stage_callback: Callable[[int, float], typing.Any] | None,
            relocate: Callable[[], None]) -> None:
        tableau = self._tableau
        for i in range(tableau.num_stages):
            if stage_callback is not None:
                stage_callback(i, t + float(tableau.c[i]) * dt)
            A, B = float(tableau.A[i]), float(tableau.B[i])
            for name, rate in self._rates.items():
                increment = self._increments[name]
                if name not in self._stage_rate:
                    accumulate_to_particles(
                        self._particles, increment, A, dt, rate)
                    continue
                stage_rate = self._stage_rate[name]
                self._evaluate(name, stage_rate)
                values = increment.array
                # What an earlier step left is not read, as it may be NaN
                if A == 0:
                    values[:] = 0
                else:
                    values *= A
                values += float(dt) * stage_rate.array
            for name, prop in self._properties.items():
                prop.array += B * self._increments[name].array
            relocate()
