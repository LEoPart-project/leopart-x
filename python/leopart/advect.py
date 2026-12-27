# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Advection of particles in a velocity field, and evolution of their
properties, by explicit Runge-Kutta methods.

A method is a `ButcherTableau` or a `LowStorageTableau`, and
`tableaus` holds the predefined ones by their order of accuracy:

    tableau = leopart.advect.tableaus.order2.explicit_midpoint()
    tableau.check_and_create_properties(particles)
    leopart.advect.rk(mesh, tree, global_tree, particles, tableau,
                      lambda t: u, t, dt)

`rk` advances the positions alone. `RungeKutta` advances any properties
of the particles together, the positions among them or not, each by an
expression for its rate of change:

    F_p = leopart.forms.ParticleCoefficient(mesh, particles, "F")
    stepper = leopart.advect.RungeKutta(
        particles, tableau,
        {"x": leopart.forms.expression(u, particles),
         "F": leopart.forms.expression(ufl.grad(u) * F_p, particles)})
    stepper.step(mesh, tree, global_tree, t, dt)
"""

from __future__ import annotations

import functools
import types
import typing

import leopart.cpp as _cpp

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import numpy as np
    import numpy.typing as npt

    import dolfinx
    from leopart.forms import Expression
    from leopart.particles import Particles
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

    def property_name_start(self, name: str = "x") -> str:
        """The name of the property that holds the value of a property at
        the start of a step.

        Args:
            name: The property that evolves, `"x"` being the positions.
        """
        return self._cpp_object.property_name_start(name)

    def property_name_substep(self, substep_n: int, name: str = "x") -> str:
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
            names: The properties that evolve, `"x"` being the positions,
                which are all that `rk` advances.

        Raises:
            ValueError: If a property to store data in is one that
                evolves, or exists with another value shape or type. No
                property is added.
        """
        self._cpp_object.check_and_create_properties(
            particles._cpp_object, list(names))


class LowStorageTableau:
    """A Runge-Kutta method in low-storage (2N) form: each stage s sets
    dx = A[s] dx + dt u and x = x + B[s] dx, with u the velocity at
    time t + c[s] dt, so the particles carry the one property dx whatever
    the number of stages.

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
            A: The coefficient of dx at each stage, a float64 array.
                `A[0]` is stored as zero.
            B: The coefficient of the update of the positions at each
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
        """The coefficient of dx at each stage, a read-only view"""
        return self._cpp_object.A

    @property
    def B(self) -> npt.NDArray[np.float64]:
        """The coefficient of the update of the positions at each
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

    def property_name_dx(self) -> str:
        """The name of the property dx"""
        return self._cpp_object.property_name_dx()

    def check_and_create_properties(self, particles: Particles) -> None:
        """Add the property dx to the particles, with the value type and
        size of their positions. A property that already has its name is
        taken as dx, and a step overwrites it.

        Args:
            particles: The particles to advect.

        Raises:
            RuntimeError: If a property with the name of dx does not have
                the value size of the positions.
            ValueError: If it does not have their value type.
        """
        self._cpp_object.check_and_create_properties(particles._cpp_object)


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


@typing.overload
def rk(mesh: dolfinx.mesh.Mesh, tree: dolfinx.geometry.BoundingBoxTree,
       global_tree: dolfinx.geometry.BoundingBoxTree, particles: Particles,
       tableau: ButcherTableau | LowStorageTableau,
       velocity_callback: Callable[[float], dolfinx.fem.Function],
       t: float, dt: float, *, periodic: PeriodicFacetPairing | None = None,
       stop_facets: npt.NDArray[np.int32] | None = None) -> None: ...


@typing.overload
def rk(particles: Particles, tableau: ButcherTableau | LowStorageTableau,
       velocity_callback: Callable[[float], dolfinx.fem.Function],
       relocation_callback: Callable[[Particles], typing.Any],
       t: float, dt: float) -> None: ...


def rk(*args, **kwargs):
    """Advance particles one step of a Runge-Kutta method.

    Called in one of two ways. With the mesh and its relocation trees,

        rk(mesh, tree, global_tree, particles, tableau,
           velocity_callback, t, dt, periodic=None, stop_facets=None)

    the particles are relocated in the mesh by
    `particles.relocate(mesh, tree, global_tree)` each time their
    positions change. With a relocation callback,

        rk(particles, tableau, velocity_callback, relocation_callback,
           t, dt)

    `relocation_callback(particles)` is called instead, which is how to
    relocate on a mesh with a geometric dimension above the
    topological, which `relocate` does not support, by
    `relocate_bbox`. The callback of a `LowStorageTableau` must not
    stop particles at facets.

    Args:
        mesh: The mesh that the particles are in.
        tree: The mesh's relocation tree of its owned cells
            (`leopart.relocate.create_relocation_trees`).
        global_tree: The mesh's global relocation tree.
        particles: The particles, with the properties of the tableau's
            `check_and_create_properties`.
        tableau: The method.
        velocity_callback: The velocity at a time: a function of the
            mesh, of the dtype of the particles' positions, with its
            ghost values up to date.
        relocation_callback: Relocates the particles it is given.
        t: The time at the start of the step.
        dt: The time step.
        periodic: Periodic boundaries of the mesh, which the particles
            are relocated with, the stored position at the start of the
            step being translated with them.
        stop_facets: Exterior facets of the mesh at which particles
            leaving the mesh stop, at a stage or at the end of the
            step, instead of being deleted (see
            `leopart.Particles.relocate`). With a `ButcherTableau`
            only.
    """
    # The call with a relocation callback has six arguments, and that
    # with the mesh and its trees eight, besides the two optional ones
    num_args = len(args) + len(kwargs.keys() - {"periodic", "stop_facets"})
    if "relocation_callback" in kwargs or num_args == 6:
        _rk_callback(*args, **kwargs)
    else:
        _rk_mesh(*args, **kwargs)


def _velocity(callback: Callable[[float], dolfinx.fem.Function]) -> Callable:
    return lambda t: callback(t)._cpp_object


def _rk_callback(particles, tableau, velocity_callback, relocation_callback,
                 t, dt) -> None:
    _cpp.rk(particles._cpp_object, tableau._cpp_object,
            _velocity(velocity_callback),
            lambda _: relocation_callback(particles), t, dt)


def _rk_mesh(mesh, tree, global_tree, particles, tableau, velocity_callback,
             t, dt, *, periodic=None, stop_facets=None) -> None:
    kwargs = {"periodic": None if periodic is None else periodic._cpp_object}
    if stop_facets is not None:
        kwargs["stop_facets"] = stop_facets
    _cpp.rk(mesh._cpp_object, tree._cpp_object, global_tree._cpp_object,
            particles._cpp_object, tableau._cpp_object,
            _velocity(velocity_callback), t, dt, **kwargs)


class RungeKutta:
    """Advances properties y of particles together by an explicit
    Runge-Kutta method,

        dy_p/dt = f(y_p, x_p, functions of the mesh, t),

    where the positions x may be one of the properties.

    The particles carry s + 1 more properties for each one that evolves,
    for a method of s stages: `<name>_start`, its value at the start of
    a step, and `<name>_rate_<i>`, its rate of change at stage i. Those
    that exist already are used, and a step overwrites them, so steppers
    of the same particles, and `rk`, can share them.
    """

    def __init__(self, particles: Particles, tableau: ButcherTableau,
                 rates: Mapping[str, Expression]) -> None:
        """
        Args:
            particles: The particles, to which the properties that a step
                stores its data in are added.
            tableau: The method.
            rates: The rate of change of each property that evolves, by
                the property's name, `"x"` being the positions: an
                expression that `leopart.forms.expression` compiled for
                `particles`, with as many components as the property and
                of its value type. All are evaluated before any property
                changes, so their order does not matter.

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

        tableau.check_and_create_properties(particles, self._rates)
        self._start = {
            name: particles.property(tableau.property_name_start(name))
            for name in self._rates}
        self._stage_rates = {
            name: [particles.property(tableau.property_name_substep(i, name))
                   for i in range(len(tableau.b))]
            for name in self._rates}

    def step(self, mesh: dolfinx.mesh.Mesh,
             tree: dolfinx.geometry.BoundingBoxTree,
             global_tree: dolfinx.geometry.BoundingBoxTree,
             t: float, dt: float,
             stage_callback: Callable[[int, float], typing.Any] | None = None,
             *, periodic: PeriodicFacetPairing | None = None) -> None:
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
        """
        def set_state(weights: npt.NDArray[np.float64]) -> None:
            """Set each property to its value at the start of the step
            plus dt times a weighted sum of its rates"""
            for name, prop in self._properties.items():
                # Views do not survive relocation, so none is kept
                values = prop.array
                values[:] = self._start[name].array
                for weight, rate in zip(weights, self._stage_rates[name]):
                    if weight != 0:
                        # With a NumPy scalar the product of a float32
                        # array would be float64
                        values += float(dt * weight) * rate.array
            if "x" in self._properties:
                self._particles.relocate(
                    mesh, tree, global_tree, periodic=periodic,
                    translated_properties=[
                        self._tableau.property_name_start()])

        for name, prop in self._properties.items():
            self._start[name].array[:] = prop.array
        tableau = self._tableau
        for i in range(len(tableau.b)):
            if i > 0:
                set_state(tableau.a[i, :i])
            if stage_callback is not None:
                stage_callback(i, t + float(tableau.c[i]) * dt)
            for name, rate in self._rates.items():
                self._stage_rates[name][i].interpolate(rate)
        set_state(tableau.b)
