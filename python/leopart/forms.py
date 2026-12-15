# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

"""Sums over particles written in UFL.

With `dp = particle_measure(mesh, particles)`, the integral of an
expression against `dp` is the sum of the expression over the particles,

    f * dp = sum_p f(x_p),

for particles at x_p. Test and trial functions and functions of the mesh
are evaluated at the particles, a `ParticleCoefficient` is a field of
the particles, which has a value at each particle and nowhere else, and
`ufl.SpatialCoordinate(mesh)` is the particle's position x_p.
So the mass matrix of the particles on a space, weighted by a particle
field, and the load vector of another field are

    m_p = ParticleCoefficient(mesh, particles, "mass")
    phi_p = ParticleCoefficient(mesh, particles, "phi")
    a = form(m_p * u * v * dp)
    L = form(m_p * phi_p * v * dp)

`form` compiles such a form, and `assemble_matrix`, `assemble_vector`
and `assemble_scalar` assemble it into the matrices and vectors that
DOLFINx assembles into, where other forms can be assembled too.
`apply_lifting` changes a right-hand side for the boundary conditions
that a matrix was assembled with, and `create_matrix` and
`create_matrix_petsc` create a matrix for a bilinear form, for when no
other form on its spaces is at hand to create one from.

`expression` compiles an expression of the same kind that is not summed
but evaluated at each particle, into a field.

`mass_form` and `load_form` are the two forms above without the
weight, the matrix and the right-hand side of the l_2 projection of a
field onto a space, which `leopart.transfer.transfer_to_function`
solves cell by cell on a discontinuous space. They are not compiled:
their kernels are written by hand, and are assembled as other forms
are.

How a form is compiled: at a particle, the integrand is an expression
in the values there of the test and trial functions and of the
coefficients, of which the position is one. FFCx generates that
expression as a kernel, from the integrand with each of them replaced
by a constant on the cell, and for each particle the kernel's small
tensor, over the components of the test and trial functions, is
multiplied by the basis functions at the particle. A test or trial
function whose gradient is in the integrand has its components once for
the value and once more for the derivative in each direction, which are
multiplied by the derivatives of the basis functions at the particle.
The gradient of a function of the mesh is one more coefficient, which
is evaluated at the particles as the function is.

The particles are pulled back to the reference coordinates of their
cells once in an assembly, for the test and trial functions and all the
functions of the mesh, and a basis that several of them have is
tabulated once. So a function in an integrand costs less in a space of
the same element as the test function than in another.
"""

from __future__ import annotations

import dataclasses
import typing

import numpy as np

import basix.ufl
import dolfinx
import leopart.cpp
import ufl
import ufl.classes
from ufl.corealg.map_dag import map_expr_dag
from ufl.corealg.multifunction import MultiFunction
from ufl.corealg.traversal import unique_pre_traversal

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from petsc4py import PETSc

    import numpy.typing as npt

    from leopart.particles import Field, Particles


def particle_measure(
        mesh: dolfinx.mesh.Mesh,
        particles: Particles,
) -> ufl.Measure:
    """The measure of a sum over particles.

    Args:
        mesh: The mesh that the particles are in.
        particles: The particles.

    Returns:
        The measure, of the `custom` integral type, with the particles
        as its subdomain data.
    """
    return ufl.Measure("dc", domain=mesh, subdomain_data=particles)


class ParticleCoefficient(ufl.Coefficient):
    """A field of particles as a coefficient of a form.

    It has a value at each particle only, so it belongs in integrals
    against a `particle_measure` of the same particles, and it has no
    derivatives in space.

    The field is looked up by its name when a form is assembled, and
    read as it is then.
    """

    def __init__(
            self, mesh: dolfinx.mesh.Mesh,
            particles: Particles,
            name: str) -> None:
        """
        Args:
            mesh: The mesh that the particles are in.
            particles: The particles.
            name: The name of the field. A field of one component is a
                scalar, and any other has the field's value shape.
        """
        # An element of values at points, and not of functions that are
        # constant on a cell, whose derivatives UFL takes to be zero
        field = particles.field(name)
        shape = tuple(field.value_shape)
        element = basix.ufl.quadrature_element(
            mesh.basix_cell(),
            value_shape=() if field.value_size == 1 and len(shape) < 2
            else shape, degree=1, dtype=mesh.geometry.x.dtype)
        super().__init__(ufl.FunctionSpace(mesh.ufl_domain(), element))
        self.particles = particles
        self.name = name


@dataclasses.dataclass(frozen=True)
class _FunctionValues:
    """A function of the mesh, not of a mixed space, or its gradient, as
    a coefficient of a form"""

    function: dolfinx.fem.Function
    gradient: bool


class Form:
    """A compiled form of sums over particles, which `form` creates.

    It is assembled by `assemble_matrix`, `assemble_vector` or
    `assemble_scalar`, each of which reads the particles, their fields,
    the functions and the constants of the form as they are then.
    """

    def __init__(
            self, function_spaces: list[dolfinx.fem.FunctionSpace],
            mesh: dolfinx.mesh.Mesh,
            particles: Particles,
            integrand: int, module: typing.Any,
            coefficients: Sequence[ParticleCoefficient | ufl.SpatialCoordinate
                                   | _FunctionValues],
            constants: Sequence[dolfinx.fem.Constant],
            gradients: Sequence[bool]) -> None:
        self._function_spaces = function_spaces
        self._gradients = gradients
        self._mesh = mesh
        self._particles = particles
        self._integrand = integrand
        self._module = module
        self._coefficients = coefficients
        self._constants = constants

    @property
    def rank(self) -> int:
        """The number of arguments: 2 for a bilinear form, 1 for a
        linear form and 0 for a functional"""
        return len(self._function_spaces)

    @property
    def function_spaces(self) -> list[dolfinx.fem.FunctionSpace]:
        """The function spaces of the test and trial functions, in that
        order"""
        return self._function_spaces

    @property
    def dtype(self) -> np.dtype:
        """The scalar type, which is that of the mesh's geometry"""
        return self._mesh.geometry.x.dtype

    def _values(self) -> tuple[
            list[npt.NDArray | tuple[typing.Any, bool]], npt.NDArray]:
        """What the integrand reads, as it is now: its coefficients, of
        which fields and positions are views, and its constants"""
        # Functions are evaluated at the particles by the kernel
        gdim = self._mesh.geometry.dim
        coefficients = [
            (c.function._cpp_object, c.gradient)
            if isinstance(c, _FunctionValues)
            else self._particles.x().data()[:, :gdim]
            if isinstance(c, ufl.SpatialCoordinate)
            else self._particles.field(c.name).data()
            for c in self._coefficients]
        constants = np.concatenate(
            [np.ravel(c.value) for c in self._constants]
            + [np.zeros(0)]).astype(self.dtype)
        return coefficients, constants

    def _assembly(self) -> tuple[
            dolfinx.fem.Form, npt.NDArray,
            dict[tuple[dolfinx.fem.IntegralType, int], npt.NDArray],
            list[npt.NDArray | tuple[typing.Any, bool]]]:
        """What DOLFINx assembles the form from, as the particles are
        now: a DOLFINx form, its constants and its coefficients. The
        DOLFINx form holds views of the arrays in the list returned
        last."""
        coefficients, constants = self._values()
        # Whether the integrand is in the gradient of the test and of
        # the trial function
        gradients = [*self._gradients, False, False][:2]
        cpp_form = leopart.cpp.particle_form(
            [V._cpp_object for V in self._function_spaces], self._mesh,
            self._particles._cpp_object, self._integrand, coefficients,
            gradients)
        coeffs = {(dolfinx.fem.IntegralType.cell, 0):
                  leopart.cpp.cell_coefficients(self._mesh)}
        return dolfinx.fem.Form(cpp_form), constants, coeffs, coefficients


class Expression:
    """A compiled expression at particles, which `expression` creates"""

    def __init__(self, form: Form, shape: tuple[int, ...]) -> None:
        # The linear form whose integrand's tensor is the expression
        self._form = form
        self._shape = shape

    @property
    def ufl_shape(self) -> tuple[int, ...]:
        """The shape of the expression's value"""
        return self._shape

    @property
    def dtype(self) -> np.dtype:
        """The scalar type, which is that of the mesh's geometry"""
        return self._form.dtype

    def eval(self, field: Field) -> None:
        """Set a field to the expression at each particle.

        The particles, their fields, the functions and the constants are
        read as they are now. The field may be one that the expression
        reads, and may be the positions, `particles.x()`: a particle's
        new value depends on the values before the call only. Moved
        particles are not relocated.

        Args:
            field: The field of the expression's particles, with as many
                components as the expression, which are set in row-major
                order.

        Raises:
            RuntimeError: If the field has another number of components,
                a field in the expression is not of the expression's
                scalar type, or the pull-back of a particle to its cell
                does not converge.
            TypeError: If `field` is not of the expression's scalar type.
        """
        form = self._form
        coefficients, constants = form._values()
        leopart.cpp.evaluate_expression(
            form._mesh, form._particles._cpp_object, form._integrand,
            coefficients, constants,
            int(np.prod(self._shape, dtype=np.int64)), field)


class _MassOrLoadForm(Form):
    """The form of `mass_form` or of `load_form`"""

    def __init__(self, V: dolfinx.fem.FunctionSpace, rank: int,
                 particles: Particles, field: Field | None) -> None:
        self._function_spaces = [V] * rank
        self._mesh = V.mesh._cpp_object
        self._particles = particles
        self._field = field

    def _assembly(self) -> tuple[
            dolfinx.fem.Form, npt.NDArray,
            dict[tuple[dolfinx.fem.IntegralType, int], npt.NDArray],
            list[npt.NDArray]]:
        V = self._function_spaces[0]._cpp_object
        particles = self._particles._cpp_object
        cpp_form = (leopart.cpp.mass_form(V, particles)
                    if self._field is None
                    else leopart.cpp.load_form(V, particles, self._field))
        coeffs = {(dolfinx.fem.IntegralType.cell, 0):
                  leopart.cpp.cell_coefficients(V)}
        return (dolfinx.fem.Form(cpp_form), np.zeros(0, dtype=self.dtype),
                coeffs, [])


def mass_form(V: dolfinx.fem.FunctionSpace, particles: Particles) -> Form:
    """The bilinear form of the particles' mass matrix on a function
    space with basis phi_i,

        M_ij = sum_p phi_i(x_p) phi_j(x_p),

    for particles at x_p. On a blocked space each block has this
    matrix, and blocks are not coupled.

    Args:
        V: The function space of the test and trial functions. It may
            be continuous. Its basis must be scalar-valued, possibly
            blocked, and mapped from the reference cell by the
            identity, as for Lagrange elements.
        particles: The particles, in a mesh of the geometry dtype of
            `V`'s.

    Returns:
        The form, which is assembled as one of `form` is. The space's
        basis is checked when it is assembled.
    """
    return _MassOrLoadForm(V, 2, particles, None)


def load_form(V: dolfinx.fem.FunctionSpace, particles: Particles,
              field: Field) -> Form:
    """The linear form of the load vector of a particle field u_p on a
    function space with basis phi_i,

        b_i = sum_p phi_i(x_p) u_p,

    for particles at x_p. On a blocked space, block k is the load of
    the field's kth component.

    Args:
        V: The function space of the test function, as for
            `mass_form`.
        particles: The particles, in a mesh of the geometry dtype of
            `V`'s.
        field: The field of `particles`, of the dtype of the vector
            that the form is assembled into, with one component for
            each block of `V`.

    Returns:
        The form, which is assembled as one of `form` is. The space's
        basis and the field's value size are checked when it is
        assembled.
    """
    return _MassOrLoadForm(V, 1, particles, field)


def _constant_on_cell(
        domain: ufl.Mesh, shape: tuple[int, ...],
        symmetry: bool | None = None) -> ufl.FunctionSpace:
    """The space of functions of a value shape that are constant on a
    cell, whose degrees of freedom are the value's components"""
    return ufl.FunctionSpace(domain, basix.ufl.element(
        "DG", domain.ufl_cell().cellname, 0, shape=shape or None,
        symmetry=symmetry or None, dtype=domain.ufl_coordinate_element().dtype))


def _constant_parts(
        domain: ufl.Mesh, element: basix.ufl._ElementBase,
        symmetry: bool) -> basix.ufl._ElementBase:
    """The element of functions constant on a cell that has the parts
    of a mixed element, each with the value shape of the part it is in
    place of, and with its symmetry if `symmetry`"""
    if element.is_mixed:
        return basix.ufl.mixed_element([
            _constant_parts(domain, e, symmetry)
            for e in element.sub_elements])
    return _constant_on_cell(
        domain, element.reference_value_shape,
        symmetry and getattr(element, "_has_symmetry", None)).ufl_element()


def _parts(f: dolfinx.fem.Function) -> tuple[dolfinx.fem.Function, ...]:
    """The functions that a function of a mixed space is made of, none
    of which is of a mixed space"""
    if not f.ufl_element().is_mixed:
        return (f,)
    return tuple(part for i in range(f.function_space.num_sub_spaces)
                 for part in _parts(f.sub(i)))


class _AtPoint(MultiFunction):
    """Replaces the terminals of an expression, and the gradients of
    terminals, by what stands for their values at a point"""

    def __init__(self, values: dict[ufl.core.expr.Expr, ufl.core.expr.Expr],
                 gradients: dict[ufl.core.expr.Expr, ufl.core.expr.Expr]
                 ) -> None:
        super().__init__()
        self._values = values
        self._gradients = gradients

    expr = MultiFunction.reuse_if_untouched

    def terminal(self, o: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        return self._values.get(o, o)

    def grad(self, o: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        return self._gradients[o.ufl_operands[0]]


def _value_and_gradient(
        argument: ufl.Argument, shape: tuple[int, ...], gdim: int,
) -> tuple[ufl.core.expr.Expr, ufl.core.expr.Expr]:
    """An argument's value and gradient, from an argument that has the
    components of a value of a shape once for the value and once more
    for the derivative in each of gdim directions"""
    size = int(np.prod(shape, dtype=np.int64))
    components = np.array(
        [argument[k] for k in range((1 + gdim) * size)], dtype=object)
    gradient = np.moveaxis(
        components[size:].reshape((gdim, *shape)), 0, -1)
    return (ufl.as_tensor(components[:size].reshape(shape).tolist())
            if shape else components[0], ufl.as_tensor(gradient.tolist()))


def form(
        form: ufl.Form,
        form_compiler_options: dict[str, typing.Any] | None = None,
        jit_options: dict[str, typing.Any] | None = None) -> Form:
    """Compile a form of sums over particles.

    Every integral of the form is against the `particle_measure` of the
    same particles. Its integrand is an expression in

    - test and trial functions, of spaces whose basis is scalar-valued,
      possibly blocked, and mapped from the reference cell by the
      identity, as for Lagrange elements, of mixed spaces of such
      spaces, and of the subspaces of a mixed space, such as
      `W.sub(0)`. The test and the trial space need not be the same;
    - `ParticleCoefficient`s of the particles;
    - `dolfinx.fem.Function`s on the mesh, of any space that
      `leopart.transfer.transfer_to_particles` takes or a mixed space of
      such spaces, which are evaluated at the particles in the cells
      that each assembly visits, and so are their gradients. The values
      of ghost DoFs are read, so the function must have been scattered
      forward;
    - `ufl.SpatialCoordinate(mesh)`, which is the position of the
      particle, as it is at each assembly;
    - `dolfinx.fem.Constant`s,

    and in the first derivatives in space of the test and trial
    functions and of the functions on the mesh, such as `ufl.grad(u)`,
    `ufl.div(u)` and `u.dx(0)`, so that with a particle field of
    quadrature weights the stiffness matrix of the particles is

        a = form(ufl.inner(ufl.grad(u), ufl.grad(v)) * w_p * dp)

    The gradient of a basis function at a particle is that on the
    particle's cell, and costs the cell's Jacobian, or on a cell that
    is not affine a Jacobian for each particle. The gradient of a
    function is that of `leopart.transfer.transfer_gradient_to_particles`,
    which takes a function whose basis is not mapped from the
    reference cell by the identity, such as one of a Raviart-Thomas
    space, on affine cells only. There are no second derivatives, no
    derivatives of a `ParticleCoefficient`, which has no values between
    the particles, and no other geometric
    quantities, such as the cell's volume or a facet's normal. The form
    may be a functional, linear or bilinear, and the derivative of a
    form (`ufl.derivative`) with respect to a `dolfinx.fem.Function` is
    a form too. A derivative with respect to a `ParticleCoefficient` is
    not: its argument has a value for each particle, and not a function
    space.

    The scalar type is that of the mesh's geometry, which is the type
    of the particles' positions, and of the fields, the functions and
    the constants in the form.

    Args:
        form: The form to compile.
        form_compiler_options: Options of FFCx, which generates the
            integrand's kernel. See `dolfinx.jit.ffcx_jit`.
        jit_options: Options of the just-in-time compilation. See
            `dolfinx.jit.ffcx_jit`.

    Returns:
        The compiled form.

    Raises:
        ValueError: If the form is empty, or has an integral that is
            not over particles, integrals over different particles, a
            derivative other than a first derivative of a test or trial
            function or of a function on the mesh, a geometric quantity
            other than the coordinate, or the coordinate of another
            mesh.
        TypeError: If the form has a coefficient or a constant of
            another kind.
    """
    form = ufl.algorithms.expand_derivatives(form)
    integrals = form.integrals()
    if not integrals:
        msg = ("The form is empty: it has no integrals, or the integrands "
               "of all of them are zero.")
        raise ValueError(msg)
    particles = integrals[0].subdomain_data()
    if particles is None or any(
            integral.integral_type() != "custom"
            or integral.subdomain_id() != "everywhere"
            or integral.subdomain_data() is not particles
            for integral in integrals):
        msg = ("Every integral of a particle form is against the "
               "particle_measure of the same particles.")
        raise ValueError(msg)
    integrand = sum(integral.integrand() for integral in integrals)
    nodes = list(unique_pre_traversal(integrand))

    # Every derivative is by now the gradient of a terminal or of a
    # gradient
    operands = [node.ufl_operands[0] for node in nodes
                if isinstance(node, ufl.classes.Grad)]
    of_fields = [o for o in operands if isinstance(o, ParticleCoefficient)]
    if of_fields:
        msg = ("A ParticleCoefficient has no derivatives in space: "
               f"grad({of_fields[0]})")
        raise ValueError(msg)
    second = [o for o in operands if isinstance(o, ufl.classes.Grad)]
    if second:
        msg = f"A particle form has no second derivatives: grad({second[0]})"
        raise ValueError(msg)
    differentiated = {
        o for o in operands
        if isinstance(o, (ufl.Argument, dolfinx.fem.Function))}
    unsupported = [
        node for node in nodes
        if isinstance(node, (ufl.classes.Derivative,
                             ufl.classes.GeometricQuantity))
        and not isinstance(node, ufl.SpatialCoordinate)
        and not (isinstance(node, ufl.classes.Grad)
                 and node.ufl_operands[0] in differentiated)]
    if unsupported:
        msg = ("A particle form has no derivatives other than first "
               "derivatives of its test and trial functions and of "
               "functions on the mesh, and no geometric quantities other "
               f"than the coordinate: {unsupported[0]}")
        raise ValueError(msg)

    # The integrand with every argument, coefficient and constant, and
    # the coordinate, replaced by a constant on a cell with affine
    # geometry
    domain = form.ufl_domain()
    mesh = domain.ufl_cargo()
    dtype = mesh.geometry.x.dtype
    cellname = domain.ufl_cell().cellname
    gdim = mesh.geometry.dim
    affine = ufl.Mesh(basix.ufl.element(
        "Lagrange", cellname, 1, shape=(gdim,), dtype=dtype))
    replacement = {}
    gradient = {}
    arguments = form.arguments()
    for argument in arguments:
        # The components of a mixed space are the blocks of its parts
        element = argument.ufl_function_space().ufl_element()
        constant = (
            _constant_parts(affine, element, True) if element.is_mixed
            else _constant_on_cell(
                affine, argument.ufl_shape,
                getattr(element, "_has_symmetry", None)).ufl_element())
        if argument not in differentiated:
            replacement[argument] = ufl.Argument(
                ufl.FunctionSpace(affine, constant), argument.number(),
                argument.part())
            continue
        # With its gradient, the components once for the value and once
        # more for the derivative in each direction
        replacement[argument], gradient[argument] = _value_and_gradient(
            ufl.Argument(
                ufl.FunctionSpace(affine, basix.ufl.mixed_element(
                    [constant] * (1 + gdim))),
                argument.number(), argument.part()),
            argument.ufl_shape, gdim)
    sources = {}
    for coefficient in form.coefficients():
        if (not isinstance(coefficient, (ParticleCoefficient,
                                         dolfinx.fem.Function))
                or getattr(coefficient, "particles", particles)
                is not particles):
            msg = ("A coefficient of a particle form is a "
                   "ParticleCoefficient of its particles or a "
                   f"dolfinx.fem.Function, not {coefficient!r}.")
            raise TypeError(msg)
        # A function of a mixed space is evaluated part by part, and
        # its values are those of its parts, one part after another,
        # which is how the kernel reads coefficients that follow one
        # another
        element = coefficient.ufl_element()
        parts = (() if isinstance(coefficient, ParticleCoefficient)
                 else _parts(coefficient))
        if element.is_mixed:
            replacement[coefficient] = ufl.Coefficient(ufl.FunctionSpace(
                affine, _constant_parts(affine, element, False)))
        else:
            replacement[coefficient] = ufl.Coefficient(
                _constant_on_cell(affine, coefficient.ufl_shape))
        sources[replacement[coefficient]] = (
            [_FunctionValues(f, False) for f in parts] or [coefficient])
        # Its gradient is a coefficient of its own, with a component
        # for each of the value's and each direction
        if coefficient in differentiated:
            gradient[coefficient] = ufl.Coefficient(_constant_on_cell(
                affine, (*coefficient.ufl_shape, gdim)))
            sources[gradient[coefficient]] = [
                _FunctionValues(f, True) for f in parts]
    for x in nodes:
        if isinstance(x, ufl.SpatialCoordinate):
            if ufl.domain.extract_unique_domain(x) != domain:
                msg = ("The coordinate in a particle form is that of the "
                       "form's mesh.")
                raise ValueError(msg)
            replacement[x] = ufl.Coefficient(
                _constant_on_cell(affine, x.ufl_shape))
            sources[replacement[x]] = [x]
    constants = form.constants()
    for constant in constants:
        if not isinstance(constant, dolfinx.fem.Constant):
            msg = ("A constant of a particle form is a "
                   f"dolfinx.fem.Constant, not {constant!r}.")
            raise TypeError(msg)
        replacement[constant] = ufl.Constant(affine, constant.ufl_shape)

    # One point of weight one: on the reference cell, the integral is
    # the integrand
    tdim = mesh.topology.dim
    dx = ufl.dx(domain=affine, metadata={
        "quadrature_rule": "custom",
        "quadrature_points": np.full((1, tdim), 0.25),
        "quadrature_weights": np.ones(1)})
    pointwise = map_expr_dag(_AtPoint(replacement, gradient), integrand) * dx
    options = {**(form_compiler_options or {}), "scalar_type": dtype}
    ufcx_form, module, _ = dolfinx.jit.ffcx_jit(
        mesh.comm, pointwise, form_compiler_options=options,
        jit_options=jit_options)
    kernel = getattr(ufcx_form.form_integrals[0],
                     f"tabulate_tensor_{np.dtype(dtype).name}")

    # The kernel reads the coefficients that it uses, in this order
    used = pointwise.coefficients()
    coefficients = [
        source for i in range(ufcx_form.num_coefficients)
        for source in sources[
            used[ufcx_form.original_coefficient_positions[i]]]]
    return Form(
        [argument.ufl_function_space() for argument in arguments], mesh,
        particles, int(module.ffi.cast("intptr_t", kernel)), module,
        coefficients, constants,
        [argument in differentiated for argument in arguments])


def expression(
        e: ufl.core.expr.Expr, particles: Particles,
        form_compiler_options: dict[str, typing.Any] | None = None,
        jit_options: dict[str, typing.Any] | None = None) -> Expression:
    """Compile an expression to be evaluated at particles.

    It may hold all that the integrand of a `form` may, except test and
    trial functions: fields of the particles, functions on the mesh and
    their first derivatives, the position and constants. So an update of
    a stress that the particles carry, from a velocity `u`, is

        s_p = ParticleCoefficient(mesh, particles, "stress")
        update = expression(
            s_p + dt * 2 * mu * ufl.sym(ufl.grad(u)), particles)
        update.eval(particles.field("stress"))

    The particles are pulled back to their cells once in an evaluation,
    whatever the number of functions, and not at all without any. For a
    field plus a multiple of one function,
    `leopart.transfer.accumulate_to_particles` does the same without
    compiling anything.

    Args:
        e: The expression, of any shape.
        particles: The particles.
        form_compiler_options: As for `form`.
        jit_options: As for `form`.

    Returns:
        The compiled expression.

    Raises:
        ValueError: If the expression is not on a mesh, has a test or
            trial function, is zero whatever its coefficients, or has
            what `form` raises this error for.
        TypeError: As `form`.
    """
    e = ufl.as_ufl(e)
    domain = ufl.domain.extract_unique_domain(e)
    if domain is None:
        msg = ("The expression is zero, or has no coefficient, constant or "
               "coordinate of a mesh.")
        raise ValueError(msg)
    if ufl.algorithms.extract_arguments(e):
        msg = "An expression at particles has no test or trial functions."
        raise ValueError(msg)

    # The integrand's tensor has an index over the components of a test
    # function: with one of the expression's shape, multiplied by it,
    # the tensor is the expression
    w = ufl.TestFunction(_constant_on_cell(domain, e.ufl_shape))
    linear = ufl.inner(e, w) * particle_measure(domain, particles)
    if ufl.algorithms.expand_derivatives(linear).empty():
        msg = "The expression is zero."
        raise ValueError(msg)
    return Expression(form(linear, form_compiler_options, jit_options),
                      e.ufl_shape)


def create_matrix(
        a: Form,
        block_mode: dolfinx.la.BlockMode | None = None,
) -> dolfinx.la.MatrixCSR:
    """A matrix that a bilinear form of sums over particles can be
    assembled into.

    As `dolfinx.fem.create_matrix`: the matrix couples the DoFs of each
    cell, as the matrix of a mass form on the form's spaces does, so
    forms of integrals over cells on the same spaces can be assembled
    into it too.

    Args:
        a: The bilinear form, from `form` or `mass_form`.
        block_mode: The block mode of the matrix. See
            `dolfinx.fem.create_matrix`.

    Returns:
        The matrix, of the form's scalar type, with zero entries.

    Raises:
        RuntimeError: As `assemble_matrix`.
    """
    cpp_form, _constants, _coeffs, _arrays = a._assembly()
    return dolfinx.fem.create_matrix(cpp_form, block_mode)


def create_matrix_petsc(a: Form, kind: str | None = None) -> PETSc.Mat:
    """A PETSc matrix that a bilinear form of sums over particles can
    be assembled into.

    As `dolfinx.fem.petsc.create_matrix` for one form, with the
    sparsity pattern of `create_matrix`.

    Args:
        a: The bilinear form, from `form` or `mass_form`.
        kind: The PETSc matrix type. See
            `dolfinx.fem.petsc.create_matrix`.

    Returns:
        The matrix, which the caller destroys.

    Raises:
        RuntimeError: As `assemble_matrix`.
    """
    from dolfinx.fem import petsc
    cpp_form, _constants, _coeffs, _arrays = a._assembly()
    return petsc.create_matrix(cpp_form, kind)


def assemble_matrix(
        A: dolfinx.la.MatrixCSR | PETSc.Mat,
        a: Form,
        bcs: Sequence[dolfinx.fem.DirichletBC] | None = None,
        diag: float = 1.0) -> dolfinx.la.MatrixCSR | PETSc.Mat:
    """Add the matrix of a bilinear form of sums over particles to a
    matrix.

    As `dolfinx.fem.assemble_matrix` and
    `dolfinx.fem.petsc.assemble_matrix` into a given matrix: the matrix
    is neither zeroed nor finalised, so that other forms can be
    assembled into it too. Rows and columns of DoFs with a boundary
    condition are left out, and `diag` is put on their diagonal. In a
    `MatrixCSR` it is added, so pass zero if another form's assembly
    sets it. In a PETSc `Mat` it is set, so the value of the last
    assembly stands, and the matrix is to be flushed
    (`A.assemble(PETSc.Mat.AssemblyType.FLUSH)`) before another form is
    assembled into it.

    Args:
        A: The matrix, with a sparsity pattern that couples the DoFs of
            each cell, as the matrix of a mass form on the form's spaces
            has, and as `create_matrix` and `create_matrix_petsc` give.
        a: The bilinear form, from `form` or `mass_form`.
        bcs: Boundary conditions.
        diag: The value put on the diagonal of DoFs with a boundary
            condition.

    Returns:
        `A`.

    Raises:
        RuntimeError: If a space's basis does not qualify, a field is
            not of the form's scalar type, or the pull-back of a
            particle to its cell does not converge.
    """
    cpp_form, constants, coeffs, _arrays = a._assembly()
    if isinstance(A, dolfinx.la.MatrixCSR):
        return dolfinx.fem.assemble_matrix(
            A, cpp_form, bcs, diag, constants=constants, coeffs=coeffs)
    from dolfinx.fem import petsc
    return petsc.assemble_matrix(
        A, cpp_form, bcs, diag, constants=constants, coeffs=coeffs)


def assemble_vector(
        b: npt.NDArray[np.floating] | PETSc.Vec,
        L: Form) -> npt.NDArray[np.floating] | PETSc.Vec:
    """Add the vector of a linear form of sums over particles to a
    vector.

    As `dolfinx.fem.assemble_vector` and
    `dolfinx.fem.petsc.assemble_vector` into a given vector: the vector
    is not zeroed, and the values added to ghost DoFs are left for the
    caller to send to their owners.

    Args:
        b: The vector. An array holds the owned and ghost DoFs, as the
            `array` of a `dolfinx.la.Vector` does.
        L: The linear form, from `form` or `load_form`.

    Returns:
        `b`.

    Raises:
        RuntimeError: As `assemble_matrix`.
    """
    cpp_form, constants, coeffs, _arrays = L._assembly()
    if isinstance(b, np.ndarray):
        dolfinx.fem.assemble_vector(
            b, cpp_form, constants=constants, coeffs=coeffs)
        return b
    from dolfinx.fem import petsc
    return petsc.assemble_vector(
        b, cpp_form, constants=constants, coeffs=coeffs)


def apply_lifting(
        b: npt.NDArray[np.floating] | PETSc.Vec,
        a: Form,
        bcs: Sequence[dolfinx.fem.DirichletBC],
        x0: npt.NDArray[np.floating] | PETSc.Vec | None = None,
        alpha: float = 1.0) -> npt.NDArray[np.floating] | PETSc.Vec:
    """Subtract from a vector what the columns of a bilinear form of
    sums over particles that `assemble_matrix` leaves out would have
    contributed, for the values of their boundary conditions.

    As `dolfinx.fem.apply_lifting` and `dolfinx.fem.petsc.apply_lifting`
    for one form: with A the form's matrix without boundary conditions
    and g the values of the boundary conditions,

        b <- b - alpha A (g - x0)

    over the columns of DoFs with a boundary condition. The values
    added to ghost DoFs are left for the caller to send to their owners,
    and the boundary values are not set in `b`. Other forms assembled
    into the same matrix are lifted by their own calls.

    Args:
        b: The vector. An array holds the owned and ghost DoFs, as the
            `array` of a `dolfinx.la.Vector` does.
        a: The bilinear form, from `form` or `mass_form`.
        bcs: Boundary conditions on the form's trial space.
        x0: A vector of the trial space, of the kind of `b`, with its
            ghost values up to date. Zero if `None`.
        alpha: The scaling of the lifting.

    Returns:
        `b`.

    Raises:
        RuntimeError: As `assemble_matrix`.
    """
    cpp_form, constants, coeffs, _arrays = a._assembly()
    x0 = [] if x0 is None else [x0]
    if isinstance(b, np.ndarray):
        dolfinx.fem.apply_lifting(
            b, [cpp_form], [bcs], x0, alpha, constants=[constants],
            coeffs=[coeffs])
        return b
    from dolfinx.fem import petsc
    return petsc.apply_lifting(
        b, [cpp_form], [bcs], x0, alpha, constants=[constants],
        coeffs=[coeffs])


def assemble_scalar(M: Form) -> np.floating:
    """The value of a functional of sums over particles.

    As `dolfinx.fem.assemble_scalar`, the sum is over the particles of
    this process, and is not summed over the processes.

    Args:
        M: The functional, from `form`.

    Returns:
        The sum over the particles of this process.

    Raises:
        RuntimeError: If a field is not of the form's scalar type.
    """
    cpp_form, constants, coeffs, _arrays = M._assembly()
    return dolfinx.fem.assemble_scalar(
        cpp_form, constants=constants, coeffs=coeffs)
