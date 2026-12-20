# Copyright (c) 2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

# A proof of concept: Sod's shock tube for the compressible Euler
# equations of an ideal gas,
#
#     rho_t + (rho u)_x = 0,
#     (rho u)_t + (rho u^2 + p)_x = 0,
#     (rho E)_t + ((rho E + p) u)_x = 0,
#
# with the transport done by particles. The particles and the mesh both
# hold the conserved variables rho, rho u and rho E, the mesh as a
# constant on each cell. A time step splits the pressure from the
# transport, as Lagrange-remap finite volume schemes do:
#
# 1. the acoustic step, on the mesh: the acoustic Riemann solution of
#    the two cells of each facet gives a velocity u* and a pressure p*
#    there, and from them each cell's change of volume and its
#    increments of momentum and energy. This step holds the scheme's
#    only dissipation, that of an upwind flux, which acts where u and p
#    jump, at a shock, and not at a contact. With reconstruct = True
#    the two states of a facet are the cells' fields extended to it
#    with slopes limited by minmod, which makes the step second order
#    in smooth flow; with False they are the cells' constants;
# 2. the particles take the increments of their cells;
# 3. the particles move with the continuous velocity that is u* on each
#    facet;
# 4. each mesh field is fitted to the particles by the PDE-constrained
#    projection, among the functions that satisfy its conservation law
#    over the step, with the flux through a facet that of the
#    projection's flux variable moving with u*;
# 5. the number of particles in each cell is bounded, new particles
#    taking the mesh fields.
#
# Across a contact u and p do not jump, the increments of step 2
# vanish, and the particles carry their densities unchanged: nothing
# smears the contact as the upwind transport of a finite volume scheme
# does. The limiter is in step 1 alone, and the transport has none.
# The mesh fields are compared with the exact solution, and with the
# finite volume scheme that has the same step 1 and first order upwind
# transport in place of steps 2 to 5.

from mpi4py import MPI
from petsc4py import PETSc

import numpy as np

import dolfinx
import dolfinx.fem.petsc
import leopart
import ufl

nx = 100
np_per_cell, np_min, np_max = 20, 10, 40
t_max = 0.2
cfl = 0.25
reconstruct = True
gamma = 1.4
x0 = 0.5
left, right = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)  # rho, u, p
names = ("rho", "rho u", "rho E")


def conserved(rho, u, p):
    return rho, rho * u, p / (gamma - 1) + 0.5 * rho * u**2


def primitive(rho, m, E):
    return rho, m / rho, (gamma - 1) * (E - 0.5 * m**2 / rho)


def exact(x, t):
    """rho, u and p of the exact solution, which has a rarefaction on
    the left and a shock on the right, and the velocity of its contact
    and the densities either side of it"""
    (rl, ul, pl), (rr, ur, pr) = left, right
    g1, g2 = (gamma - 1) / (2 * gamma), (gamma - 1) / (gamma + 1)
    cl, cr = np.sqrt(gamma * pl / rl), np.sqrt(gamma * pr / rr)

    # Newton's method for the pressure between the two waves, at which
    # the velocities behind them are equal
    p = 0.5 * (pl + pr)
    for _ in range(50):
        shock = np.sqrt(2 / ((gamma + 1) * rr * (p + g2 * pr)))
        f_r = (p - pr) * shock
        f_l = 2 * cl / (gamma - 1) * ((p / pl)**g1 - 1)
        df = (shock * (1 - 0.5 * (p - pr) / (p + g2 * pr))
              + (p / pl)**(g1 - 1) / (rl * cl))
        dp = (f_l + f_r + ur - ul) / df
        p -= dp
        if abs(dp) < 1e-14 * p:
            break
    u = ul - 2 * cl / (gamma - 1) * ((p / pl)**g1 - 1)
    rho_l, c_l = rl * (p / pl)**(1 / gamma), cl * (p / pl)**g1
    rho_r = rr * (p / pr + g2) / (g2 * p / pr + 1)
    shock_speed = ur + cr * np.sqrt((1 - g1) * p / pr + g1)

    xi = (x - x0) / t
    c_fan = np.clip(2 / (gamma + 1) * (cl + 0.5 * (gamma - 1) * (ul - xi)),
                    c_l, cl)
    regions = [xi < ul - cl, xi < u - c_l, xi < u, xi < shock_speed]
    return (np.select(regions, [rl, rl * (c_fan / cl)**(2 / (gamma - 1)),
                                rho_l, rho_r], rr),
            np.select(regions, [ul, xi + c_fan, u, u], ur),
            np.select(regions, [pl, pl * (c_fan / cl)**(1 / g1), p, p], pr),
            (u, rho_l, rho_r))


def minmod(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def upwind(n, t_end):
    """rho, u and p on n cells by the finite volume scheme of the
    acoustic step followed by first order upwind transport, between
    walls"""
    width = 1.0 / n
    x = (np.arange(n) + 0.5) * width
    U = np.array(conserved(*(np.where(x < x0, a, b)
                             for a, b in zip(left, right))))
    t = 0.0
    while t < t_end - 1e-14:
        rho, u, p = primitive(*U)
        dt = min(cfl * width / (np.abs(u) + np.sqrt(gamma * p / rho)).max(),
                 t_end - t)
        # The states at the left and right facets of each cell
        slope = 0.0
        if reconstruct:
            difference = np.diff(U, prepend=U[:, :1], append=U[:, -1:])
            slope = minmod(difference[:, :-1], difference[:, 1:])
        (rho_l, u_l, p_l), (rho_r, u_r, p_r) = (
            primitive(*(U - 0.5 * slope)), primitive(*(U + 0.5 * slope)))
        z_l, z_r = np.sqrt(gamma * p_l * rho_l), np.sqrt(gamma * p_r * rho_r)
        a = np.maximum(z_r[:-1], z_l[1:])
        u_star = np.r_[0.0, 0.5 * (u_r[:-1] + u_l[1:])
                       + 0.5 * (p_r[:-1] - p_l[1:]) / a, 0.0]
        p_star = np.r_[p_l[0] - z_l[0] * u_l[0],
                       0.5 * (p_r[:-1] + p_l[1:])
                       + 0.5 * a * (u_r[:-1] - u_l[1:]),
                       p_r[-1] + z_r[-1] * u_r[-1]]
        volume = 1 + dt * np.diff(u_star) / width
        U[1] -= dt * np.diff(p_star) / width
        U[2] -= dt * np.diff(p_star * u_star) / width
        flux = np.zeros((3, n + 1))
        flux[:, 1:-1] = u_star[1:-1] * np.where(
            u_star[1:-1] > 0, U[:, :-1] / volume[:-1], U[:, 1:] / volume[1:])
        U -= dt * np.diff(flux, axis=1) / width
        t += dt
    return primitive(*U)


# The problem is in one dimension, and the mesh a strip of
# quadrilaterals, one cell high
h = 1.0 / nx
mesh = dolfinx.mesh.create_rectangle(
    MPI.COMM_WORLD, [[0.0, 0.0], [1.0, h]], [nx, 1],
    cell_type=dolfinx.mesh.CellType.quadrilateral)
tdim = mesh.topology.dim
num_cells = mesh.topology.index_map(tdim).size_local

# The spaces of the mesh fields, which is also that of the projection's
# Lagrange multiplier, and of the projection's flux variable on the
# facets
facet_mesh, entity_map = leopart.projection.create_facet_mesh(mesh)
W = dolfinx.fem.functionspace(mesh, ("DG", 0))
Wbar = dolfinx.fem.functionspace(facet_mesh, ("DG", 0))
U = [dolfinx.fem.Function(W) for _ in names]
U_previous = [dolfinx.fem.Function(W) for _ in names]
Ubar = [dolfinx.fem.Function(Wbar) for _ in names]
source = [dolfinx.fem.Function(W) for _ in names]
slopes = [dolfinx.fem.Function(W) for _ in names]
lam = dolfinx.fem.Function(W)
dt = dolfinx.fem.Constant(mesh, 0.0)
cell_dofs = W.dofmap.list[:, 0]

# The velocity (u*, 0) that moves the particles, continuous
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1, (2,)))
velocity = dolfinx.fem.Function(V)

xp, cells = leopart.generation.mesh_fill(mesh, np_per_cell, seed=1)
xp = np.c_[xp, np.zeros_like(xp[:, 0])]
ptcls = leopart.Particles(mesh.comm, xp, cells)
initial = conserved(*(np.where(ptcls.x().data()[:, 0] < x0, a, b)
                      for a, b in zip(left, right)))
for name, f, values in zip(names, U, initial):
    ptcls.add_field(name, [1])
    ptcls.field(name).data()[:, 0] = values
    leopart.transfer.transfer_to_function(f, ptcls, ptcls.field(name))
    f.x.scatter_forward()

tableau = leopart.advect.tableaus.order1.forward_euler()
tableau.check_and_create_fields(ptcls)
tree, global_tree = leopart.relocate.create_relocation_trees(mesh)

# 1. The acoustic step. The state of a cell at one of its facets, with
# normal n, is its fields extended by half its slopes, which are per
# cell width. The jump of a field across a facet in the direction of x
# is the sum over its two cells of the field times the x component of
# the normal. The impedance of a facet is the greater rho c of its two
# states. At a wall u* = 0, and p* is that of a mirrored state.
n = ufl.FacetNormal(mesh)


def state(side=None):
    def restrict(f):
        return f if side is None else f(side)
    return primitive(*(restrict(f) + 0.5 * restrict(s) * restrict(n)[0]
                       for f, s in zip(U, slopes)))


(rho_a, u_a, p_a), (rho_b, u_b, p_b) = state("+"), state("-")
impedance = ufl.max_value(ufl.sqrt(gamma * p_a * rho_a),
                          ufl.sqrt(gamma * p_b * rho_b))
u_star = (0.5 * (u_a + u_b)
          + 0.5 * (p_a * n("+")[0] + p_b * n("-")[0]) / impedance)
p_star = (0.5 * (p_a + p_b)
          + 0.5 * impedance * (u_a * n("+")[0] + u_b * n("-")[0]))
rho_w, u_w, p_w = state()
p_wall = p_w + ufl.sqrt(gamma * p_w * rho_w) * u_w * n[0]

# The sums over the facets of each cell that are, per unit volume, the
# rate of change of its volume and the rates of its increments of
# momentum and energy
tau = ufl.TestFunction(W)
volume = dolfinx.fem.form(tau * ufl.dx)
rates = [dolfinx.fem.form(F) for F in (
    u_star * ufl.jump(tau, n)[0] * ufl.dS,
    -p_star * ufl.jump(tau, n)[0] * ufl.dS - p_wall * n[0] * tau * ufl.ds,
    -p_star * u_star * ufl.jump(tau, n)[0] * ufl.dS)]
cell_volume = dolfinx.fem.assemble_vector(volume)
cell_volume.scatter_forward()

# The differences of each field between a cell and its neighbours to
# the left and to the right, times the length of the facet between
# them, for the slopes. A cell at a wall has one neighbour, and no
# slope.
def on_side(side, direction):
    return ufl.max_value(direction * n(side)[0], 0.0) * tau(side)


differences = [[dolfinx.fem.form(
    direction * ((f("-") - f("+")) * on_side("+", direction)
                 + (f("+") - f("-")) * on_side("-", direction)) * ufl.dS)
    for direction in (-1, 1)] for f in U]

# u* at the vertices of the facets, as the ratio of two sums over them.
# The vertices of the walls are on no interior facet.
v = ufl.TestFunction(V)
vertex_sums = [dolfinx.fem.form(F) for F in (
    u_star * ufl.avg(v)[0] * ufl.dS, ufl.avg(v)[0] * ufl.dS)]


def assemble(form):
    b = dolfinx.fem.assemble_vector(form)
    b.scatter_reverse(dolfinx.la.InsertMode.add)
    b.scatter_forward()
    return b.array


# 4. The constraint of each projection is its field's conservation law
# over the whole step, transport and source. The flux of the transport
# through a facet is u* times the flux variable, both single-valued on
# the facet, so that the fluxes of the cells on its two sides cancel.
# The source is the increment of step 1.
beta = 0.1 / h
condensations = []
for name, f_previous, s in zip(names, U_previous, source):
    forms = leopart.projection.pde_projection_forms(
        W, W, Wbar, f_previous, velocity, dt, theta=1.0, beta=beta)
    forms = forms._replace(R=forms.R + s * tau * ufl.dx)
    condensations.append(leopart.projection.PDEStaticCondensation(
        dolfinx.fem.form(list(forms), entity_maps=[entity_map]), ptcls,
        ptcls.field(name)))

pattern = condensations[0].create_sparsity_pattern()
pattern.finalize()
A = dolfinx.cpp.la.petsc.create_matrix(mesh.comm, pattern)
b = dolfinx.fem.petsc.create_vector(Wbar)
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")

# The totals of the mesh fields, of which the momentum changes by the
# force of the walls
total_forms = [dolfinx.fem.form(f * ufl.dx) for f in U]
wall_force_form = dolfinx.fem.form(
    -p_wall * n[0] * ufl.Measure("ds", domain=mesh))


def scalar(form):
    return mesh.comm.allreduce(
        dolfinx.fem.assemble_scalar(form), op=MPI.SUM)


totals0 = np.array([scalar(form) for form in total_forms])
impulse = np.zeros(3)
total_change = np.zeros(3)
num_deleted, num_added, n_steps = 0, 0, 0
ranges = dict.fromkeys(
    ("rho", "p", "particles' rho", "particles' p"), (np.inf, -np.inf))
t = 0.0
while t < t_max - 1e-12:
    rho_c, u_c, p_c = primitive(*(f.x.array[cell_dofs] for f in U))
    speed = mesh.comm.allreduce(
        (np.abs(u_c) + np.sqrt(gamma * p_c / rho_c))[:num_cells].max(),
        op=MPI.MAX)
    dt.value = min(cfl * h / speed, t_max - t)

    # 1. The acoustic step
    if reconstruct:
        for s, (form_left, form_right) in zip(slopes, differences):
            s.x.array[:] = minmod(assemble(form_left) / h,
                                  assemble(form_right) / h)
    rate_v, rate_m, rate_E = (
        assemble(form)[cell_dofs] / cell_volume.array[cell_dofs]
        for form in rates)
    numerator, denominator = (assemble(form) for form in vertex_sums)
    velocity.x.array[:] = np.divide(
        numerator, denominator, out=np.zeros_like(numerator),
        where=denominator > 0)
    impulse[1] += dt.value * scalar(wall_force_form)
    for f, f_previous, s, rate in zip(U, U_previous, source,
                                      (0.0, rate_m, rate_E)):
        f_previous.x.array[:] = f.x.array
        s.x.array[cell_dofs] = rate

    # 2. The particles of a cell take its change of volume, the same
    # increment of velocity, and the same increment of internal energy
    # per unit volume. For particles of the cell's state this is the
    # cell's increments of momentum and energy. For particles of the two
    # densities of a contact, it is their common acceleration and common
    # change of pressure.
    cell = ptcls.particle_to_cell()
    dm, dE = dt.value * rate_m, dt.value * rate_E
    du = dm / rho_c
    de = dE - u_c * dm - 0.5 * dm**2 / rho_c
    volume_ratio = 1 + dt.value * rate_v
    rho_p, m_p, E_p = (ptcls.field(name).data()[:, 0] for name in names)
    u_p = m_p / rho_p + du[cell]
    e_p = (E_p - 0.5 * m_p**2 / rho_p + de[cell]) / volume_ratio[cell]
    rho_p /= volume_ratio[cell]
    m_p[:] = rho_p * u_p
    E_p[:] = e_p + 0.5 * rho_p * u_p**2

    # 3. The transport
    leopart.advect.rk(mesh, tree, global_tree, ptcls, tableau,
                      lambda _t: velocity, t, dt.value)
    t += dt.value
    n_steps += 1

    # 4. The constrained projections: for each field, assemble the
    # system of the flux variable, solve it, and recover the field cell
    # by cell
    for condensation, f, fbar in zip(condensations, U, Ubar):
        A.zeroEntries()
        with b.localForm() as b_local:
            b_local.set(0)
        condensation.assemble(A, b)
        A.assemble()
        b.ghostUpdate(addv=PETSc.InsertMode.ADD,
                      mode=PETSc.ScatterMode.REVERSE)
        ksp.solve(b, fbar.x.petsc_vec)
        fbar.x.scatter_forward()
        condensation.backsubstitute(fbar, f, lam)
        f.x.scatter_forward()

    # 5. Cells behind the shock are cut down to np_max particles, and
    # cells of the rarefaction made up to np_min
    deleted, added = leopart.balance.particles_per_cell(
        ptcls, mesh, np_min, np_max, list(zip(names, U)))
    num_deleted += deleted
    num_added += added

    totals = np.array([scalar(form) for form in total_forms])
    total_change = np.maximum(total_change,
                              np.abs(totals - totals0 - impulse))
    rho_c, _, p_c = primitive(*(f.x.array[cell_dofs[:num_cells]] for f in U))
    rho_p, _, p_p = primitive(
        *(ptcls.field(name).data()[:, 0] for name in names))
    for key, values in zip(ranges, (rho_c, p_c, rho_p, p_p)):
        ranges[key] = (min(ranges[key][0], values.min()),
                       max(ranges[key][1], values.max()))

# Gather the cells' midpoints, fields and numbers of particles
midpoints = dolfinx.mesh.compute_midpoints(
    mesh, tdim, np.arange(num_cells, dtype=np.int32))[:, 0]
gathered = mesh.comm.gather(
    (midpoints, *(f.x.array[cell_dofs[:num_cells]] for f in U),
     np.diff(ptcls.cell_offsets())[:num_cells]), root=0)
ranges = {key: (mesh.comm.allreduce(low, op=MPI.MIN),
                mesh.comm.allreduce(high, op=MPI.MAX))
          for key, (low, high) in ranges.items()}
num_deleted = mesh.comm.allreduce(num_deleted, op=MPI.SUM)
num_added = mesh.comm.allreduce(num_added, op=MPI.SUM)

if mesh.comm.rank == 0:
    x, *fields, count = (np.concatenate(a) for a in zip(*gathered))
    order = np.argsort(x)
    x, count = x[order], count[order]
    result = primitive(*(f[order] for f in fields))
    result_upwind = upwind(nx, t_max)

    # The cells' means of the exact solution
    refinement = 64
    x_fine = (np.arange(nx * refinement) + 0.5) * h / refinement
    *fine, (u_contact, rho_left, rho_right) = exact(x_fine, t_max)
    reference = primitive(*(f.reshape(nx, refinement).mean(axis=1)
                            for f in conserved(*fine)))

    def l1_errors(fields):
        return ", ".join(f"{h * np.abs(f - f_ref).sum():.2e}"
                         for f, f_ref in zip(fields, reference))

    # The width of the contact: the cells about it with a density
    # between 10% and 90% of the way across its jump
    x_contact = x0 + u_contact * t_max
    near = np.abs(x - x_contact) < 0.25 * u_contact * t_max + 3 * h
    lower = rho_right + 0.1 * (rho_left - rho_right)
    upper = rho_right + 0.9 * (rho_left - rho_right)

    def contact_width(rho):
        return ((rho[near] > lower) & (rho[near] < upper)).sum()

    print(f"t = {t_max}, {nx} cells of width {h}, {n_steps} steps")
    print(f"L1 errors of rho, u and p: {l1_errors(result)} "
          f"(upwind transport: {l1_errors(result_upwind)})")
    print(f"cells across the contact at x = {x_contact:.3f}: "
          f"{contact_width(result[0])} "
          f"(upwind transport: {contact_width(result_upwind[0])})")
    print("largest changes of the total mass, momentum less the walls' "
          "impulse, and energy: "
          + ", ".join(f"{change:.1e}" for change in total_change))
    print("over all steps: " + ", ".join(
        f"{key} in [{low:.3f}, {high:.3f}]"
        for key, (low, high) in ranges.items()))
    print(f"particles deleted: {num_deleted}, added: {num_added}, "
          f"now {count.min()} to {count.max()} in a cell, "
          f"{count.sum()} of {nx * np_per_cell}")

for obj in (ksp, b, A):
    obj.destroy()
