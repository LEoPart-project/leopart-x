// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Field.h"
#include "Particles.h"
#include "external/quadprog_mdspan/QuadProg++.hh"
#include "math.h"
#include "utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <dolfinx.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>


namespace leopart::transfer
{
using leopart::utils::mdspan_t;

/// Transfer information from the FE \p field to the particles by
/// interpolating the finite element function at particles' positions.
/// Given \f(n_p\f) particles with positions \f(x_p\f), we compute
///  particle data \f(u_p\f)
///
/// \f[
///    u_p = u(x_p), \quad p = 1,\ldots,n_p
/// \f]
///
/// @tparam T The function scalar type, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param field Field data into which to store the interpolation
/// @param f The finite element function to be interpolated
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
template <std::floating_point T, std::floating_point U = T>
void transfer_to_particles(
  const Particles<U>& particles, Field<T>& field,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  std::span<const std::int32_t> p2c = particles.particle_to_cell();

  const std::span<const U> x = particles.x().data();
  const std::array<std::size_t, 2> xshape
      = {particles.x().size(), particles.x().value_size()};

  const std::span<T> u = field.data();
  const std::array<std::size_t, 2> ushape = {field.size(), field.value_size()};

  f->eval(x, xshape, p2c, u, ushape, tol, maxit);
}

/// Transfer the provided particle field data to the finite element
/// function using local l_2 projection.
/// We solve the problem: find \f(u_h \in V\f) such that
///
/// \f[
///    u_h(x_p) v(x_p) = u_p v(x_p) \quad \forall v \in V, \; p = 1,\ldots,n_p.
/// \f]
///
/// Here \f(u_p\f) is the \f(p\f)th particle's data, \f(x_p\f) is the \f(p\f)th
/// particle's position, \f(n_p\f) is the total number of particles
/// and \f(V\f) is the function space to which the provided finite element
/// function belongs.
///
/// @tparam T The function scalar type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles collection
template <std::floating_point T, std::floating_point U = T>
std::vector<std::int32_t> find_deficient_cells(
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const Particles<U>& pax)
{
  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh
    = f->function_space()->mesh();
  std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V
    = f->function_space();
  const int tdim = mesh->topology()->dim();
  std::int32_t ncells = mesh->topology()->index_map(tdim)->size_local();

  std::span<const std::int32_t> offsets = pax.cell_offsets();

  std::vector<std::int32_t> deficient_cells;
  for (std::int32_t c = 0; c < ncells; ++c)
  {
    const std::size_t ncdof = V->dofmap()->cell_dofs(c).size();
    const std::size_t ncp = (c < pax.num_cells())
      ? offsets[c + 1] - offsets[c] : 0;
    if (ncp < ncdof)
      deficient_cells.push_back(c);
  }
  return deficient_cells;
}

/// Throw unless cell-local l_2 projection of the particle field onto the
/// space is well defined. The projection solves one small problem per
/// cell, so it needs:
///  - a scalar-valued basis, possibly blocked (e.g. a vector DG space),
///    whose values on a cell are those on the reference cell (an
///    identity map), as for Lagrange elements;
///  - DoFs that belong to a single cell. DoFs shared between cells, as
///    in a continuous space, would take the value from whichever cell
///    was solved last;
///  - a field value size equal to the space's block size.
///
/// @param V The function space to project onto
/// @param field The particle field data to be projected
template <std::floating_point T, std::floating_point U>
void check_l2_projection(const dolfinx::fem::FunctionSpace<U>& V,
                         const Field<T>& field)
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V.element();
  assert(element);
  const int block_size = element->block_size();

  if (element->num_sub_elements() > 1
      and element->num_sub_elements() != block_size)
  {
    throw std::runtime_error(
        "Projection onto mixed spaces is not supported. Project onto each "
        "subspace instead.");
  }

  if (element->reference_value_size() != 1)
  {
    throw std::runtime_error(
        "Projection requires a scalar-valued basis, optionally blocked "
        "(e.g. a vector DG space). Spaces with a vector-valued basis, such "
        "as Raviart-Thomas or Nedelec, are not supported.");
  }

  if (element->map_type() != basix::maps::type::identity)
  {
    throw std::runtime_error(
        "Projection requires a basis mapped from the reference cell by the "
        "identity.");
  }

  // DoFs on a vertex, edge or facet of the cell are shared with
  // neighbouring cells
  const std::vector<dolfinx::mesh::CellType> cell_types
      = V.mesh()->topology()->cell_types();
  if (cell_types.size() != 1)
    throw std::runtime_error("Mixed topology not supported");
  const dolfinx::mesh::CellType cell_type = cell_types.front();
  const int tdim = dolfinx::mesh::cell_dim(cell_type);
  const dolfinx::fem::ElementDofLayout& layout
      = V.dofmap()->element_dof_layout();
  for (int d = 0; d < tdim; ++d)
  {
    const int num_entities = dolfinx::mesh::cell_num_entities(cell_type, d);
    for (int e = 0; e < num_entities; ++e)
    {
      if (!layout.entity_dofs(d, e).empty())
      {
        throw std::runtime_error(
            "Projection requires a discontinuous space (e.g. DG): it "
            "solves cell by cell, so DoFs shared between cells would take "
            "the value from whichever cell was solved last.");
      }
    }
  }

  if (field.value_size() != static_cast<std::size_t>(block_size))
  {
    throw std::runtime_error(
        "Particle field \"" + field.name + "\" has value size "
        + std::to_string(field.value_size())
        + ", which does not match the function space's value size "
        + std::to_string(block_size) + ".");
  }
}

/// Assemble the least squares problem of one cell: the matrix
/// \f(A = Q^T Q\f) and the right-hand sides \f(b = Q^T L\f), where
/// \f(Q_{pi} = \phi_i(x_p)\f) is the \f(i\f)th basis function at the
/// \f(p\f)th particle of the cell and \f(L_{pk}\f) is the \f(k\f)th
/// component of that particle's datum.
///
/// It sees nothing of the mesh, the element or the particles: the basis
/// tabulated at the cell's particles and their data go in, and the
/// local problem comes out. Both are accumulated in double precision.
///
/// @param[in] phi The basis functions at the cell's particles, shape
/// (number of particles, number of basis functions)
/// @param[in] values The particles' data, shape (number of particles,
/// block size)
/// @param[out] A The matrix, shape (number of basis functions, number
/// of basis functions)
/// @param[out] b The right-hand sides, shape (number of basis
/// functions, block size)
template <std::floating_point U, std::floating_point T>
void assemble_l2_cell(mdspan_t<const U, 2> phi, mdspan_t<const T, 2> values,
                      mdspan_t<double, 2> A, mdspan_t<double, 2> b)
{
  const std::size_t n = phi.extent(1);
  const std::size_t bs = values.extent(1);
  std::fill_n(A.data_handle(), A.size(), 0.0);
  std::fill_n(b.data_handle(), b.size(), 0.0);
  for (std::size_t p = 0; p < phi.extent(0); ++p)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      const double phi_i = phi(p, i);
      for (std::size_t j = 0; j <= i; ++j)
        A(i, j) += phi_i * phi(p, j);
      for (std::size_t k = 0; k < bs; ++k)
        b(i, k) += phi_i * values(p, k);
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < i; ++j)
      A(j, i) = A(i, j);
}

/// Transfer the provided particle field data to the finite element
/// function using local l_2 projection. In each cell, \p solve finds
/// \f(x\f) from (as required by the user)
///
/// \f[
///    Q^T Q x = Q^T L,
/// \f]
///
/// where \f(Q = \phi(x_p)\f) is the basis at the cell's particles and
/// \f(L = u_p\f) their data (see assemble_l2_cell).
///
/// The cells are visited in order, a batch at a time: the particles of
/// a batch of cells are pulled back to reference coordinates, relative
/// to each cell's first node (see utils::cell_nodes_relative_to_first),
/// the basis is tabulated at all of them in one call, and each cell's
/// problem is then assembled and solved. Work memory is that of one
/// batch, whatever the number of particles.
///
/// Each cell's system is assembled and solved in double precision,
/// whatever T and U. The normal equations square the condition number
/// of Q, which is large when a cell's particles are close to a
/// degenerate layout, and in single precision that would lose most of
/// the solution's digits.
///
/// @tparam T The function scalar type, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @tparam Solve bool(mdspan_t<double, 2> A, mdspan_t<double, 2> b),
/// which solves a cell's problem, A of shape (n, n) and b of shape
/// (n, block size) for n basis functions, overwriting b with the
/// solution, and may overwrite A. It returns false if it failed.
/// @param f The finite element function
/// @param pax The particles collection
/// @param field The field data to be transferred
/// @param solve The solver of each cell's problem
/// @param timer_name The name the timings are registered under: the
/// whole call under the name itself, and its sections under the name
/// followed by " pull back", " tabulate" and " assemble and solve"
/// @throws std::runtime_error if a cell has fewer particles than basis
/// functions, \p solve fails in a cell, or the
/// pull-back of a particle does not converge. The DoFs of the cells
/// before the failed cell's batch, and some of that batch's, are then
/// already overwritten.
template <std::floating_point T, std::floating_point U, typename Solve>
void transfer_to_function_l2_callback(
  std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const Particles<U>& pax, const Field<T>& field, Solve&& solve,
  const std::string& timer_name
  = "leopart::transfer::transfer_to_function_l2_callback")
{
  check_l2_projection<T, U>(*f->function_space(), field);

  // A section's timer runs only inside its section. A stopped timer
  // registers nothing when destroyed, so flush it, also on a throw.
  struct SectionTimer
  {
    explicit SectionTimer(const std::string& name) : timer(name)
    {
      timer.stop();
    }
    ~SectionTimer()
    {
      timer.stop();
      timer.flush();
    }
    dolfinx::common::Timer<> timer;
  };

  dolfinx::common::Timer timer(timer_name);
  SectionTimer section_pull_back(timer_name + " pull back");
  SectionTimer section_tabulate(timer_name + " tabulate");
  SectionTimer section_solve(timer_name + " assemble and solve");
  dolfinx::common::Timer<>& timer_pull_back = section_pull_back.timer;
  dolfinx::common::Timer<>& timer_tabulate = section_tabulate.timer;
  dolfinx::common::Timer<>& timer_solve = section_solve.timer;

  using mdspan2_t = mdspan_t<U, 2>;
  using cmdspan2_t = mdspan_t<const U, 2>;

  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh
      = f->function_space()->mesh();
  const std::size_t tdim = mesh->topology()->dim();
  const std::size_t gdim = mesh->geometry().dim();
  const std::int32_t ncells = mesh->topology()->index_map(tdim)->size_local();

  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = f->function_space()->element();
  assert(element);
  const std::size_t block_size = element->block_size();
  const std::size_t space_dimension = element->space_dimension() / block_size;
  std::shared_ptr<const dolfinx::fem::DofMap> dm
      = f->function_space()->dofmap();
  std::span<T> expansion_coefficients = f->x()->array();

  // The particles of cell c are [cell_begin(c), cell_begin(c + 1)).
  // Cells past those the particles hold offsets for have none.
  std::span<const std::int32_t> offsets = pax.cell_offsets();
  const std::int32_t num_indexed_cells = pax.num_cells();
  auto cell_begin = [&](std::int32_t c)
  { return offsets[std::min(c, num_indexed_cells)]; };

  const std::span<const U> x = pax.x().data();
  const std::size_t xdim = pax.x().value_size();
  if (xdim < gdim)
  {
    throw std::runtime_error(
        "Number of point components must be at least the geometric dimension");
  }
  const std::span<const T> values = field.data();

  // Geometry
  const dolfinx::fem::CoordinateElement<U>& cmap
      = mesh->geometry().cmaps().front();
  auto x_dofmap = mesh->geometry().dofmaps().front();
  std::span<const U> x_g = mesh->geometry().x();
  const std::size_t num_nodes = cmap.dim();
  const bool affine = cmap.is_affine();
  const double tol = leopart::utils::newton_tol<U>();
  const int maxit = 15;

  // Derivatives of the geometry basis, constant on an affine cell,
  // shape (tdim, number of geometry nodes). The tabulated basis has
  // shape (tdim + 1, 1, number of geometry nodes, 1): the basis, then
  // its derivative in each reference direction.
  std::vector<U> dphi0_b(tdim * num_nodes);
  if (affine)
  {
    const std::array<std::size_t, 4> shape = cmap.tabulate_shape(1, 1);
    std::vector<U> phi0(shape[0] * shape[1] * shape[2] * shape[3]);
    cmap.tabulate(1, std::vector<U>(tdim, 0), {1, tdim}, phi0);
    std::copy_n(phi0.begin() + num_nodes, tdim * num_nodes, dphi0_b.begin());
  }
  const cmdspan2_t dphi0(dphi0_b.data(), tdim, num_nodes);

  // A cell's geometry: its nodes relative to its first, and on an
  // affine cell its Jacobian and the inverse
  std::vector<U> coords_b(num_nodes * gdim);
  const cmdspan2_t coords(coords_b.data(), num_nodes, gdim);
  std::array<U, 9> J_b{}, K_b{};
  const mdspan2_t J(J_b.data(), gdim, tdim);
  const mdspan2_t K(K_b.data(), tdim, gdim);

  // Work arrays of a batch: its particles' reference coordinates, shape
  // (number of particles, tdim), and the basis at them, shape (number
  // of particles, space_dimension), which is how a scalar basis is
  // tabulated without derivatives. Then one cell's particles relative
  // to its first node, and its problem.
  std::vector<U> X_b, phi_b, dx_b;
  std::vector<double> A_b(space_dimension * space_dimension);
  std::vector<double> b_b(space_dimension * block_size);
  const mdspan_t<double, 2> A(A_b.data(), space_dimension, space_dimension);
  const mdspan_t<double, 2> b(b_b.data(), space_dimension, block_size);

  // A batch is as many consecutive cells as hold at most this many
  // particles, and at least one cell. Tabulating cell by cell costs a
  // call's overhead for a few points, and much larger batches fall out
  // of the cache: 512 was the fastest of 1 cell, 64, 512, 4096 and
  // 32768 particles for DG1 and DG2 on triangles and tetrahedra.
  constexpr std::int32_t batch_size = 512;

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    std::int32_t c1 = c0 + 1;
    while (c1 < ncells and cell_begin(c1 + 1) - cell_begin(c0) <= batch_size)
      ++c1;
    const std::int32_t p0 = cell_begin(c0);
    const std::size_t batch_np = cell_begin(c1) - p0;
    X_b.resize(batch_np * tdim);
    phi_b.resize(batch_np * space_dimension);

    // Pull the batch's particles back to reference coordinates
    timer_pull_back.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::int32_t q0 = cell_begin(c);
      const std::size_t cell_np = cell_begin(c + 1) - q0;
      if (cell_np == 0)
        continue;
      const std::array<U, 3> origin
        = leopart::utils::cell_nodes_relative_to_first<U>(
            x_g, x_dofmap, c, gdim, coords_b);
      U* X = X_b.data() + (q0 - p0) * tdim;
      if (affine)
      {
        // X = K (x - x0). compute_jacobian adds to J.
        J_b.fill(0);
        dolfinx::fem::CoordinateElement<U>::compute_jacobian(dphi0, coords, J);
        dolfinx::fem::CoordinateElement<U>::compute_jacobian_inverse(J, K);
        for (std::size_t p = 0; p < cell_np; ++p)
        {
          std::array<U, 3> dx{};
          for (std::size_t j = 0; j < gdim; ++j)
            dx[j] = x[(q0 + p) * xdim + j] - origin[j];
          for (std::size_t i = 0; i < tdim; ++i)
          {
            U Xi = 0;
            for (std::size_t j = 0; j < gdim; ++j)
              Xi += K(i, j) * dx[j];
            X[p * tdim + i] = Xi;
          }
        }
      }
      else
      {
        dx_b.resize(cell_np * gdim);
        for (std::size_t p = 0; p < cell_np; ++p)
          for (std::size_t j = 0; j < gdim; ++j)
            dx_b[p * gdim + j] = x[(q0 + p) * xdim + j] - origin[j];
        cmap.pull_back_nonaffine(mdspan2_t(X, cell_np, tdim),
                                 cmdspan2_t(dx_b.data(), cell_np, gdim),
                                 coords, tol, maxit);
      }
    }
    timer_pull_back.stop();

    // The basis is discontinuous and mapped by the identity (see
    // check_l2_projection), so its values on the reference cell are
    // those on the cell: no DoF transformation or push-forward
    timer_tabulate.resume();
    if (batch_np > 0)
      element->tabulate(phi_b, X_b, {batch_np, tdim}, 0);
    timer_tabulate.stop();

    // Assemble and solve each cell's problem, and set its DoFs
    timer_solve.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::int32_t q0 = cell_begin(c);
      const std::size_t cell_np = cell_begin(c + 1) - q0;
      assemble_l2_cell<U, T>(
        mdspan_t<const U, 2>(phi_b.data() + (q0 - p0) * space_dimension,
                             cell_np, space_dimension),
        mdspan_t<const T, 2>(values.data() + q0 * block_size, cell_np,
                             block_size),
        A, b);

      // With fewer particles than basis functions Q^T Q is singular,
      // which a solver may miss: its pivots are zero only to rounding
      if (cell_np < space_dimension or !solve(A, b))
      {
        throw std::runtime_error(
            "Projection failed in cell " + std::to_string(c) + ", which has "
            + std::to_string(cell_np) + " particles for "
            + std::to_string(space_dimension) + " basis functions.");
      }

      std::span<const std::int32_t> dofs = dm->cell_dofs(c);
      for (std::size_t i = 0; i < dofs.size(); ++i)
        for (std::size_t k = 0; k < block_size; ++k)
          expansion_coefficients[dofs[i] * block_size + k]
            = static_cast<T>(b(i, k));
    }
    timer_solve.stop();

    c0 = c1;
  }
}

/// Transfer the provided particle field data to the finite element
/// function using local l_2 projection.
/// We solve the problem: find \f(u_h \in V\f) such that
///
/// \f[
///    u_h(x_p) v(x_p) = u_p v(x_p) \quad \forall v \in V, \; p = 1,\ldots,n_p.
/// \f]
///
/// Here \f(u_p\f) is the \f(p\f)th particle's data, \f(x_p\f) is the \f(p\f)th
/// particle's position, \f(n_p\f) is the total number of particles
/// and \f(V\f) is the function space to which the provided finite element
/// function belongs.
///
/// Each cell's problem is solved by Cholesky factorisation, once for
/// all components of a blocked space.
///
/// @tparam T The function scalar type, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles collection
/// @param field The field data to be transferred
/// @throws std::runtime_error if a cell's particles do not determine
/// its DoFs: too few of them, or a degenerate layout. Some cells' DoFs
/// are then already overwritten (see transfer_to_function_l2_callback).
template <std::floating_point T, std::floating_point U = T>
void transfer_to_function(
  std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const Particles<U>& pax, const Field<T>& field)
{
  transfer_to_function_l2_callback<T, U>(
    f, pax, field, [](mdspan_t<double, 2> A, mdspan_t<double, 2> b)
    { return leopart::math::cholesky_solve(A, b); },
    "leopart::transfer::transfer_to_function");
}

/// Transfer the provided particle field data to the finite element
/// function using constrained local l_2 projection.
///
/// @note Currently only data and functions with value shape = 1
/// are supported.
///
/// @tparam T The function scalar type, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles collection
/// @param field The field data to be transferred
/// @param l Constraint lower bound
/// @param u Constraint upper bound
/// @throws std::runtime_error if a cell has fewer particles than basis
/// functions, or its problem has no solution. Some
/// cells' DoFs are then already overwritten (see
/// transfer_to_function_l2_callback).
template <std::floating_point T, std::floating_point U = T>
void transfer_to_function_constrained(
    std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
    const Particles<U>& pax, const Field<T>& field, const T l, const T u)
{
  assert(f->function_space()->element());
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = f->function_space()->element();
  assert(element);
  const int block_size = element->block_size();
  if (block_size != 1)
  {
    // The constraints are built for one block only
    throw std::runtime_error(
        "Constrained projection supports only spaces with block size 1 "
        "(scalar spaces), got block size " + std::to_string(block_size)
        + ".");
  }
  const int value_size = element->value_size() / block_size;
  const int space_dimension = element->space_dimension() / block_size;

  // QuadProg specifics for constraints
  // CE^T x + ce0 =  0
  // CI^T x + ci0 >= 0
  std::vector<double> CE_data(space_dimension, 0.0),
      CI_data(space_dimension * space_dimension * value_size * 2, 0.0);
  quadprogpp::mdMatrix<const double> CE(CE_data.data(), space_dimension, 0);
  quadprogpp::mdMatrix<double> CI(CI_data.data(), space_dimension,
                                  space_dimension * value_size * 2);
  std::vector<double> ce0(0, 0.0), ci0(space_dimension * value_size * 2, 0.0);

  for (int i = 0; i < space_dimension; i++)
  {
    CI(i, i) = 1.;
    CI(i, i + space_dimension) = -1;
    ci0[i] = -l;
    ci0[i + space_dimension] = u;
  }

  // Solve the mass matrix / rhs optimisation problem with quadprog
  std::vector<double> x(space_dimension);
  auto solve = [&](mdspan_t<double, 2> QT_Q, mdspan_t<double, 2> QT_L)
  {
    std::span<double> g0(QT_L.data_handle(), QT_L.extent(0));
    for (auto& v : g0)
      v *= -1.0;
    std::fill(x.begin(), x.end(), 0.0);
    // The cost is infinite if the problem is infeasible
    const double cost
        = quadprogpp::solve_quadprog(QT_Q, g0, CE, ce0, CI, ci0, x);
    std::copy(x.begin(), x.end(), g0.begin());
    return std::isfinite(cost);
  };

  transfer_to_function_l2_callback<T, U>(
    f, pax, field, solve,
    "leopart::transfer::transfer_to_function_constrained");
}
} // namespace leopart::transfer
