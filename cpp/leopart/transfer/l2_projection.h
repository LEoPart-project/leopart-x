// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/transfer/pull_back.h>
#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/common/math.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>
#include <leopart/external/quadprog_mdspan/QuadProg++.hh>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace leopart::transfer
{
namespace md = dolfinx::md;
using leopart::utils::mdspan_t;

/// Throw unless cell-local l_2 projection of the particle property onto the
/// space is well defined. The projection solves one small problem per
/// cell, so it needs:
///  - a scalar-valued basis mapped by the identity (see
///    check_scalar_basis);
///  - DoFs that belong to a single cell. DoFs shared between cells, as
///    in a continuous space, would take the value from whichever cell
///    was solved last;
///  - a property value size equal to the space's block size.
///
/// @param V The function space to project onto
/// @param property The particle property data to be projected
template <std::floating_point T, std::floating_point U>
void check_l2_projection(const dolfinx::fem::FunctionSpace<U>& V,
                         const Property<T>& property)
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V.element();
  assert(element);
  check_scalar_basis(*element, "Projection");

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

  check_property_value_size(*element, property);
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

/// Transfer the provided particle property data to the finite element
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
/// @tparam T The function scalar type, and the property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @tparam Solve bool(mdspan_t<double, 2> A, mdspan_t<double, 2> b),
/// which solves a cell's problem, A of shape (n, n) and b of shape
/// (n, block size) for n basis functions, overwriting b with the
/// solution, and may overwrite A. It returns false if it failed.
/// @param f The finite element function
/// @param pax The particles collection
/// @param property The property data to be transferred
/// @param solve The solver of each cell's problem
/// @param timer_name The name the timings are registered under: the
/// whole call under the name itself, and its sections under the name
/// followed by " pull back", " tabulate" and " assemble and solve"
/// @param cells The cells to project in, owned by this process: the
/// DoFs of the other cells are left as they are, whatever particles
/// those cells hold. Without it, every owned cell.
/// @throws std::runtime_error if a cell to project in has fewer
/// particles than basis functions, \p solve fails in a cell, or the
/// pull-back of a particle does not converge. The DoFs of the cells
/// before the failed cell's batch, and some of that batch's, are then
/// already overwritten.
template <std::floating_point T, std::floating_point U, typename Solve>
void transfer_to_function_l2_callback(
  std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const Particles<U>& pax, const Property<T>& property, Solve&& solve,
  const std::string& timer_name
  = "leopart::transfer::transfer_to_function_l2_callback",
  std::optional<std::span<const std::int32_t>> cells = std::nullopt)
{
  check_l2_projection<T, U>(*f->function_space(), property);

  dolfinx::common::Timer timer(timer_name);
  utils::SectionTimer timer_solve(timer_name + " assemble and solve");

  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh
      = f->function_space()->mesh();
  const std::size_t tdim = mesh->topology()->dim();
  const std::int32_t ncells = mesh->topology()->index_map(tdim)->size_local();

  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = f->function_space()->element();
  assert(element);
  const std::size_t block_size = element->block_size();
  const std::size_t space_dimension = element->space_dimension() / block_size;
  std::shared_ptr<const dolfinx::fem::DofMap> dm
      = f->function_space()->dofmap();
  std::span<T> expansion_coefficients = f->x()->array();

  // The basis is discontinuous and mapped by the identity (see
  // check_l2_projection), so its values on the reference cell are
  // those on the cell: no DoF transformation or push-forward. Cells
  // past those the particles hold offsets for have none.
  const std::span<const T> values = property.data();
  TabulatedBatch<U> batch(*mesh, *element, pax.cell_offsets(), pax.x(),
                          timer_name);

  // One cell's problem
  std::vector<double> A_b(space_dimension * space_dimension);
  std::vector<double> b_b(space_dimension * block_size);
  const mdspan_t<double, 2> A(A_b.data(), space_dimension, space_dimension);
  const mdspan_t<double, 2> b(b_b.data(), space_dimension, block_size);

  // The cells to project in, if not all of them
  std::vector<std::uint8_t> marked;
  if (cells)
  {
    marked.assign(ncells, 0);
    for (const std::int32_t c : *cells)
    {
      assert(c >= 0 and c < ncells);
      marked[c] = 1;
    }
  }

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    // Assemble and solve each cell's problem, and set its DoFs
    timer_solve.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      if (cells and !marked[c])
        continue;

      // A scalar basis without derivatives has shape (number of
      // particles, space_dimension)
      const std::int32_t q0 = batch.begin(c);
      const std::size_t cell_np = batch.begin(c + 1) - q0;
      assemble_l2_cell<U, T>(
        mdspan_t<const U, 2>(batch.basis(c).data(), cell_np, space_dimension),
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

/// Transfer the provided particle property data to the finite element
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
/// @tparam T The function scalar type, and the property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles collection
/// @param property The property data to be transferred
/// @param cells The cells to project in, owned by this process: the
/// DoFs of the other cells are left as they are. Without it, every
/// owned cell.
/// @throws std::runtime_error if the particles of a cell to project in
/// do not determine its DoFs: too few of them, or a degenerate layout.
/// Some cells' DoFs are then already overwritten (see
/// transfer_to_function_l2_callback).
template <std::floating_point T, std::floating_point U = T>
void transfer_to_function(
  std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const Particles<U>& pax, const Property<T>& property,
  std::optional<std::span<const std::int32_t>> cells = std::nullopt)
{
  transfer_to_function_l2_callback<T, U>(
    f, pax, property, [](mdspan_t<double, 2> A, mdspan_t<double, 2> b)
    { return leopart::math::cholesky_solve(A, b); },
    "leopart::transfer::transfer_to_function", cells);
}

/// Transfer the provided particle property data to the finite element
/// function using constrained local l_2 projection.
///
/// @note Currently only data and functions with value shape = 1
/// are supported.
///
/// @tparam T The function scalar type, and the property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles collection
/// @param property The property data to be transferred
/// @param l Constraint lower bound
/// @param u Constraint upper bound
/// @throws std::runtime_error if a cell has fewer particles than basis
/// functions, or its problem has no solution. Some
/// cells' DoFs are then already overwritten (see
/// transfer_to_function_l2_callback).
template <std::floating_point T, std::floating_point U = T>
void transfer_to_function_constrained(
    std::shared_ptr<dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
    const Particles<U>& pax, const Property<T>& property, const T l, const T u)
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
    f, pax, property, solve,
    "leopart::transfer::transfer_to_function_constrained");
}
} // namespace leopart::transfer
