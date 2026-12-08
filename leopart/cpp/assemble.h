// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Field.h"
#include "Particles.h"
#include "transfer.h"
#include "utils.h"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

/// Sums over particles as forms that DOLFINx assembles: the mass matrix
/// of the particles
///
/// \f[
///    M_{ij} = \sum_p \phi_i(x_p) \phi_j(x_p)
/// \f]
///
/// and the load vector of a particle field
///
/// \f[
///    b_i = \sum_p \phi_i(x_p) u_p,
/// \f]
///
/// where \f(\phi_i\f) is the basis of a function space, \f(x_p\f) the
/// \f(p\f)th particle's position and \f(u_p\f) its datum. They are the
/// matrix and the right-hand side of the l_2 projection of the field
/// onto the space, which transfer::transfer_to_function solves cell by
/// cell on a discontinuous space. Assembled globally they serve a
/// continuous space too, and can be added to the matrices and vectors
/// of other forms.
///
/// Each is a dolfinx::fem::Form of one cell integral over the owned
/// cells, whose kernel holds the particles. DOLFINx's assembler passes
/// a kernel nothing that tells it which cell it is called for, so the
/// kernel reads the cell from its coefficients: these forms are
/// assembled with the coefficients of cell_coefficients(), and not with
/// those that DOLFINx packs for a form. assemble_matrix() and
/// assemble_vector() do so.
namespace leopart::assemble
{
using leopart::utils::mdspan_t;

namespace impl
{
/// What the kernel of a particle form holds: the basis at the particles
/// of the batch of cells that the assembler is in, and work memory for
/// one cell.
///
/// The kernel is called for one cell at a time, and seek() loads the
/// batch that starts at the cell when the cell is outside the batch
/// that is loaded. The assembler visits the cells in increasing order,
/// possibly skipping some, so each batch is loaded once.
template <std::floating_point U>
struct KernelState
{
  /// @param V The function space of the form
  /// @param pax The particles
  /// @param timer_name As for transfer::TabulatedBatch
  /// @param work_size The size of the work memory
  KernelState(const dolfinx::fem::FunctionSpace<U>& V, const Particles<U>& pax,
              const std::string& timer_name, std::size_t work_size)
      : batch(*V.mesh(), *V.element(), pax.cell_offsets(), pax.x(),
              timer_name),
        cells_end(V.mesh()
                      ->topology()
                      ->index_map(V.mesh()->topology()->dim())
                      ->size_local()),
        work(work_size)
  {
  }

  /// Load the batch that starts at a cell, unless the loaded batch
  /// holds the cell
  void seek(std::int32_t c)
  {
    if (c < c0 or c >= c1)
    {
      c1 = batch.load(c, cells_end);
      c0 = c;
    }
  }

  /// The basis at the particles of the loaded batch
  transfer::TabulatedBatch<U> batch;

  /// The end of the owned cells, which no batch passes
  std::int32_t cells_end;

  /// The cells [c0, c1) of the loaded batch
  std::int32_t c0 = 0, c1 = 0;

  /// One cell's tensor, accumulated in double precision
  std::vector<double> work;
};

/// A form of one integral over the owned cells of the mesh of \p V
template <std::floating_point T, std::floating_point U, typename Kernel>
dolfinx::fem::Form<T, U> cell_form(
    const std::vector<std::shared_ptr<const dolfinx::fem::FunctionSpace<U>>>&
        spaces,
    Kernel&& kernel)
{
  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh = spaces.front()->mesh();
  const int tdim = mesh->topology()->dim();
  std::vector<std::int32_t> cells(
      mesh->topology()->index_map(tdim)->size_local());
  std::iota(cells.begin(), cells.end(), 0);

  std::map<std::tuple<dolfinx::fem::IntegralType, int, int>,
           dolfinx::fem::integral_data<T, U>>
      integrals;
  integrals.insert({{dolfinx::fem::IntegralType::cell, 0, 0},
                    dolfinx::fem::integral_data<T, U>(
                        std::forward<Kernel>(kernel), std::move(cells),
                        std::vector<int>())});
  return dolfinx::fem::Form<T, U>(spaces, std::move(integrals), mesh, {}, {},
                                  false, {});
}
} // namespace impl

/// The coefficients that a particle form is assembled with: each owned
/// cell's index, which is how the form's kernel learns its cell. Shape
/// (number of cells, 1).
///
/// @tparam T The scalar type of the form
/// @param num_cells The number of owned cells of the form's mesh
/// @throws std::runtime_error if T does not hold every cell's index
/// exactly: a float32 holds integers up to 2^24
template <std::floating_point T>
std::vector<T> cell_coefficients(std::int32_t num_cells)
{
  if constexpr ((std::numeric_limits<T>::digits) < 31)
  {
    const std::int32_t max_cells = std::int32_t(1)
                                   << std::numeric_limits<T>::digits;
    if (num_cells > max_cells)
    {
      throw std::runtime_error(
          "A particle form in this scalar type supports at most "
          + std::to_string(max_cells) + " cells on a process.");
    }
  }
  std::vector<T> cells(num_cells);
  std::iota(cells.begin(), cells.end(), T(0));
  return cells;
}

/// The bilinear form of the particles' mass matrix on a function space,
///
/// \f[
///    M_{ij} = \sum_p \phi_i(x_p) \phi_j(x_p).
/// \f]
///
/// On a blocked space each block has this matrix, and blocks are not
/// coupled.
///
/// The space may be continuous. Its basis must be scalar-valued,
/// possibly blocked, and mapped from the reference cell by the identity
/// (see transfer::check_scalar_basis).
///
/// The form is assembled with cell_coefficients() (see
/// leopart::assemble). It holds views of the particles' positions and
/// of their cells as they are now: create it again once particles have
/// been relocated, added or deleted.
///
/// @tparam T The scalar type of the form
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param V The function space of the test and trial functions
/// @param pax The particles, sorted by cell, which must outlive the
/// form
/// @param timer_name The time spent pulling particles back and
/// tabulating the basis as the form is assembled is registered under
/// this name followed by " pull back" and " tabulate"
/// @throws std::runtime_error if the space's basis does not qualify
template <std::floating_point T, std::floating_point U = T>
dolfinx::fem::Form<T, U>
mass_form(std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
          const Particles<U>& pax,
          const std::string& timer_name = "leopart::assemble::mass_form")
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  transfer::check_scalar_basis(*element, "Assembly of a particle form");
  const std::size_t bs = element->block_size();
  const std::size_t n = element->space_dimension() / bs;

  auto state
      = std::make_shared<impl::KernelState<U>>(*V, pax, timer_name, n * n);
  auto kernel = [state, n, bs](T* Ae, const T* w, const T*, const U*,
                               const int*, const std::uint8_t*, void*)
  {
    const std::int32_t c = static_cast<std::int32_t>(w[0]);
    state->seek(c);
    const transfer::TabulatedBatch<U>& batch = state->batch;
    const std::size_t cell_np = batch.begin(c + 1) - batch.begin(c);
    if (cell_np == 0)
      return;

    // The scalar basis's matrix, without a right-hand side
    const mdspan_t<double, 2> A(state->work.data(), n, n);
    transfer::assemble_l2_cell<U, T>(
        mdspan_t<const U, 2>(batch.basis(c).data(), cell_np, n),
        mdspan_t<const T, 2>(nullptr, cell_np, 0), A,
        mdspan_t<double, 2>(nullptr, n, 0));

    // A cell's DoFs are ordered (basis function, block)
    const std::size_t ndim = n * bs;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t k = 0; k < bs; ++k)
          Ae[(i * bs + k) * ndim + j * bs + k] = static_cast<T>(A(i, j));
  };
  return impl::cell_form<T, U>({V, V}, std::move(kernel));
}

/// The linear form of the load vector of a particle field on a function
/// space,
///
/// \f[
///    b_i = \sum_p \phi_i(x_p) u_p.
/// \f]
///
/// On a blocked space, block k is the load of the field's kth
/// component.
///
/// The space and the form's use are as for mass_form(). The form also
/// holds a view of the field's data.
///
/// @tparam T The scalar type of the form, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param V The function space of the test function
/// @param pax The particles, sorted by cell, which must outlive the
/// form
/// @param field The field of \p pax, which must outlive the form
/// @param timer_name As for mass_form()
/// @throws std::runtime_error if the space's basis does not qualify, or
/// the field's value size is not the space's block size
template <std::floating_point T, std::floating_point U = T>
dolfinx::fem::Form<T, U>
load_form(std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
          const Particles<U>& pax, const Field<T>& field,
          const std::string& timer_name = "leopart::assemble::load_form")
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  transfer::check_scalar_basis(*element, "Assembly of a particle form");
  transfer::check_field_value_size(*element, field);
  const std::size_t bs = element->block_size();
  const std::size_t n = element->space_dimension() / bs;

  auto state
      = std::make_shared<impl::KernelState<U>>(*V, pax, timer_name, n * bs);
  const std::span<const T> values = field.data();
  auto kernel = [state, values, n, bs](T* be, const T* w, const T*, const U*,
                                       const int*, const std::uint8_t*, void*)
  {
    const std::int32_t c = static_cast<std::int32_t>(w[0]);
    state->seek(c);
    const transfer::TabulatedBatch<U>& batch = state->batch;
    const std::int32_t q0 = batch.begin(c);
    const std::size_t cell_np = batch.begin(c + 1) - q0;
    if (cell_np == 0)
      return;

    const mdspan_t<const U, 2> phi(batch.basis(c).data(), cell_np, n);
    const mdspan_t<const T, 2> u(values.data() + q0 * bs, cell_np, bs);
    const mdspan_t<double, 2> b(state->work.data(), n, bs);
    std::ranges::fill(state->work, 0.0);
    for (std::size_t p = 0; p < cell_np; ++p)
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        const double phi_i = phi(p, i);
        for (std::size_t k = 0; k < bs; ++k)
          b(i, k) += phi_i * u(p, k);
      }
    }
    for (std::size_t i = 0; i < n * bs; ++i)
      be[i] = static_cast<T>(state->work[i]);
  };
  return impl::cell_form<T, U>({V}, std::move(kernel));
}

/// Add the particles' mass matrix on a function space (see mass_form())
/// to a matrix.
///
/// As for DOLFINx's assembly of a form, the matrix is neither zeroed
/// nor finalised, rows and columns of DoFs with a boundary condition
/// are left out, and their diagonal is not set.
///
/// @tparam T The scalar type of the matrix
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param mat_add The function that adds a cell's values to the matrix
/// (see dolfinx::fem::assemble_matrix)
/// @param V The function space of the test and trial functions
/// @param pax The particles, sorted by cell
/// @param bcs The boundary conditions
/// @throws std::runtime_error As mass_form() and cell_coefficients(),
/// or if the pull-back of a particle does not converge
template <std::floating_point T, std::floating_point U = T>
void assemble_matrix(
    auto mat_add, std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
    const Particles<U>& pax,
    const std::vector<
        std::reference_wrapper<const dolfinx::fem::DirichletBC<T, U>>>& bcs
    = {})
{
  const std::string timer_name = "leopart::assemble::assemble_matrix";
  dolfinx::common::Timer timer(timer_name);
  const dolfinx::fem::Form<T, U> a = mass_form<T, U>(V, pax, timer_name);
  const std::vector<T> cells = cell_coefficients<T>(
      a.domain(dolfinx::fem::IntegralType::cell, 0, 0).size());
  dolfinx::fem::assemble_matrix(
      mat_add, a, std::span<const T>(),
      {{{dolfinx::fem::IntegralType::cell, 0},
        {std::span<const T>(cells), 1}}},
      bcs);
}

/// Add the load vector of a particle field on a function space (see
/// load_form()) to a vector.
///
/// As for DOLFINx's assembly of a form, the vector is not zeroed, and
/// the values added to ghost DoFs are left for the caller to send to
/// their owners.
///
/// @tparam T The scalar type of the vector, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param b The vector's array, including its ghosts
/// @param V The function space of the test function
/// @param pax The particles, sorted by cell
/// @param field The field of \p pax
/// @throws std::runtime_error As load_form() and cell_coefficients(),
/// or if the pull-back of a particle does not converge
template <std::floating_point T, std::floating_point U = T>
void assemble_vector(std::span<T> b,
                     std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
                     const Particles<U>& pax, const Field<T>& field)
{
  const std::string timer_name = "leopart::assemble::assemble_vector";
  dolfinx::common::Timer timer(timer_name);
  const dolfinx::fem::Form<T, U> L = load_form<T, U>(V, pax, field, timer_name);
  const std::vector<T> cells = cell_coefficients<T>(
      L.domain(dolfinx::fem::IntegralType::cell, 0, 0).size());
  dolfinx::fem::assemble_vector(
      b, L, std::span<const T>(),
      {{{dolfinx::fem::IntegralType::cell, 0},
        {std::span<const T>(cells), 1}}});
}
} // namespace leopart::assemble
