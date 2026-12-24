// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Property.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx.h>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace leopart::transfer
{
namespace md = dolfinx::md;
using leopart::utils::mdspan_t;

/// A batch of the transfers is as many consecutive cells as hold at
/// most this many particles, and at least one cell. Tabulating cell by
/// cell costs a call's overhead for a few points, and much larger
/// batches fall out of the cache: 512 was the fastest of 1 cell, 64,
/// 512, 4096 and 32768 particles projecting onto DG1 and DG2 on
/// triangles and tetrahedra.
constexpr std::int32_t batch_size = 512;

/// Pulls particles back to the reference coordinates of their cell, one
/// cell's particles at a time, as both transfers need before they
/// tabulate a basis: set_cell(), then pull_back().
///
/// The pull-back is relative to the cell's first node (see
/// utils::cell_nodes_relative_to_first), and on an affine cell the
/// Jacobian is computed once for the cell.
///
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
template <std::floating_point U>
class CellPullBack
{
public:
  /// @param mesh The mesh, which must outlive this object
  /// @param x The particles' positions, which must outlive this object
  /// @param tol Tolerance of the Newton solver used on non-affine cells
  /// (see utils::newton_tol())
  /// @param maxit Maximum Newton iterations on non-affine cells
  /// @throws std::runtime_error if the positions have fewer components
  /// than the mesh's geometric dimension
  CellPullBack(const dolfinx::mesh::Mesh<U>& mesh, const Property<U>& x,
               double tol = leopart::utils::newton_tol<U>(), int maxit = 15)
      : _cmap(mesh.geometry().cmaps().front()),
        _x_dofmap(mesh.geometry().dofmaps().front()),
        _x_g(mesh.geometry().x()), _x(x.data()), _xdim(x.value_size()),
        _gdim(mesh.geometry().dim()), _tdim(mesh.topology()->dim()),
        _num_nodes(_cmap.dim()), _affine(_cmap.is_affine()), _tol(tol),
        _maxit(maxit), _dphi_b(_tdim * _num_nodes),
        _coords_b(_num_nodes * _gdim), _det_scratch(2 * _gdim * _tdim)
  {
    if (_xdim < _gdim)
    {
      throw std::runtime_error(
          "Number of point components must be at least the geometric "
          "dimension");
    }
    const std::array<std::size_t, 4> shape = _cmap.tabulate_shape(1, 1);
    _phi_b.resize(shape[0] * shape[1] * shape[2] * shape[3]);
    if (_affine)
      tabulate_derivatives(std::vector<U>(_tdim, 0));
  }

  /// Whether the cells are affine, so that the Jacobian is constant on
  /// each
  bool affine() const { return _affine; }

  /// Set the cell that pull_back() and compute_jacobian_at() refer to
  void set_cell(std::int32_t cell)
  {
    _origin = leopart::utils::cell_nodes_relative_to_first<U>(
        _x_g, _x_dofmap, cell, _gdim, _coords_b);
    if (_affine)
      compute_jacobian();
  }

  /// Pull the particles [\p q0, \p q0 + \p n), which the cell holds,
  /// back to its reference coordinates
  ///
  /// @param[in] q0 The first of the particles
  /// @param[in] n The number of particles
  /// @param[out] X The reference coordinates, shape (n, tdim), row major
  /// @throws std::runtime_error if the pull-back of a particle on a
  /// non-affine cell does not converge
  void pull_back(std::int32_t q0, std::size_t n, U* X)
  {
    const std::array<U, 3> origin = _origin;
    const U* x = _x.data() + static_cast<std::size_t>(q0) * _xdim;
    if (_affine)
    {
      // X = K (x - x0)
      const mdspan_t<const U, 2> K(_K_b.data(), _tdim, _gdim);
      for (std::size_t p = 0; p < n; ++p)
      {
        std::array<U, 3> dx{};
        for (std::size_t j = 0; j < _gdim; ++j)
          dx[j] = x[p * _xdim + j] - origin[j];
        for (std::size_t i = 0; i < _tdim; ++i)
        {
          U Xi = 0;
          for (std::size_t j = 0; j < _gdim; ++j)
            Xi += K(i, j) * dx[j];
          X[p * _tdim + i] = Xi;
        }
      }
    }
    else
    {
      _dx_b.resize(n * _gdim);
      for (std::size_t p = 0; p < n; ++p)
        for (std::size_t j = 0; j < _gdim; ++j)
          _dx_b[p * _gdim + j] = x[p * _xdim + j] - origin[j];
      _cmap.pull_back_nonaffine(
          mdspan_t<U, 2>(X, n, _tdim),
          mdspan_t<const U, 2>(_dx_b.data(), n, _gdim),
          mdspan_t<const U, 2>(_coords_b.data(), _num_nodes, _gdim), _tol,
          _maxit);
    }
  }

  /// Compute jacobian(), jacobian_inverse() and jacobian_determinant()
  /// at a point of the cell. On an affine cell they are those of the
  /// cell, whatever the point, and only the determinant is left to
  /// compute.
  ///
  /// @param[in] X The point's reference coordinates, size tdim
  void compute_jacobian_at(std::span<const U> X)
  {
    if (!_affine)
    {
      tabulate_derivatives(X);
      compute_jacobian();
    }
    _detJ = dolfinx::fem::CoordinateElement<U>::compute_jacobian_determinant(
        mdspan_t<U, 2>(_J_b.data(), _gdim, _tdim), _det_scratch);
  }

  /// The Jacobian of compute_jacobian_at(), shape (gdim, tdim)
  mdspan_t<const U, 2> jacobian() const
  {
    return mdspan_t<const U, 2>(_J_b.data(), _gdim, _tdim);
  }

  /// The inverse Jacobian of compute_jacobian_at(), shape (tdim, gdim)
  mdspan_t<const U, 2> jacobian_inverse() const
  {
    return mdspan_t<const U, 2>(_K_b.data(), _tdim, _gdim);
  }

  /// The Jacobian determinant of compute_jacobian_at()
  U jacobian_determinant() const { return _detJ; }

private:
  // Tabulate the derivatives of the geometry basis at a reference
  // point, shape (tdim, number of geometry nodes). The tabulated basis
  // has shape (tdim + 1, 1, number of geometry nodes, 1): the basis,
  // then its derivative in each reference direction.
  void tabulate_derivatives(std::span<const U> X)
  {
    _cmap.tabulate(1, X, {1, _tdim}, _phi_b);
    std::copy_n(_phi_b.begin() + _num_nodes, _tdim * _num_nodes,
                _dphi_b.begin());
  }

  // The Jacobian and its inverse from the tabulated derivatives and the
  // cell's nodes. compute_jacobian adds to J.
  void compute_jacobian()
  {
    _J_b.fill(0);
    const mdspan_t<U, 2> J(_J_b.data(), _gdim, _tdim);
    dolfinx::fem::CoordinateElement<U>::compute_jacobian(
        mdspan_t<const U, 2>(_dphi_b.data(), _tdim, _num_nodes),
        mdspan_t<const U, 2>(_coords_b.data(), _num_nodes, _gdim), J);
    dolfinx::fem::CoordinateElement<U>::compute_jacobian_inverse(
        J, mdspan_t<U, 2>(_K_b.data(), _tdim, _gdim));
  }

  const dolfinx::fem::CoordinateElement<U>& _cmap;
  md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> _x_dofmap;
  std::span<const U> _x_g;
  std::span<const U> _x;
  std::size_t _xdim, _gdim, _tdim, _num_nodes;
  bool _affine;
  double _tol;
  int _maxit;

  // The geometry basis and its derivatives at one point, the cell's
  // first node and its nodes relative to it, and the Jacobian with its
  // inverse
  std::vector<U> _phi_b, _dphi_b, _coords_b, _dx_b, _det_scratch;
  std::array<U, 3> _origin{};
  std::array<U, 9> _J_b{}, _K_b{};
  U _detJ = 0;
};

/// What a TabulatedBatch tabulates of an element besides its basis
enum class Derivatives : std::int8_t
{
  /// Nothing
  none,
  /// The first derivatives of the basis in the reference coordinates
  reference,
  /// Those, and the gradient of the basis on the cell (see
  /// TabulatedBatch::basis_and_gradient()), for a scalar-valued basis
  /// that is mapped from the reference cell by the identity
  physical
};

/// The basis of an element at the particles of a batch of consecutive
/// cells (see batch_size): load() pulls the batch's particles back to
/// reference coordinates and tabulates the basis at all of them in one
/// call, and the cells of the batch are then read one at a time.
///
/// The basis is that of the reference cell, without DoF
/// transformations or a push-forward, and of a blocked element it is
/// the scalar basis. Its first derivatives in the reference coordinates
/// are tabulated with it for the elements that they are asked for,
/// and mapped to the gradient on the cell for those that it is asked
/// for: by the cell's inverse Jacobian on an affine cell, and by that
/// at each particle otherwise.
/// Several elements may be tabulated at the same particles, which are
/// pulled back once. Work memory is that of one batch, whatever the
/// number of particles.
///
/// It sees nothing of the particles' data, and nothing of what is done
/// with a cell: whoever loads the batch also visits its cells.
///
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
template <std::floating_point U>
class TabulatedBatch
{
public:
  /// @param mesh The mesh, which must outlive this object
  /// @param element The element to tabulate, which must outlive this
  /// object
  /// @param offsets The particles of cell c are [offsets[c],
  /// offsets[c + 1]) of \p x, as Particles holds them. Cells past the
  /// last that the offsets cover have no particles.
  /// @param x The particles' positions, which must outlive this object
  /// @param timer_name The time spent in load() is registered under
  /// this name followed by " pull back" and " tabulate"
  /// @param tol Tolerance of the Newton solver used on non-affine cells
  /// (see utils::newton_tol())
  /// @param maxit Maximum Newton iterations on non-affine cells
  /// @throws std::runtime_error if the positions have fewer components
  /// than the mesh's geometric dimension
  TabulatedBatch(const dolfinx::mesh::Mesh<U>& mesh,
                 const dolfinx::fem::FiniteElement<U>& element,
                 std::span<const std::int32_t> offsets, const Property<U>& x,
                 const std::string& timer_name,
                 double tol = leopart::utils::newton_tol<U>(), int maxit = 15)
      : TabulatedBatch(mesh, std::vector{std::cref(element)}, offsets, x,
                       timer_name, tol, maxit)
  {
  }

  /// As for one element, tabulating each of several elements, none of
  /// them mixed
  /// @param elements The elements to tabulate, which must outlive this
  /// object
  /// @param derivatives What to tabulate of each element besides its
  /// basis: nothing of an element past the last that is listed
  TabulatedBatch(
      const dolfinx::mesh::Mesh<U>& mesh,
      const std::vector<
          std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>&
          elements,
      std::span<const std::int32_t> offsets, const Property<U>& x,
      const std::string& timer_name,
      double tol = leopart::utils::newton_tol<U>(), int maxit = 15,
      std::vector<Derivatives> derivatives = {})
      : _elements(elements), _derivatives(std::move(derivatives)),
        _offsets(offsets),
        _num_indexed_cells(static_cast<std::int32_t>(offsets.size()) - 1),
        _tdim(mesh.topology()->dim()), _gdim(mesh.geometry().dim()),
        _pull(mesh, x, tol, maxit),
        _timer_pull_back(timer_name + " pull back"),
        _timer_tabulate(timer_name + " tabulate"), _phi_b(elements.size()),
        _grad_b(elements.size())
  {
    _derivatives.resize(elements.size(), Derivatives::none);
    _physical = std::ranges::find(_derivatives, Derivatives::physical)
                != _derivatives.end();
    for (const dolfinx::fem::FiniteElement<U>& element : elements)
    {
      _basis_size.push_back(element.space_dimension() / element.block_size()
                            * element.reference_value_size());
    }
  }

  /// As above, with the default tolerance and iterations of the
  /// pull-back
  TabulatedBatch(
      const dolfinx::mesh::Mesh<U>& mesh,
      const std::vector<
          std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>&
          elements,
      std::span<const std::int32_t> offsets, const Property<U>& x,
      const std::string& timer_name, std::vector<Derivatives> derivatives)
      : TabulatedBatch(mesh, elements, offsets, x, timer_name,
                       leopart::utils::newton_tol<U>(), 15,
                       std::move(derivatives))
  {
  }

  /// Load the batch that starts at a cell: pull its particles back and
  /// tabulate the basis at them. The batch loaded before is lost.
  ///
  /// @param c0 The first cell of the batch
  /// @param cells_end The batch ends before this cell
  /// @return The end of the batch: its cells are [\p c0, the returned
  /// cell)
  /// @throws std::runtime_error if the pull-back of a particle on a
  /// non-affine cell does not converge
  std::int32_t load(std::int32_t c0, std::int32_t cells_end)
  {
    std::int32_t c1 = c0 + 1;
    while (c1 < cells_end and begin(c1 + 1) - begin(c0) <= batch_size)
      ++c1;
    _p0 = begin(c0);
    const std::size_t batch_np = begin(c1) - _p0;
    _batch_np = batch_np;
    if (batch_np == 0)
      return c1;
    _X_b.resize(batch_np * _tdim);

    _timer_pull_back.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::int32_t q0 = begin(c);
      const std::size_t cell_np = begin(c + 1) - q0;
      if (cell_np > 0)
      {
        _pull.set_cell(c);
        _pull.pull_back(q0, cell_np, _X_b.data() + (q0 - _p0) * _tdim);
      }
    }
    _timer_pull_back.stop();

    _timer_tabulate.resume();
    for (std::size_t e = 0; e < _elements.size(); ++e)
    {
      // The basis, and after it its derivative in each reference
      // direction
      const bool first = _derivatives[e] != Derivatives::none;
      _phi_b[e].resize((first ? 1 + _tdim : 1) * batch_np * _basis_size[e]);
      _elements[e].get().tabulate(_phi_b[e], _X_b, {batch_np, _tdim},
                                  first ? 1 : 0);
    }
    if (_physical)
      map_gradients(c0, c1);
    _timer_tabulate.stop();
    return c1;
  }

  /// The first particle of a cell. The cell's particles are [begin(c),
  /// begin(c + 1)).
  std::int32_t begin(std::int32_t c) const
  {
    return _offsets[std::min(c, _num_indexed_cells)];
  }

  /// The basis of an element at the particles of a cell of the loaded
  /// batch, shape (number of particles, number of basis functions,
  /// reference value size), row major
  /// @param c The cell
  /// @param e The element, by its place among those tabulated
  std::span<const U> basis(std::int32_t c, std::size_t e = 0) const
  {
    return std::span<const U>(
        _phi_b[e].data() + (begin(c) - _p0) * _basis_size[e],
        (begin(c + 1) - begin(c)) * _basis_size[e]);
  }

  /// The derivative in a reference direction of the basis of an element
  /// at the particles of a cell of the loaded batch, shaped as basis().
  /// The element is one whose derivatives are tabulated.
  /// @param c The cell
  /// @param k The reference direction
  /// @param e The element, by its place among those tabulated
  std::span<const U> basis_derivative(std::int32_t c, std::size_t k,
                                      std::size_t e = 0) const
  {
    assert(_derivatives[e] != Derivatives::none);
    return std::span<const U>(
        _phi_b[e].data()
            + ((1 + k) * _batch_np + begin(c) - _p0) * _basis_size[e],
        (begin(c + 1) - begin(c)) * _basis_size[e]);
  }

  /// The basis of an element and its gradient on the cell at the
  /// particles of a cell of the loaded batch, shape (number of
  /// particles, 1 + gdim, number of basis functions), row major: for
  /// each particle the basis, then its derivative in each direction of
  /// the mesh's geometry. The element is one whose gradient is
  /// tabulated.
  /// @param c The cell
  /// @param e The element, by its place among those tabulated
  std::span<const U> basis_and_gradient(std::int32_t c,
                                        std::size_t e = 0) const
  {
    assert(_derivatives[e] == Derivatives::physical);
    const std::size_t size = (1 + _gdim) * _basis_size[e];
    return std::span<const U>(_grad_b[e].data() + (begin(c) - _p0) * size,
                              (begin(c + 1) - begin(c)) * size);
  }

  /// The reference coordinates of the particles of a cell of the loaded
  /// batch, shape (number of particles, tdim), row major
  std::span<const U> X(std::int32_t c) const
  {
    return std::span<const U>(_X_b.data() + (begin(c) - _p0) * _tdim,
                              (begin(c + 1) - begin(c)) * _tdim);
  }

  /// The pull-back that load() uses, for the Jacobians of a cell: after
  /// load() it refers to the last cell of the batch that has particles
  CellPullBack<U>& pull_back() { return _pull; }

private:
  // Map the reference derivatives of the batch [c0, c1) to gradients
  // on the cells, for the elements that it is asked for
  void map_gradients(std::int32_t c0, std::int32_t c1)
  {
    for (std::size_t e = 0; e < _elements.size(); ++e)
    {
      if (_derivatives[e] == Derivatives::physical)
        _grad_b[e].resize(_batch_np * (1 + _gdim) * _basis_size[e]);
    }
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::size_t q0 = begin(c) - _p0;
      const std::size_t q1 = begin(c + 1) - _p0;
      if (q0 == q1)
        continue;
      _pull.set_cell(c);
      for (std::size_t q = q0; q < q1; ++q)
      {
        if (!_pull.affine())
        {
          _pull.compute_jacobian_at(
              std::span<const U>(_X_b.data() + q * _tdim, _tdim));
        }
        const mdspan_t<const U, 2> K = _pull.jacobian_inverse();
        for (std::size_t e = 0; e < _elements.size(); ++e)
        {
          if (_derivatives[e] != Derivatives::physical)
            continue;
          const std::size_t n = _basis_size[e];
          const U* phi = _phi_b[e].data();
          U* out = _grad_b[e].data() + q * (1 + _gdim) * n;
          std::copy_n(phi + q * n, n, out);
          for (std::size_t d = 0; d < _gdim; ++d)
          {
            U* out_d = out + (1 + d) * n;
            std::fill_n(out_d, n, U(0));
            for (std::size_t k = 0; k < _tdim; ++k)
            {
              const U K_kd = K(k, d);
              const U* dphi_k = phi + ((1 + k) * _batch_np + q) * n;
              for (std::size_t i = 0; i < n; ++i)
                out_d[i] += dphi_k[i] * K_kd;
            }
          }
        }
      }
    }
  }

  std::vector<std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>
      _elements;
  std::vector<Derivatives> _derivatives;
  bool _physical = false;
  std::span<const std::int32_t> _offsets;
  std::int32_t _num_indexed_cells;
  std::size_t _tdim, _gdim;
  std::vector<std::size_t> _basis_size;
  CellPullBack<U> _pull;
  utils::SectionTimer _timer_pull_back, _timer_tabulate;

  // The loaded batch: its first particle, the number of its particles,
  // their reference coordinates and the basis of each element at them,
  // followed by its derivatives where they are tabulated, and the
  // basis with its gradient on the cell where that is
  std::int32_t _p0 = 0;
  std::size_t _batch_np = 0;
  std::vector<U> _X_b;
  std::vector<std::vector<U>> _phi_b, _grad_b;
};

/// Throw unless the basis of an element at a particle is its basis on
/// the reference cell, which is all that TabulatedBatch gives: a
/// scalar-valued basis, possibly blocked (e.g. a vector Lagrange
/// space), mapped from the reference cell by the identity, as for
/// Lagrange elements.
///
/// @param element The element
/// @param what What needs it, to start the error messages with
template <std::floating_point U>
void check_scalar_basis(const dolfinx::fem::FiniteElement<U>& element,
                        const std::string& what)
{
  if (element.is_mixed())
  {
    throw std::runtime_error(
        what + " is not supported for mixed spaces. Use each subspace "
        "instead.");
  }

  if (element.reference_value_size() != 1)
  {
    throw std::runtime_error(
        what + " requires a scalar-valued basis, optionally blocked (e.g. "
        "a vector DG space). Spaces with a vector-valued basis, such as "
        "Raviart-Thomas or Nedelec, are not supported.");
  }

  if (element.map_type() != basix::maps::type::identity)
  {
    throw std::runtime_error(
        what + " requires a basis mapped from the reference cell by the "
        "identity.");
  }
}

/// Throw unless a particle property has one component for each block of
/// an element
///
/// @param element The element
/// @param property The particle property
template <std::floating_point T, std::floating_point U>
void check_property_value_size(const dolfinx::fem::FiniteElement<U>& element,
                               const Property<T>& property)
{
  const int block_size = element.block_size();
  if (property.value_size() != static_cast<std::size_t>(block_size))
  {
    throw std::runtime_error(
        "Particle property \"" + property.name + "\" has value size "
        + std::to_string(property.value_size())
        + ", which does not match the function space's value size "
        + std::to_string(block_size) + ".");
  }
}
} // namespace leopart::transfer
