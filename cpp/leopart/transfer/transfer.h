// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Field.h>
#include <leopart/Particles.h>
#include <leopart/external/quadprog_mdspan/QuadProg++.hh>
#include <leopart/common/math.h>
#include <leopart/common/utils.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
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

/// A timer of a section of a function that is entered many times: it
/// runs only between resume() and stop(). A stopped timer registers
/// nothing when destroyed, so it is flushed, also on a throw.
class SectionTimer
{
public:
  explicit SectionTimer(const std::string& name) : _timer(name)
  {
    _timer.stop();
  }
  ~SectionTimer()
  {
    _timer.stop();
    _timer.flush();
  }
  void resume() { _timer.resume(); }
  void stop() { _timer.stop(); }

private:
  dolfinx::common::Timer<> _timer;
};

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
  CellPullBack(const dolfinx::mesh::Mesh<U>& mesh, const Field<U>& x,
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
                 std::span<const std::int32_t> offsets, const Field<U>& x,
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
      std::span<const std::int32_t> offsets, const Field<U>& x,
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
      std::span<const std::int32_t> offsets, const Field<U>& x,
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
  SectionTimer _timer_pull_back, _timer_tabulate;

  // The loaded batch: its first particle, the number of its particles,
  // their reference coordinates and the basis of each element at them,
  // followed by its derivatives where they are tabulated, and the
  // basis with its gradient on the cell where that is
  std::int32_t _p0 = 0;
  std::size_t _batch_np = 0;
  std::vector<U> _X_b;
  std::vector<std::vector<U>> _phi_b, _grad_b;
};

namespace impl
{
/// The components of a value that each block of an element holds:
/// component k for block k, or for a symmetric tensor, whose blocks are
/// its lower triangle row by row, the entry and its transpose
template <std::floating_point U>
std::vector<std::array<std::size_t, 2>>
block_components(const dolfinx::fem::FiniteElement<U>& element)
{
  const std::size_t bs = element.block_size();
  std::vector<std::array<std::size_t, 2>> components(bs);
  for (std::size_t k = 0; k < bs; ++k)
    components[k] = {k, k};
  if (element.symmetric())
  {
    const std::size_t value_size = element.value_size();
    std::size_t n = 0;
    while (n * n < value_size)
      ++n;
    for (std::size_t k = 0, row = 0, col = 0; k < bs; ++k)
    {
      components[k] = {row * n + col, col * n + row};
      if (col++ == row)
      {
        ++row;
        col = 0;
      }
    }
  }
  return components;
}

/// The loop of transfer_to_particles() and accumulate_to_particles():
/// with \p combine, each particle's datum becomes \p field_scale times
/// itself plus \p f_scale times the function's value, and without, the
/// function's value. With \p field_scale zero the datum is not read.
/// \p combine is a template parameter because storing by way of the
/// combining loop, with scales zero and one, is measurably slower than
/// assigning.
///
/// The particles are given as Particles holds them, and need not be in
/// one: the particles of cell c are [offsets[c], offsets[c + 1]) of the
/// positions \p x and of \p field.
template <bool combine, std::floating_point T, std::floating_point U>
void interpolate_at_particles(
  std::span<const std::int32_t> offsets, const Field<U>& x, Field<T>& field,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const T field_scale, const T f_scale, const double tol, const int maxit)
{
  const std::string timer_name = "leopart::transfer::transfer_to_particles";
  dolfinx::common::Timer timer(timer_name);
  SectionTimer timer_evaluate(timer_name + " evaluate");

  std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V
      = f->function_space();
  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh = V->mesh();
  const std::size_t tdim = mesh->topology()->dim();

  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  const std::size_t bs = element->block_size();
  if (element->is_mixed())
  {
    throw std::runtime_error(
        "Interpolation from mixed spaces is not supported. Interpolate "
        "from each subspace instead.");
  }
  const std::size_t value_size = element->value_size();
  const std::size_t field_value_size = field.value_size();
  if (field_value_size < value_size)
  {
    throw std::runtime_error(
        "Particle field \"" + field.name + "\" has value size "
        + std::to_string(field_value_size)
        + ", which is less than the function's value size "
        + std::to_string(value_size) + ".");
  }

  // The basis of a blocked space is scalar. Its values at a point have
  // shape (space_dimension, reference_value_size) on the reference
  // cell and (space_dimension, basis_value_size) on the cell.
  const std::size_t space_dimension = element->space_dimension() / bs;
  const std::size_t reference_value_size = element->reference_value_size();
  const std::size_t basis_value_size = (bs == 1) ? value_size : 1;
  const bool identity_map
      = element->map_type() == basix::maps::type::identity;
  std::span<const T> coefficients = f->x()->array();

  // A cell's coefficients are gathered by the DoF map's block size,
  // which is the element's, or one in a subspace, whose DoF map lists
  // every component's DoF: either way in the order (basis function,
  // block)
  std::shared_ptr<const dolfinx::fem::DofMap> dofmap = V->dofmap();
  const std::size_t bs_dof = dofmap->bs();

  // The components of a particle's datum that block k is written to
  const std::vector<std::array<std::size_t, 2>> components
      = block_components(*element);

  // Each cell orders and orients its DoFs. Where that is not in the
  // DoF map, the transformation T applies to the basis: u = c . (T phi),
  // which is (T^t c) . phi, so it is applied transposed to the cell's
  // coefficients, once, in place of to the basis at every particle.
  std::span<const std::uint32_t> cell_info;
  if (element->needs_dof_transformations())
  {
    mesh->topology_mutable()->create_entity_permutations();
    cell_info = std::span(mesh->topology()->get_cell_permutation_info());
  }
  const auto apply_dof_transformation
      = element->template dof_transformation_fn<T>(
          dolfinx::fem::doftransform::transpose);

  const auto push_forward
      = element->basix_element().template map_fn<
          mdspan_t<T, 2>, mdspan_t<const T, 2>, mdspan_t<const U, 2>,
          mdspan_t<const U, 2>>();

  const std::int32_t ncells = static_cast<std::int32_t>(offsets.size()) - 1;
  const std::span<T> u = field.data();
  [[maybe_unused]] const bool keep = field_scale != 0;
  TabulatedBatch<U> batch(*mesh, *element, offsets, x, timer_name, tol, maxit);
  CellPullBack<U>& pull = batch.pull_back();

  // Work arrays: a cell's coefficients, shape (space_dimension, bs),
  // and a particle's value on the reference cell, shape (bs,
  // reference_value_size), and on the cell, shape (bs,
  // basis_value_size).
  std::vector<T> cell_coefficients(space_dimension * bs);
  std::vector<T> reference_value_b(bs * reference_value_size);
  std::vector<T> value_b(bs * basis_value_size);
  const mdspan_t<const T, 2> reference_value(reference_value_b.data(), bs,
                                             reference_value_size);
  mdspan_t<T, 2> value(value_b.data(), bs, basis_value_size);

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    timer_evaluate.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::int32_t q0 = offsets[c];
      const std::size_t cell_np = offsets[c + 1] - q0;
      if (cell_np == 0)
        continue;

      std::span<const std::int32_t> dofs = dofmap->cell_dofs(c);
      for (std::size_t i = 0; i < dofs.size(); ++i)
        for (std::size_t k = 0; k < bs_dof; ++k)
          cell_coefficients[i * bs_dof + k]
              = coefficients[dofs[i] * bs_dof + k];
      apply_dof_transformation(cell_coefficients, cell_info, c, 1);

      // A push-forward needs the Jacobian: the cell's, if it is
      // affine, and otherwise that at each particle
      const std::span<const U> X_c = batch.X(c);
      if (!identity_map)
      {
        pull.set_cell(c);
        if (pull.affine())
          pull.compute_jacobian_at(X_c.first(tdim));
      }

      const U* phi_c = batch.basis(c).data();
      for (std::size_t p = 0; p < cell_np; ++p)
      {
        const U* phi
            = phi_c + p * space_dimension * reference_value_size;
        std::ranges::fill(reference_value_b, 0);
        for (std::size_t i = 0; i < space_dimension; ++i)
          for (std::size_t r = 0; r < reference_value_size; ++r)
            for (std::size_t k = 0; k < bs; ++k)
              reference_value_b[k * reference_value_size + r]
                  += cell_coefficients[i * bs + k]
                     * phi[i * reference_value_size + r];

        const T* values = reference_value_b.data();
        if (!identity_map)
        {
          if (!pull.affine())
          {
            pull.compute_jacobian_at(X_c.subspan(p * tdim, tdim));
          }
          push_forward(value, reference_value, pull.jacobian(),
                       pull.jacobian_determinant(), pull.jacobian_inverse());
          values = value_b.data();
        }

        T* u_p = u.data() + (q0 + p) * field_value_size;
        if constexpr (combine)
        {
          // A datum that is not kept is not read
          if (keep)
          {
            for (std::size_t i = 0; i < field_value_size; ++i)
              u_p[i] *= field_scale;
          }
          else
            std::fill_n(u_p, field_value_size, T(0));
          for (std::size_t k = 0; k < bs; ++k)
          {
            for (std::size_t j = 0; j < basis_value_size; ++j)
            {
              const T v = f_scale * values[k * basis_value_size + j];
              const std::size_t i0 = j * bs + components[k][0];
              const std::size_t i1 = j * bs + components[k][1];
              u_p[i0] += v;
              if (i1 != i0)
                u_p[i1] += v;
            }
          }
        }
        else
        {
          for (std::size_t k = 0; k < bs; ++k)
          {
            for (std::size_t j = 0; j < basis_value_size; ++j)
            {
              u_p[j * bs + components[k][0]]
                  = values[k * basis_value_size + j];
              u_p[j * bs + components[k][1]]
                  = values[k * basis_value_size + j];
            }
          }
          std::fill(u_p + value_size, u_p + field_value_size, T(0));
        }
      }
    }
    timer_evaluate.stop();

    c0 = c1;
  }
}
} // namespace impl

/// Transfer information from the FE \p field to the particles by
/// interpolating the finite element function at particles' positions.
/// Given \f(n_p\f) particles with positions \f(x_p\f), we compute
///  particle data \f(u_p\f)
///
/// \f[
///    u_p = u(x_p), \quad p = 1,\ldots,n_p
/// \f]
///
/// The cells are visited in order, a batch at a time: the particles of
/// a batch of cells are pulled back to reference coordinates (see
/// CellPullBack), the basis is tabulated at all of them in one call,
/// and each cell's coefficients are then gathered once and contracted
/// with the basis at each of its particles. Work memory is that of one
/// batch, whatever the number of particles.
///
/// A basis that is not mapped from the reference cell by the identity,
/// such as Raviart-Thomas or Nedelec, is pushed forward, and the
/// orientation of each cell's DoFs is accounted for. Mixed spaces are
/// not supported, but a function in a subspace of one is, such as the
/// velocity of a mixed velocity and pressure.
///
/// The values of ghost DoFs are read, so the function must have been
/// scattered forward.
///
/// The field may have more components than the function has, as the
/// velocity of particles with three position components in a 2D mesh
/// has: the function's value is written to the first of them, and the
/// rest are set to zero.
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
/// @throws std::runtime_error if the space is mixed, the field's value
/// size is less than the function's, or the pull-back of a particle
/// does not converge
template <std::floating_point T, std::floating_point U = T>
void transfer_to_particles(
  const Particles<U>& particles, Field<T>& field,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::interpolate_at_particles<false, T, U>(
    particles.cell_offsets(), particles.x(), field, f, T(0), T(1), tol, maxit);
}

/// As transfer_to_particles(), combining the function's value with the
/// field's in the same pass over the particles:
///
/// \f[
///    u_p \leftarrow a u_p + b u(x_p), \quad p = 1,\ldots,n_p
/// \f]
///
/// so that a sum of scaled functions needs no field or array for each.
/// With \p field_scale zero the field is not read, and may hold
/// anything. Components of the field past the function's are scaled by
/// \p field_scale. The time is recorded under transfer_to_particles()'s
/// timers.
///
/// @param particles Particles collection
/// @param field Field data to combine the interpolation with
/// @param field_scale The scale a of the field's values
/// @param f_scale The scale b of the function's values
/// @param f The finite element function to be interpolated
/// @param tol As for transfer_to_particles()
/// @param maxit As for transfer_to_particles()
/// @throws std::runtime_error As transfer_to_particles()
template <std::floating_point T, std::floating_point U = T>
void accumulate_to_particles(
  const Particles<U>& particles, Field<T>& field, const T field_scale,
  const T f_scale,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::interpolate_at_particles<true, T, U>(
    particles.cell_offsets(), particles.x(), field, f, field_scale, f_scale,
    tol, maxit);
}

namespace impl
{
/// The loop of transfer_gradient_to_particles() and
/// transfer_value_and_gradient_to_particles(): the gradient of the
/// function at the particles, and with \p value its value there too,
/// from the one pull-back and tabulation.
template <std::floating_point T, std::floating_point U>
void gradient_at_particles(
  const Particles<U>& particles, Field<T>* value, Field<T>& field,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol, const int maxit)
{
  const std::string timer_name
      = "leopart::transfer::transfer_gradient_to_particles";
  dolfinx::common::Timer timer(timer_name);
  SectionTimer timer_evaluate(timer_name + " evaluate");

  std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V
      = f->function_space();
  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh = V->mesh();
  const std::size_t tdim = mesh->topology()->dim();
  const std::size_t gdim = mesh->geometry().dim();

  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  if (element->is_mixed())
  {
    throw std::runtime_error(
        "The gradient of a function of a mixed space is not supported. "
        "Take that of each subfunction instead.");
  }
  const std::size_t bs = element->block_size();
  const std::size_t value_size = element->value_size();
  const std::size_t field_value_size = field.value_size();
  if (field_value_size != value_size * gdim)
  {
    throw std::runtime_error(
        "Particle field \"" + field.name + "\" has value size "
        + std::to_string(field_value_size)
        + ", and the function's gradient has "
        + std::to_string(value_size * gdim) + ".");
  }
  const std::size_t u_value_size = value ? value->value_size() : 0;
  if (value and u_value_size < value_size)
  {
    throw std::runtime_error(
        "Particle field \"" + value->name + "\" has value size "
        + std::to_string(u_value_size)
        + ", which is less than the function's value size "
        + std::to_string(value_size) + ".");
  }
  const bool identity_map
      = element->map_type() == basix::maps::type::identity;
  if (!identity_map and !mesh->geometry().cmaps().front().is_affine())
  {
    throw std::runtime_error(
        "The gradient of a function whose basis is not mapped from the "
        "reference cell by the identity is supported on affine cells "
        "only.");
  }

  // As in impl::interpolate_at_particles
  const std::size_t space_dimension = element->space_dimension() / bs;
  const std::size_t reference_value_size = element->reference_value_size();
  const std::size_t basis_value_size = (bs == 1) ? value_size : 1;
  std::span<const T> coefficients = f->x()->array();
  std::shared_ptr<const dolfinx::fem::DofMap> dofmap = V->dofmap();
  const std::size_t bs_dof = dofmap->bs();
  const std::vector<std::array<std::size_t, 2>> components
      = impl::block_components(*element);

  std::span<const std::uint32_t> cell_info;
  if (element->needs_dof_transformations())
  {
    mesh->topology_mutable()->create_entity_permutations();
    cell_info = std::span(mesh->topology()->get_cell_permutation_info());
  }
  const auto apply_dof_transformation
      = element->template dof_transformation_fn<T>(
          dolfinx::fem::doftransform::transpose);

  const auto push_forward
      = element->basix_element().template map_fn<
          mdspan_t<T, 2>, mdspan_t<const T, 2>, mdspan_t<const U, 2>,
          mdspan_t<const U, 2>>();

  std::span<const std::int32_t> offsets = particles.cell_offsets();
  const std::int32_t ncells = static_cast<std::int32_t>(offsets.size()) - 1;
  const std::span<T> g = field.data();
  TabulatedBatch<U> batch(*mesh, {std::cref(*element)}, offsets,
                          particles.x(), timer_name, tol, maxit,
                          {Derivatives::reference});
  CellPullBack<U>& pull = batch.pull_back();

  // Work arrays: a cell's coefficients, shape (space_dimension, bs),
  // and a particle's derivative in one reference direction on the
  // reference cell, shape (bs, reference_value_size), and in each
  // reference direction pushed forward to the cell, shape (tdim, bs,
  // basis_value_size). The value has the first two shapes too, on the
  // reference cell and on the cell.
  std::vector<T> cell_coefficients(space_dimension * bs);
  std::vector<T> reference_value_b(bs * reference_value_size);
  std::vector<T> value_b(tdim * bs * basis_value_size);
  std::vector<T> u_b(bs * basis_value_size);
  mdspan_t<T, 2> u_value(u_b.data(), bs, basis_value_size);
  const mdspan_t<const T, 2> reference_value(reference_value_b.data(), bs,
                                             reference_value_size);
  const std::span<T> u = value ? value->data() : std::span<T>();
  std::array<const U*, 3> dphi_c{};

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    timer_evaluate.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::int32_t q0 = offsets[c];
      const std::size_t cell_np = offsets[c + 1] - q0;
      if (cell_np == 0)
        continue;

      std::span<const std::int32_t> dofs = dofmap->cell_dofs(c);
      for (std::size_t i = 0; i < dofs.size(); ++i)
        for (std::size_t k = 0; k < bs_dof; ++k)
          cell_coefficients[i * bs_dof + k]
              = coefficients[dofs[i] * bs_dof + k];
      apply_dof_transformation(cell_coefficients, cell_info, c, 1);

      // The Jacobian is the cell's, if it is affine, and otherwise
      // that at each particle
      const std::span<const U> X_c = batch.X(c);
      pull.set_cell(c);
      if (pull.affine())
        pull.compute_jacobian_at(X_c.first(tdim));
      for (std::size_t k = 0; k < tdim; ++k)
        dphi_c[k] = batch.basis_derivative(c, k).data();
      const U* phi_c = batch.basis(c).data();

      for (std::size_t p = 0; p < cell_np; ++p)
      {
        if (!pull.affine())
          pull.compute_jacobian_at(X_c.subspan(p * tdim, tdim));
        const mdspan_t<const U, 2> K = pull.jacobian_inverse();

        // The value, as in impl::interpolate_at_particles
        if (value)
        {
          const U* phi = phi_c + p * space_dimension * reference_value_size;
          std::ranges::fill(reference_value_b, 0);
          for (std::size_t i = 0; i < space_dimension; ++i)
            for (std::size_t r = 0; r < reference_value_size; ++r)
              for (std::size_t b = 0; b < bs; ++b)
                reference_value_b[b * reference_value_size + r]
                    += cell_coefficients[i * bs + b]
                       * phi[i * reference_value_size + r];

          const T* values = reference_value_b.data();
          if (!identity_map)
          {
            push_forward(u_value, reference_value, pull.jacobian(),
                         pull.jacobian_determinant(), K);
            values = u_b.data();
          }
          T* u_p = u.data() + (q0 + p) * u_value_size;
          for (std::size_t b = 0; b < bs; ++b)
          {
            for (std::size_t j = 0; j < basis_value_size; ++j)
            {
              u_p[j * bs + components[b][0]]
                  = values[b * basis_value_size + j];
              u_p[j * bs + components[b][1]]
                  = values[b * basis_value_size + j];
            }
          }
          std::fill(u_p + value_size, u_p + u_value_size, T(0));
        }

        for (std::size_t k = 0; k < tdim; ++k)
        {
          const U* dphi
              = dphi_c[k] + p * space_dimension * reference_value_size;
          std::ranges::fill(reference_value_b, 0);
          for (std::size_t i = 0; i < space_dimension; ++i)
            for (std::size_t r = 0; r < reference_value_size; ++r)
              for (std::size_t b = 0; b < bs; ++b)
                reference_value_b[b * reference_value_size + r]
                    += cell_coefficients[i * bs + b]
                       * dphi[i * reference_value_size + r];

          T* value_k = value_b.data() + k * bs * basis_value_size;
          if (identity_map)
            std::ranges::copy(reference_value_b, value_k);
          else
          {
            mdspan_t<T, 2> value(value_k, bs, basis_value_size);
            push_forward(value, reference_value, pull.jacobian(),
                         pull.jacobian_determinant(), K);
          }
        }

        T* g_p = g.data() + (q0 + p) * field_value_size;
        for (std::size_t b = 0; b < bs; ++b)
        {
          for (std::size_t j = 0; j < basis_value_size; ++j)
          {
            for (std::size_t d = 0; d < gdim; ++d)
            {
              T dv = 0;
              for (std::size_t k = 0; k < tdim; ++k)
                dv += value_b[(k * bs + b) * basis_value_size + j] * K(k, d);
              g_p[(j * bs + components[b][0]) * gdim + d] = dv;
              g_p[(j * bs + components[b][1]) * gdim + d] = dv;
            }
          }
        }
      }
    }
    timer_evaluate.stop();

    c0 = c1;
  }
}
} // namespace impl

/// The gradient of a finite element function at the particles,
///
/// \f[
///    g_p = \nabla u(x_p), \quad p = 1,\ldots,n_p,
/// \f]
///
/// stored as the function's value has its components, each followed by
/// its derivative in each direction of the mesh's geometry: for a
/// value of shape s the datum has shape (s, gdim), row major.
///
/// The cells are visited as in transfer_to_particles(), with the first
/// derivatives of the basis tabulated in the reference coordinates.
/// The derivative in each reference direction is pushed forward as the
/// basis is, and the directions are then mapped by the inverse
/// Jacobian, which is the cell's on an affine cell and is computed at
/// each particle otherwise.
///
/// The function's space is as for transfer_to_particles(), except that
/// a basis that is not mapped from the reference cell by the identity,
/// such as Raviart-Thomas or Nedelec, is supported on affine cells
/// only: elsewhere its push-forward varies over the cell, and the
/// derivative of that is not accounted for.
///
/// The values of ghost DoFs are read, so the function must have been
/// scattered forward.
///
/// @tparam T The function scalar type, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param field Field data into which to store the gradient, of value
/// size the function's times the geometric dimension
/// @param f The finite element function
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @throws std::runtime_error if the space is mixed, the field's value
/// size is not the gradient's, the basis is not mapped by the identity
/// and the cells are not affine, or the pull-back of a particle does
/// not converge
template <std::floating_point T, std::floating_point U = T>
void transfer_gradient_to_particles(
  const Particles<U>& particles, Field<T>& field,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::gradient_at_particles<T, U>(particles, nullptr, field, f, tol, maxit);
}

/// The value and the gradient of a finite element function at the
/// particles, as transfer_to_particles() and
/// transfer_gradient_to_particles() give them, with the particles
/// pulled back and the basis tabulated once for both.
///
/// @tparam T The function scalar type, and the fields' value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param value Field data into which to store the value, as for
/// transfer_to_particles()
/// @param gradient Field data into which to store the gradient, as for
/// transfer_gradient_to_particles()
/// @param f The finite element function
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @throws std::runtime_error as transfer_gradient_to_particles(), or
/// if the value field's value size is less than the function's
template <std::floating_point T, std::floating_point U = T>
void transfer_value_and_gradient_to_particles(
  const Particles<U>& particles, Field<T>& value, Field<T>& gradient,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::gradient_at_particles<T, U>(particles, &value, gradient, f, tol,
                                    maxit);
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

/// Throw unless a particle field has one component for each block of
/// an element
///
/// @param element The element
/// @param field The particle field
template <std::floating_point T, std::floating_point U>
void check_field_value_size(const dolfinx::fem::FiniteElement<U>& element,
                            const Field<T>& field)
{
  const int block_size = element.block_size();
  if (field.value_size() != static_cast<std::size_t>(block_size))
  {
    throw std::runtime_error(
        "Particle field \"" + field.name + "\" has value size "
        + std::to_string(field.value_size())
        + ", which does not match the function space's value size "
        + std::to_string(block_size) + ".");
  }
}

/// Throw unless cell-local l_2 projection of the particle field onto the
/// space is well defined. The projection solves one small problem per
/// cell, so it needs:
///  - a scalar-valued basis mapped by the identity (see
///    check_scalar_basis);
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

  check_field_value_size(*element, field);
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

  dolfinx::common::Timer timer(timer_name);
  SectionTimer timer_solve(timer_name + " assemble and solve");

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
  const std::span<const T> values = field.data();
  TabulatedBatch<U> batch(*mesh, *element, pax.cell_offsets(), pax.x(),
                          timer_name);

  // One cell's problem
  std::vector<double> A_b(space_dimension * space_dimension);
  std::vector<double> b_b(space_dimension * block_size);
  const mdspan_t<double, 2> A(A_b.data(), space_dimension, space_dimension);
  const mdspan_t<double, 2> b(b_b.data(), space_dimension, block_size);

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    // Assemble and solve each cell's problem, and set its DoFs
    timer_solve.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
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
