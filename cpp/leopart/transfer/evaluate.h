// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/common/utils.h>
#include <leopart/transfer/pull_back.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace leopart::transfer
{
using leopart::utils::mdspan_t;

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

} // namespace impl

/// A finite element function, and its gradient if it is asked for, at
/// the particles of a TabulatedBatch that tabulates its element.
///
/// set_cell() is called for a cell of the loaded batch that has
/// particles. value() and gradient() are then those at one of the
/// cell's particles. Where needs_jacobian(), they read the Jacobian of
/// the batch's pull-back, which for_each_particle() sets,
/// so that functions evaluated at the same particle share it.
///
/// A basis that is not mapped from the reference cell by the identity
/// is pushed forward, and the orientation of each cell's DoFs is
/// accounted for. The values of ghost DoFs are read.
///
/// @tparam T The function's scalar type
/// @tparam U The geometry type of the mesh
template <std::floating_point T, std::floating_point U>
class FunctionEvaluator
{
public:
  /// @param f The function
  /// @param gradient Whether gradient() is called. The batch then
  /// tabulates the derivatives of the function's element.
  /// @param e The function's element, by its place among those that the
  /// batch tabulates
  /// @throws std::runtime_error if the space is mixed, or if the
  /// gradient is asked for of a basis that is not mapped by the identity
  /// and the cells are not affine
  FunctionEvaluator(
      std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>>
          f,
      bool gradient, std::size_t e = 0)
      : _f(f), _gradient(gradient), _e(e)
  {
    std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V
        = f->function_space();
    std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh = V->mesh();
    std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
        = V->element();
    assert(element);
    if (element->is_mixed())
    {
      throw std::runtime_error(
          gradient ? "The gradient of a function of a mixed space is not "
                     "supported. Take that of each subfunction instead."
                   : "Interpolation from mixed spaces is not supported. "
                     "Interpolate from each subspace instead.");
    }
    _identity_map = element->map_type() == basix::maps::type::identity;
    if (gradient and !_identity_map
        and !mesh->geometry().cmaps().front().is_affine())
    {
      throw std::runtime_error(
          "The gradient of a function whose basis is not mapped from the "
          "reference cell by the identity is supported on affine cells "
          "only.");
    }

    // The basis of a blocked space is scalar. Its values at a point
    // have shape (space_dimension, reference_value_size) on the
    // reference cell and (space_dimension, basis_value_size) on the
    // cell.
    _tdim = mesh->topology()->dim();
    _gdim = mesh->geometry().dim();
    _bs = element->block_size();
    _value_size = element->value_size();
    _space_dimension = element->space_dimension() / _bs;
    _reference_value_size = element->reference_value_size();
    _basis_value_size = (_bs == 1) ? _value_size : 1;
    _components = impl::block_components(*element);
    _dofmap = V->dofmap();
    _coefficients = f->x()->array();

    // Each cell orders and orients its DoFs. Where that is not in the
    // DoF map, the transformation T applies to the basis: u = c . (T
    // phi), which is (T^t c) . phi, so it is applied transposed to the
    // cell's coefficients, once, in place of to the basis at every
    // particle.
    if (element->needs_dof_transformations())
    {
      mesh->topology_mutable()->create_entity_permutations();
      _cell_info = std::span(mesh->topology()->get_cell_permutation_info());
    }
    _apply_dof_transformation = element->template dof_transformation_fn<T>(
        dolfinx::fem::doftransform::transpose);
    _push_forward
        = element->basix_element()
              .template map_fn<mdspan_t<T, 2>, mdspan_t<const T, 2>,
                               mdspan_t<const U, 2>, mdspan_t<const U, 2>>();

    _cell_coefficients.resize(_space_dimension * _bs);
    _reference_value.resize(_bs * _reference_value_size);
    _value.resize(_bs * _basis_value_size);
    if (gradient)
      _derivatives.resize(_tdim * _bs * _basis_value_size);
  }

  /// The number of components of the function's value
  std::size_t value_size() const { return _value_size; }

  /// The number of blocks of the function's space
  std::size_t block_size() const { return _bs; }

  /// The number of components of a value that each block holds, before
  /// they are placed by components()
  std::size_t basis_value_size() const { return _basis_value_size; }

  /// The components of a value that each block holds (see
  /// impl::block_components)
  const std::vector<std::array<std::size_t, 2>>& components() const
  {
    return _components;
  }

  /// Whether value() and gradient() read the Jacobian
  bool needs_jacobian() const { return _gradient or !_identity_map; }

  /// Set the cell that value() and gradient() refer to
  /// @param batch The batch that holds the cell
  /// @param c The cell, which has particles
  void set_cell(const TabulatedBatch<U>& batch, std::int32_t c)
  {
    // The coefficients are gathered by the DoF map's block size, which
    // is the element's, or one in a subspace, whose DoF map lists every
    // component's DoF: either way in the order (basis function, block)
    std::span<const std::int32_t> dofs = _dofmap->cell_dofs(c);
    const std::size_t bs_dof = _dofmap->bs();
    for (std::size_t i = 0; i < dofs.size(); ++i)
      for (std::size_t k = 0; k < bs_dof; ++k)
        _cell_coefficients[i * bs_dof + k]
            = _coefficients[dofs[i] * bs_dof + k];
    _apply_dof_transformation(_cell_coefficients, _cell_info, c, 1);

    _phi = batch.basis(c, _e).data();
    if (_gradient)
    {
      for (std::size_t k = 0; k < _tdim; ++k)
        _dphi[k] = batch.basis_derivative(c, k, _e).data();
    }
  }

  /// The function's value at a particle, shape (block_size(),
  /// basis_value_size()), until the next call
  /// @param p The particle, by its place in the cell
  /// @param pull The pull-back, with the Jacobian at the particle if
  /// needs_jacobian()
  const T* value(std::size_t p, const CellPullBack<U>& pull)
  {
    contract(_phi, p, _reference_value.data());
    if (_identity_map)
      return _reference_value.data();
    push_forward(_value.data(), pull);
    return _value.data();
  }

  /// Copy the function's value at a particle to an array of its
  /// components
  /// @param p As for value()
  /// @param pull As for value()
  /// @param u The value, size value_size()
  void value(std::size_t p, const CellPullBack<U>& pull, T* u)
  {
    const T* values = value(p, pull);
    for (std::size_t k = 0; k < _bs; ++k)
    {
      for (std::size_t j = 0; j < _basis_value_size; ++j)
      {
        u[j * _bs + _components[k][0]] = values[k * _basis_value_size + j];
        u[j * _bs + _components[k][1]] = values[k * _basis_value_size + j];
      }
    }
  }

  /// The function's gradient at a particle: each component of the value
  /// followed by its derivative in each direction of the mesh's geometry
  /// @param p As for value()
  /// @param pull As for value()
  /// @param g The gradient, size value_size() times the geometric
  /// dimension
  void gradient(std::size_t p, const CellPullBack<U>& pull, T* g)
  {
    // The derivative in each reference direction is pushed forward as
    // the value is, and the directions are then mapped by K
    for (std::size_t k = 0; k < _tdim; ++k)
    {
      T* derivative = _derivatives.data() + k * _bs * _basis_value_size;
      if (_identity_map)
        contract(_dphi[k], p, derivative);
      else
      {
        contract(_dphi[k], p, _reference_value.data());
        push_forward(derivative, pull);
      }
    }

    // Local copies, which writing to g does not change
    const std::size_t tdim = _tdim, gdim = _gdim, bs = _bs;
    const std::size_t basis_value_size = _basis_value_size;
    const T* derivatives = _derivatives.data();
    const mdspan_t<const U, 2> K = pull.jacobian_inverse();
    for (std::size_t b = 0; b < bs; ++b)
    {
      const auto [k0, k1] = _components[b];
      for (std::size_t j = 0; j < basis_value_size; ++j)
      {
        for (std::size_t d = 0; d < gdim; ++d)
        {
          T dv = 0;
          for (std::size_t k = 0; k < tdim; ++k)
            dv += derivatives[(k * bs + b) * basis_value_size + j] * K(k, d);
          g[(j * bs + k0) * gdim + d] = dv;
          g[(j * bs + k1) * gdim + d] = dv;
        }
      }
    }
  }

private:
  // Set an array of shape (bs, reference_value_size) to the cell's
  // coefficients contracted with the basis, or with one of its
  // derivatives, at a particle
  void contract(const U* phi_c, std::size_t p, T* value) const
  {
    const std::size_t space_dimension = _space_dimension;
    const std::size_t reference_value_size = _reference_value_size;
    const std::size_t bs = _bs;
    const U* phi = phi_c + p * space_dimension * reference_value_size;
    const T* coefficients = _cell_coefficients.data();
    std::fill_n(value, bs * reference_value_size, T(0));
    for (std::size_t i = 0; i < space_dimension; ++i)
      for (std::size_t r = 0; r < reference_value_size; ++r)
        for (std::size_t k = 0; k < bs; ++k)
          value[k * reference_value_size + r]
              += coefficients[i * bs + k] * phi[i * reference_value_size + r];
  }

  // Map _reference_value to the cell
  void push_forward(T* value_b, const CellPullBack<U>& pull) const
  {
    mdspan_t<T, 2> value(value_b, _bs, _basis_value_size);
    _push_forward(
        value,
        mdspan_t<const T, 2>(_reference_value.data(), _bs,
                             _reference_value_size),
        pull.jacobian(), pull.jacobian_determinant(), pull.jacobian_inverse());
  }

  std::shared_ptr<const dolfinx::fem::Function<T, U>> _f;
  bool _gradient, _identity_map;
  std::size_t _e;
  std::size_t _tdim, _gdim, _bs, _value_size, _space_dimension,
      _reference_value_size, _basis_value_size;
  std::vector<std::array<std::size_t, 2>> _components;
  std::shared_ptr<const dolfinx::fem::DofMap> _dofmap;
  std::span<const T> _coefficients;
  std::span<const std::uint32_t> _cell_info;
  std::function<void(std::span<T>, std::span<const std::uint32_t>,
                     std::int32_t, int)>
      _apply_dof_transformation;
  std::function<void(mdspan_t<T, 2>&, const mdspan_t<const T, 2>&,
                     const mdspan_t<const U, 2>&, U,
                     const mdspan_t<const U, 2>&)>
      _push_forward;

  // The cell: its coefficients, shape (space_dimension, bs), and the
  // basis and its derivatives at its particles
  std::vector<T> _cell_coefficients;
  const U* _phi = nullptr;
  std::array<const U*, 3> _dphi{};

  // A particle's value on the reference cell, shape (bs,
  // reference_value_size), and on the cell, shape (bs,
  // basis_value_size), and its derivative in each reference direction
  // pushed forward to the cell, shape (tdim, bs, basis_value_size)
  std::vector<T> _reference_value, _value, _derivatives;
};

/// Visit the particles of a cell of a loaded batch, with the Jacobian of
/// the batch's pull-back set at each if it is needed: that of the cell,
/// if it is affine, and otherwise that at the particle.
/// @param batch The batch
/// @param c The cell, which has particles
/// @param jacobian Whether the Jacobian is needed
/// @param visit Called with each particle, by its place in the cell
template <std::floating_point U, typename Visit>
void for_each_particle(TabulatedBatch<U>& batch, std::int32_t c, bool jacobian,
                       Visit&& visit)
{
  CellPullBack<U>& pull = batch.pull_back();
  const std::size_t cell_np = batch.begin(c + 1) - batch.begin(c);
  if (!jacobian)
  {
    for (std::size_t p = 0; p < cell_np; ++p)
      visit(p);
    return;
  }

  const std::span<const U> X = batch.X(c);
  const std::size_t tdim = X.size() / cell_np;
  pull.set_cell(c);
  if (pull.affine())
    pull.compute_jacobian_at(X.first(tdim));
  for (std::size_t p = 0; p < cell_np; ++p)
  {
    if (!pull.affine())
      pull.compute_jacobian_at(X.subspan(p * tdim, tdim));
    visit(p);
  }
}
} // namespace leopart::transfer
