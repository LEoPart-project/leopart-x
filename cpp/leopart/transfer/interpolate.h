// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/transfer/pull_back.h>
#include <leopart/Field.h>
#include <leopart/Particles.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace leopart::transfer
{
namespace md = dolfinx::md;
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
  utils::SectionTimer timer_evaluate(timer_name + " evaluate");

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
  utils::SectionTimer timer_evaluate(timer_name + " evaluate");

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
} // namespace leopart::transfer
