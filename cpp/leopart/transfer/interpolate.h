// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/transfer/evaluate.h>
#include <leopart/transfer/pull_back.h>
#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>

#include <algorithm>
#include <array>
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

namespace impl
{
/// The loop of transfer_to_particles() and accumulate_to_particles():
/// with \p combine, each particle's datum becomes \p property_scale times
/// itself plus \p f_scale times the function's value, and without, the
/// function's value. With \p property_scale zero the datum is not read.
/// \p combine is a template parameter because storing by way of the
/// combining loop, with scales zero and one, is measurably slower than
/// assigning.
///
/// The particles are given as Particles holds them, and need not be in
/// one: the particles of cell c are [offsets[c], offsets[c + 1]) of the
/// positions \p x and of \p property.
template <bool combine, std::floating_point T, std::floating_point U>
void interpolate_at_particles(
  std::span<const std::int32_t> offsets, const Property<U>& x,
  Property<T>& property,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const T property_scale, const T f_scale, const double tol, const int maxit)
{
  const std::string timer_name = "leopart::transfer::transfer_to_particles";
  dolfinx::common::Timer timer(timer_name);
  utils::SectionTimer timer_evaluate(timer_name + " evaluate");

  FunctionEvaluator<T, U> function(f, false);
  const std::size_t value_size = function.value_size();
  const std::size_t property_value_size = property.value_size();
  if (property_value_size < value_size)
  {
    throw std::runtime_error(
        "Particle property \"" + property.name + "\" has value size "
        + std::to_string(property_value_size)
        + ", which is less than the function's value size "
        + std::to_string(value_size) + ".");
  }
  const std::size_t bs = function.block_size();
  const std::size_t basis_value_size = function.basis_value_size();
  const std::vector<std::array<std::size_t, 2>>& components
      = function.components();

  const std::int32_t ncells = static_cast<std::int32_t>(offsets.size()) - 1;
  const std::span<T> u = property.data();
  [[maybe_unused]] const bool keep = property_scale != 0;
  TabulatedBatch<U> batch(*f->function_space()->mesh(),
                          *f->function_space()->element(), offsets, x,
                          timer_name, tol, maxit);
  const CellPullBack<U>& pull = batch.pull_back();

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    timer_evaluate.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      if (offsets[c] == offsets[c + 1])
        continue;
      function.set_cell(batch, c);
      T* u_c = u.data() + offsets[c] * property_value_size;
      const auto visit = [&](std::size_t p)
      {
        T* u_p = u_c + p * property_value_size;
        if constexpr (combine)
        {
          const T* values = function.value(p, pull);
          // A datum that is not kept is not read
          if (keep)
          {
            for (std::size_t i = 0; i < property_value_size; ++i)
              u_p[i] *= property_scale;
          }
          else
            std::fill_n(u_p, property_value_size, T(0));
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
          function.value(p, pull, u_p);
          std::fill(u_p + value_size, u_p + property_value_size, T(0));
        }
      };
      for_each_particle(batch, c, function.needs_jacobian(), visit);
    }
    timer_evaluate.stop();

    c0 = c1;
  }
}
} // namespace impl

/// Transfer information from the FE \p property to the particles by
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
/// The property may have more components than the function has, as the
/// velocity of particles with three position components in a 2D mesh
/// has: the function's value is written to the first of them, and the
/// rest are set to zero.
///
/// @tparam T The function scalar type, and the property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param property Property data into which to store the interpolation
/// @param f The finite element function to be interpolated
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @throws std::runtime_error if the space is mixed, the property's value
/// size is less than the function's, or the pull-back of a particle
/// does not converge
template <std::floating_point T, std::floating_point U = T>
void transfer_to_particles(
  const Particles<U>& particles, Property<T>& property,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::interpolate_at_particles<false, T, U>(
    particles.cell_offsets(), particles.x(), property, f, T(0), T(1), tol,
    maxit);
}

/// As transfer_to_particles(), combining the function's value with the
/// property's in the same pass over the particles:
///
/// \f[
///    u_p \leftarrow a u_p + b u(x_p), \quad p = 1,\ldots,n_p
/// \f]
///
/// so that a sum of scaled functions needs no property or array for each.
/// With \p property_scale zero the property is not read, and may hold
/// anything. Components of the property past the function's are scaled by
/// \p property_scale. The time is recorded under transfer_to_particles()'s
/// timers.
///
/// @param particles Particles collection
/// @param property Property data to combine the interpolation with
/// @param property_scale The scale a of the property's values
/// @param f_scale The scale b of the function's values
/// @param f The finite element function to be interpolated
/// @param tol As for transfer_to_particles()
/// @param maxit As for transfer_to_particles()
/// @throws std::runtime_error As transfer_to_particles()
template <std::floating_point T, std::floating_point U = T>
void accumulate_to_particles(
  const Particles<U>& particles, Property<T>& property, const T property_scale,
  const T f_scale,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::interpolate_at_particles<true, T, U>(
    particles.cell_offsets(), particles.x(), property, f, property_scale,
    f_scale, tol, maxit);
}

namespace impl
{
/// The loop of transfer_gradient_to_particles() and
/// transfer_value_and_gradient_to_particles(): the gradient of the
/// function at the particles, and with \p value its value there too,
/// from the one pull-back and tabulation.
template <std::floating_point T, std::floating_point U>
void gradient_at_particles(
  const Particles<U>& particles, Property<T>* value, Property<T>& property,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol, const int maxit)
{
  const std::string timer_name
      = "leopart::transfer::transfer_gradient_to_particles";
  dolfinx::common::Timer timer(timer_name);
  utils::SectionTimer timer_evaluate(timer_name + " evaluate");

  FunctionEvaluator<T, U> function(f, true);
  std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh
      = f->function_space()->mesh();
  const std::size_t gdim = mesh->geometry().dim();
  const std::size_t value_size = function.value_size();
  const std::size_t property_value_size = property.value_size();
  if (property_value_size != value_size * gdim)
  {
    throw std::runtime_error(
        "Particle property \"" + property.name + "\" has value size "
        + std::to_string(property_value_size)
        + ", and the function's gradient has "
        + std::to_string(value_size * gdim) + ".");
  }
  const std::size_t u_value_size = value ? value->value_size() : 0;
  if (value and u_value_size < value_size)
  {
    throw std::runtime_error(
        "Particle property \"" + value->name + "\" has value size "
        + std::to_string(u_value_size)
        + ", which is less than the function's value size "
        + std::to_string(value_size) + ".");
  }

  std::span<const std::int32_t> offsets = particles.cell_offsets();
  const std::int32_t ncells = static_cast<std::int32_t>(offsets.size()) - 1;
  const std::span<T> g = property.data();
  const std::span<T> u = value ? value->data() : std::span<T>();
  TabulatedBatch<U> batch(*mesh, {std::cref(*f->function_space()->element())},
                          offsets, particles.x(), timer_name, tol, maxit,
                          {Derivatives::reference});
  const CellPullBack<U>& pull = batch.pull_back();

  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);

    timer_evaluate.resume();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      const std::size_t q0 = offsets[c];
      if (offsets[c] == offsets[c + 1])
        continue;
      function.set_cell(batch, c);
      const auto visit = [&](std::size_t p)
      {
        if (value)
        {
          T* u_p = u.data() + (q0 + p) * u_value_size;
          function.value(p, pull, u_p);
          std::fill(u_p + value_size, u_p + u_value_size, T(0));
        }
        function.gradient(p, pull, g.data() + (q0 + p) * property_value_size);
      };
      for_each_particle(batch, c, true, visit);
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
/// @tparam T The function scalar type, and the property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param property Property data into which to store the gradient, of value
/// size the function's times the geometric dimension
/// @param f The finite element function
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @throws std::runtime_error if the space is mixed, the property's value
/// size is not the gradient's, the basis is not mapped by the identity
/// and the cells are not affine, or the pull-back of a particle does
/// not converge
template <std::floating_point T, std::floating_point U = T>
void transfer_gradient_to_particles(
  const Particles<U>& particles, Property<T>& property,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::gradient_at_particles<T, U>(particles, nullptr, property, f, tol,
                                    maxit);
}

/// The value and the gradient of a finite element function at the
/// particles, as transfer_to_particles() and
/// transfer_gradient_to_particles() give them, with the particles
/// pulled back and the basis tabulated once for both.
///
/// @tparam T The function scalar type, and the properties' value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param particles Particles collection
/// @param value Property data into which to store the value, as for
/// transfer_to_particles()
/// @param gradient Property data into which to store the gradient, as for
/// transfer_gradient_to_particles()
/// @param f The finite element function
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @throws std::runtime_error as transfer_gradient_to_particles(), or
/// if the value property's value size is less than the function's
template <std::floating_point T, std::floating_point U = T>
void transfer_value_and_gradient_to_particles(
  const Particles<U>& particles, Property<T>& value, Property<T>& gradient,
  std::shared_ptr<const dolfinx::fem::Function<T, std::type_identity_t<U>>> f,
  const double tol = leopart::utils::newton_tol<U>(), const int maxit = 15)
{
  impl::gradient_at_particles<T, U>(particles, &value, gradient, f, tol,
                                    maxit);
}
} // namespace leopart::transfer
