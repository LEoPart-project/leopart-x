// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once
#include <leopart/forms/kernel.h>
#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/transfer/pull_back.h>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace leopart::forms
{
/// Set a particle property to an expression that is given at a point,
///
/// \f[
///    u_p = e(p), \quad p = 1, \ldots, n_p,
/// \f]
///
/// where \f(e\f) is as the integrand of particle_form() for a linear form
/// with a test function of the expression's shape that is constant on a
/// cell: the integrand's tensor at a particle is then the expression, its
/// components row major.
///
/// With functions of the mesh among the coefficients, the particles are
/// visited a batch of cells at a time and pulled back once for all the
/// functions, and otherwise they are not pulled back. The particles of
/// ghost cells are included, as in transfer::transfer_to_particles(), and
/// the values of ghost DoFs are read.
///
/// The property may be one that the expression reads, and may be the
/// particles' positions: everything that the expression reads at a
/// particle is read before the particle's datum is written, and no
/// particle's value depends on another's datum.
///
/// @tparam T The scalar type of the expression and of the property
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param mesh The mesh of the expression
/// @param pax The particles, sorted by cell
/// @param integrand The expression at a point
/// @param coefficients As for particle_form()
/// @param constants The constants that the expression reads
/// @param value_size The number of components of the expression
/// @param property The property, with as many components and a value for each
/// particle
/// @param timer_name The time is registered under this name, and that
/// spent pulling particles back, tabulating bases and evaluating
/// functions under the name followed by " pull back", " tabulate" and
/// " evaluate"
/// @throws std::runtime_error if the property's value size is not the
/// expression's, the property does not have a value for each particle, a
/// coefficient does not qualify (see particle_form()), or the pull-back
/// of a particle does not converge
template <std::floating_point T, std::floating_point U = T>
void evaluate_expression(
    const dolfinx::mesh::Mesh<U>& mesh, const Particles<U>& pax,
    integrand_fn<T, U> integrand,
    const std::vector<Coefficient<T, U>>& coefficients,
    std::span<const T> constants, std::size_t value_size, Property<T>& property,
    const std::string& timer_name = "leopart::forms::evaluate_expression")
{
  dolfinx::common::Timer timer(timer_name);
  if (property.value_size() != value_size)
  {
    throw std::runtime_error(
        "Particle property \"" + property.name + "\" has value size "
        + std::to_string(property.value_size()) + ", and the expression has "
        + std::to_string(value_size) + ".");
  }
  const std::size_t num_particles = pax.num_particles();
  if (property.size() != num_particles)
  {
    throw std::runtime_error(
        "Particle property \"" + property.name + "\" has "
        + std::to_string(property.size()) + " values, and the expression has "
        + std::to_string(num_particles) + " particles.");
  }

  impl::Bases<U> bases;
  impl::Integrand<T, U> point(mesh, pax, integrand, coefficients, value_size,
                              bases, timer_name);
  const std::span<T> u = property.data();
  const auto evaluate = [&](std::int32_t c0, std::int32_t c1)
  {
    for (std::int32_t p = point.begin(c0); p < point.begin(c1); ++p)
    {
      point.evaluate(p, constants.data());
      std::ranges::copy(point.G, u.begin() + p * value_size);
    }
  };

  const std::int32_t ncells = point.num_indexed_cells;
  if (!point.has_functions())
  {
    evaluate(0, ncells);
    return;
  }

  transfer::TabulatedBatch<U> batch(mesh, bases.elements, point.offsets,
                                    pax.x(), timer_name, bases.derivatives);
  for (std::int32_t c0 = 0; c0 < ncells;)
  {
    const std::int32_t c1 = batch.load(c0, ncells);
    point.load(batch, c0, c1);
    evaluate(c0, c1);
    c0 = c1;
  }
}
} // namespace leopart::forms
