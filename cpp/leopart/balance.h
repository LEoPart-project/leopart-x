// Copyright (c) 2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/generation.h>
#include <leopart/transfer/interpolate.h>
#include <leopart/common/utils.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace leopart::balance
{
/// A property of the particles, by its handle, and the function whose
/// value a new particle's datum of that property is
template <std::floating_point T>
using PropertyFunction
  = std::pair<std::int32_t, std::shared_ptr<const dolfinx::fem::Function<T>>>;

/// Bound the number of particles in each owned cell of the mesh, by
/// adding particles to the cells that hold too few and deleting them
/// from the cells that hold too many.
///
/// A cell holding fewer than \p np_min particles is made up to
/// \p np_min with particles at random positions, as an unseeded
/// generation::mesh_fill gives them. Each new particle's datum of a
/// property listed in \p functions is the property's function at the
/// particle, as transfer::transfer_to_particles gives it, and its data
/// of the other properties are zero.
///
/// A cell holding more than \p np_max particles is cut down to
/// \p np_max by deleting particles evenly spaced through the cell's
/// range of indices, so the choice depends on no random state and
/// favours neither end of the range. A deleted particle's data are
/// discarded.
///
/// The particles are sorted once, and not at all on a process on which
/// every cell is within the bounds. Collective over particles.comm(),
/// to assign the new particles' global IDs.
///
/// @note The particles are assumed to be in the cells of \p mesh that
/// contain them: relocate them first. The functions are assumed to be
/// on \p mesh.
///
/// @tparam T The geometry type of the mesh and of the particles'
/// positions, and the value type of the functions and of their properties
/// @param particles The particles
/// @param mesh The mesh
/// @param np_min Least number of particles in a cell
/// @param np_max Greatest number of particles in a cell, at least
/// \p np_min
/// @param functions The properties to give values, each at most once
/// @param key The index of a cell that selects its sequence of points,
/// as generation::mesh_fill takes it
/// @param tol Tolerance of the Newton solver used in non-affine
/// pull-backs (see utils::newton_tol())
/// @param maxit Maximum Newton iterations used in non-affine pull-backs
/// @return The numbers of particles deleted and added on this process
/// @throws std::runtime_error as generation::mesh_fill and
/// transfer::transfer_to_particles do, on every process if on any, with
/// the particles unchanged
/// @throws std::invalid_argument if a property's value type is not T, or
/// as Particles::add_particles does
/// @note Changes particle indices (see Particles).
template <std::floating_point T>
std::array<std::int32_t, 2> particles_per_cell(
  Particles<T>& particles, const dolfinx::mesh::Mesh<T>& mesh,
  const std::int32_t np_min, const std::int32_t np_max,
  std::span<const PropertyFunction<T>> functions = {},
  const generation::CellKey key = generation::CellKey::original_index,
  const double tol = leopart::utils::newton_tol<T>(), const int maxit = 15)
{
  dolfinx::common::Timer timer("leopart::balance::particles_per_cell");

  const std::int32_t num_cells
    = mesh.topology()->index_map(mesh.topology()->dim())->size_local();
  std::span<const std::int32_t> offsets = particles.cell_offsets();
  const std::int32_t num_cells_held = particles.num_cells();

  // The cells to fill with the number of particles each lacks, the new
  // particles' offsets by cell, as Particles holds them, and the
  // particles to delete
  std::vector<std::int32_t> fill_cells, fill_np, pidxs_delete;
  std::vector<std::int32_t> new_offsets(num_cells + 1, 0);
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    const std::int32_t np
      = c < num_cells_held ? offsets[c + 1] - offsets[c] : 0;
    new_offsets[c + 1] = new_offsets[c];
    if (np < np_min)
    {
      fill_cells.push_back(c);
      fill_np.push_back(np_min - np);
      new_offsets[c + 1] += np_min - np;
    }
    else if (np > np_max)
    {
      // The middle of each of num_delete equal parts of the range
      const std::int64_t num_delete = np - np_max;
      for (std::int64_t k = 0; k < num_delete; ++k)
      {
        pidxs_delete.push_back(
          offsets[c]
          + static_cast<std::int32_t>((2 * k + 1) * np / (2 * num_delete)));
      }
    }
  }

  // The new particles, in order of cell. Their positions have gdim
  // components, whereas the particles may store more, which
  // Property::gather pads with zeros.
  //
  // Generating the particles and interpolating at them may fail on
  // some processes only, so the processes agree whether any failed
  // before the collective change to the particles, which is then made
  // on none of them.
  std::vector<std::int32_t> new_cells;
  Property<T> x_new("x", particles.x().value_shape(), 0);
  std::vector<Property<T>> new_values;
  new_values.reserve(functions.size());
  std::vector<typename Particles<T>::InitialValues> initial;
  int failed = 0;
  std::string error;
  try
  {
    auto [x_fill, cells] = leopart::generation::mesh_fill(
      mesh, fill_np, fill_cells, std::nullopt, key);
    new_cells = std::move(cells);
    {
      std::vector<std::int32_t> rows(new_cells.size());
      std::iota(rows.begin(), rows.end(), 0);
      x_new.gather(rows, x_fill, mesh.geometry().dim());
    }

    // Each function at the new particles
    for (const auto& [handle, f] : functions)
    {
      const Property<T>& property = particles.template property<T>(handle);
      Property<T>& values = new_values.emplace_back(
        property.name, property.value_shape(), new_cells.size());
      leopart::transfer::impl::interpolate_at_particles<false, T, T>(
        new_offsets, x_new, values, f, T(0), T(1), tol, maxit);
      initial.emplace_back(handle, std::span<const T>(values.data()));
    }
  }
  catch (const std::runtime_error& e)
  {
    failed = 1;
    error = e.what();
  }
  const bool failed_here = failed;
  MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                particles.comm());
  if (failed)
  {
    throw std::runtime_error(
      failed_here ? error
                  : "Balancing particles failed on another process");
  }
  const std::size_t num_new = new_cells.size();

  particles.delete_and_add_particles(pidxs_delete, x_new.data(), new_cells,
                                     initial);
  return {static_cast<std::int32_t>(pidxs_delete.size()),
          static_cast<std::int32_t>(num_new)};
}

/// The cells that hold fewer particles than their DoFs of a function's
/// space, in which the cell-local l_2 projection of a particle property
/// onto the space (transfer::transfer_to_function) is not determined.
///
/// @tparam T The function scalar type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param f The finite element function
/// @param pax The particles
/// @return The owned cells with too few particles, in increasing order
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
} // namespace leopart::balance
