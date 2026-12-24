// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Particles.h>
#include <leopart/Property.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <dolfinx/io/HDF5Interface.h>
#include <mpi.h>

namespace leopart::io
{

/// Whether files of particles on \p comm are accessed with MPI-IO:
/// whenever there is more than one process
inline bool use_mpi_io(MPI_Comm comm)
{
  int size = 0;
  MPI_Comm_size(comm, &size);
  return size > 1;
}

/// Open an HDF5 file for particles on \p comm. Collective.
///
/// @param comm Communicator of the particles to be written
/// @param filename The file
/// @param mode "w" to create or replace the file, "a" to add to it and
/// "r" to read it
/// @return The file's handle, to be closed with close_file()
inline hid_t open_file(MPI_Comm comm, const std::filesystem::path& filename,
                       const std::string& mode)
{
  return dolfinx::io::hdf5::open_file(comm, filename, mode, use_mpi_io(comm));
}

/// Close a file opened with open_file(). Collective.
inline void close_file(hid_t file) { dolfinx::io::hdf5::close_file(file); }

/// Write the particles of every process to one group of an HDF5 file,
/// and flush the file. The group holds the datasets
///
/// - `x`, the positions, shape `(num_global, x().value_size())`, of
///   type T,
/// - `global_ids`, shape `(num_global, 1)`, int64, and
/// - `properties/<name>` for each property given, shape
///   `(num_global, value_size)`, of the property's value type, except that
///   an int8 property is written as int32,
///
/// with a row per particle and the same particle in the same row of
/// each. The rows are the particles of process 0 in their order, then
/// those of process 1, and so on.
///
/// Collective over the particles' communicator, whose processes are
/// those of the communicator the file was opened with.
///
/// @param file Handle from open_file(), opened to write or add
/// @param group Name of the group, such as "/Step0", which is created
/// @param ptcls The particles
/// @param properties Handles of the properties to write
/// @return The number of particles written, over all processes
/// @throws std::out_of_range if a handle is not that of a property
template <std::floating_point T>
std::int64_t write_particles(hid_t file, const std::string& group,
                             const Particles<T>& ptcls,
                             std::span<const std::int32_t> properties)
{
  MPI_Comm comm = ptcls.comm();
  const bool mpi_io = use_mpi_io(comm);
  int rank = 0;
  MPI_Comm_rank(comm, &rank);

  // This process writes rows [offset, offset + num_local)
  const std::int64_t num_local = ptcls.num_particles();
  std::int64_t offset = 0;
  MPI_Exscan(&num_local, &offset, 1, MPI_INT64_T, MPI_SUM, comm);
  if (rank == 0)
    offset = 0;
  std::int64_t num_global = 0;
  MPI_Allreduce(&num_local, &num_global, 1, MPI_INT64_T, MPI_SUM, comm);
  const std::array<std::int64_t, 2> range{offset, offset + num_local};

  auto write = [&]<class U>(const std::string& name, std::span<const U> data,
                            std::size_t value_size)
  {
    dolfinx::io::hdf5::write_dataset(
      file, group + "/" + name, data.data(), range,
      {num_global, static_cast<std::int64_t>(value_size)}, mpi_io, false);
  };

  write("x", ptcls.x().data(), ptcls.x().value_size());
  write("global_ids", ptcls.global_ids(), 1);
  for (std::int32_t handle : properties)
  {
    std::visit(
      [&write]<class U>(const Property<U>& f)
      {
        const std::string name = "properties/" + f.name;
        if constexpr (std::same_as<U, std::int8_t>)
        {
          // DOLFINx's HDF5 interface has no int8
          const std::vector<std::int32_t> wide(f.data().begin(),
                                               f.data().end());
          write(name, std::span<const std::int32_t>(wide), f.value_size());
        }
        else
          write(name, f.data(), f.value_size());
      },
      ptcls.any_property(handle));
  }

  dolfinx::io::hdf5::flush_file(file);
  return num_global;
}
} // namespace leopart::io
