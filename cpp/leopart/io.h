// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Particles.h>
#include <leopart/Property.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <dolfinx/common/MPI.h>
#include <dolfinx/io/HDF5Interface.h>
#include <hdf5.h>
#include <mpi.h>

namespace leopart::io
{

namespace impl
{
/// An open dataset of an HDF5 file, closed when destroyed
class Dataset
{
public:
  Dataset(hid_t file, const std::string& path)
    : _id(dolfinx::io::hdf5::open_dataset(file, path))
  {
  }
  Dataset(const Dataset&) = delete;
  ~Dataset() { H5Dclose(_id); }

  hid_t id() const { return _id; }

private:
  hid_t _id;
};

/// Read an attribute of a dataset, written by DOLFINx's set_attribute,
/// as its values in their type in memory, \p mem_type, or in the type
/// stored if that is H5I_INVALID_HID
template <typename U>
std::vector<U> read_attribute(const Dataset& dataset, const std::string& name,
                              hid_t mem_type = H5I_INVALID_HID)
{
  const hid_t attribute = H5Aopen(dataset.id(), name.c_str(), H5P_DEFAULT);
  if (attribute == H5I_INVALID_HID)
    throw std::runtime_error("No attribute \"" + name + "\" in HDF5 file");
  const hid_t stored_type = H5Aget_type(attribute);
  const hid_t type = mem_type == H5I_INVALID_HID ? stored_type : mem_type;
  const hid_t space = H5Aget_space(attribute);
  std::vector<U> values(H5Sget_simple_extent_npoints(space)
                        * H5Tget_size(type) / sizeof(U));
  const herr_t status
    = values.empty() ? 0 : H5Aread(attribute, type, values.data());
  H5Sclose(space);
  H5Tclose(stored_type);
  H5Aclose(attribute);
  if (status < 0)
    throw std::runtime_error("Failed to read HDF5 attribute \"" + name + "\"");
  return values;
}
} // namespace impl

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
/// and flush the file. Replaces the group if it exists, as it does when
/// an earlier write of it was interrupted. The group holds the datasets
///
/// - `x`, the positions, shape `(num_global, x().value_size())`, of
///   type T,
/// - `global_ids`, shape `(num_global, 1)`, int64,
/// - `next_global_id`, shape `(1, 1)`, int64, and
/// - `properties/<name>` for each property given, shape
///   `(num_global, value_size)`, of the property's value type, except that
///   an int8 property is written as int32. Its attributes `value_type`,
///   a NumPy name, and `value_shape` are those of the property.
///
/// Except in `next_global_id`, there is a row per particle, and the same
/// particle is in the same row of each. The rows are the particles of
/// process 0 in their order, then those of process 1, and so on.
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

  if (H5Lexists(file, group.c_str(), H5P_DEFAULT) > 0
      and H5Ldelete(file, group.c_str(), H5P_DEFAULT) < 0)
    throw std::runtime_error("Failed to replace HDF5 group \"" + group + "\"");

  auto write = [&]<class U>(const std::string& name, std::span<const U> data,
                            std::size_t value_size)
  {
    dolfinx::io::hdf5::write_dataset(
      file, group + "/" + name, data.data(), range,
      {num_global, static_cast<std::int64_t>(value_size)}, mpi_io, false);
  };

  write("x", ptcls.x().data(), ptcls.x().value_size());
  write("global_ids", ptcls.global_ids(), 1);

  // Process 0 writes the only row
  const std::int64_t next_global_id = ptcls.next_global_id();
  dolfinx::io::hdf5::write_dataset(
    file, group + "/next_global_id", &next_global_id,
    {rank == 0 ? 0 : 1, 1}, {1, 1}, mpi_io, false);

  for (std::int32_t handle : properties)
  {
    std::visit(
      [&]<class U>(const Property<U>& f)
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

        const impl::Dataset dataset(file, group + "/" + name);
        dolfinx::io::hdf5::set_attribute(dataset.id(), "value_type",
                                         std::string(value_type_name<U>()));
        std::vector<std::int32_t> value_shape(f.value_shape().begin(),
                                              f.value_shape().end());
        // HDF5 rejects a null pointer, also to the empty shape of a scalar
        value_shape.reserve(1);
        dolfinx::io::hdf5::set_attribute(dataset.id(), "value_shape",
                                         value_shape);
      },
      ptcls.any_property(handle));
  }

  dolfinx::io::hdf5::flush_file(file);
  return num_global;
}

/// Create particles from a group of an HDF5 file written by
/// write_particles(), on any number of processes. They have the global
/// IDs, positions and values written, and particles added later are
/// numbered as they would have been. Each is found in the mesh as
/// Particles::from_points() finds it, and dropped if it is outside.
/// The order of the particles in a cell may differ from that written.
///
/// Collective over the communicator of \p mesh, whose processes are
/// those of the communicator the file was opened with.
///
/// @param file Handle from open_file()
/// @param group Name of the group
/// @param properties Names of the properties to read, each written to
/// the group, which are created in this order
/// @param mesh The mesh, of the geometry type of the positions written
/// @param tree Tree of the owned cells of \p mesh, as for
/// Particles::relocate_bbox()
/// @param global_tree The global tree, as for Particles::relocate_bbox()
/// @throws std::runtime_error if a dataset is missing, or the positions
/// are not of type T
template <std::floating_point T>
Particles<T>
read_particles(hid_t file, const std::string& group,
               std::span<const std::string> properties,
               const dolfinx::mesh::Mesh<T>& mesh,
               const dolfinx::geometry::BoundingBoxTree<T>& tree,
               const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
{
  // This process reads a block of the rows
  const std::vector<std::int64_t> shape
    = dolfinx::io::hdf5::get_dataset_shape(file, group + "/x");
  const std::array<std::int64_t, 2> range = dolfinx::MPI::local_range(
    dolfinx::MPI::rank(mesh.comm()), shape[0], dolfinx::MPI::size(mesh.comm()));

  const std::vector<T> x = dolfinx::io::hdf5::read_dataset<T>(
    impl::Dataset(file, group + "/x").id(), range, false);
  const std::vector<std::int64_t> global_ids
    = dolfinx::io::hdf5::read_dataset<std::int64_t>(
      impl::Dataset(file, group + "/global_ids").id(), range, false);
  const std::int64_t next_global_id
    = dolfinx::io::hdf5::read_dataset<std::int64_t>(
        impl::Dataset(file, group + "/next_global_id").id(), {0, 1}, false)
        .front();

  // Holds the values that new_properties views
  std::deque<AnyProperty> read;
  std::vector<typename Particles<T>::NewPointProperty> new_properties;
  for (const std::string& name : properties)
  {
    const impl::Dataset dataset(file, group + "/properties/" + name);
    const std::vector<std::int32_t> value_shape
      = impl::read_attribute<std::int32_t>(dataset, "value_shape",
                                           H5T_NATIVE_INT32);
    const std::vector<char> chars
      = impl::read_attribute<char>(dataset, "value_type");
    const std::string value_type(chars.begin(), std::ranges::find(chars, '\0'));
    for_each_value_type(
      [&]<class U>()
      {
        if (value_type != value_type_name<U>())
          return;
        // An int8 property is stored as int32
        using Stored
          = std::conditional_t<std::same_as<U, std::int8_t>, std::int32_t, U>;
        const std::vector<Stored> values
          = dolfinx::io::hdf5::read_dataset<Stored>(dataset.id(), range,
                                                    false);
        auto& f = std::get<Property<U>>(read.emplace_back(
          std::in_place_type<Property<U>>, name,
          std::vector<std::size_t>(value_shape.begin(), value_shape.end()),
          range[1] - range[0]));
        std::ranges::transform(values, f.data().begin(),
                               [](Stored v) { return static_cast<U>(v); });
        new_properties.push_back(
          {name, f.value_shape(), std::span<const U>(f.data())});
      });
  }

  Particles<T> ptcls = Particles<T>::from_points(
    mesh, tree, global_tree, x, shape[1], new_properties, global_ids,
    next_global_id);

  // The blocks read went to processes all over the mesh, further than
  // particles usually go
  ptcls.drop_search_neighbourhood();
  return ptcls;
}
} // namespace leopart::io
