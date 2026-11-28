// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "Field.h"
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <deque>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <dolfinx/common/MPI.h>

namespace dolfinx
{
namespace mesh
{
  template <std::floating_point T>
  class Mesh;
}
}

namespace leopart
{

/// Particles in the cells of a mesh, each carrying the data of a set of
/// fields.
///
/// Particles are stored sorted by cell: the particles of cell c are the
/// contiguous range of indices given by cell_offsets(), and there are no
/// deleted particles in storage. Any operation that adds, deletes or
/// relocates particles keeps this so, and therefore changes particle
/// indices and reallocates the data of every field.
///
/// Process local particle and cell indices, and counts of them, are
/// std::int32_t, as are DOLFINx's local indices. A process holds at most
/// std::numeric_limits<std::int32_t>::max() particles.
///
/// Every particle has a global ID, a std::int64_t unique across the
/// processes of the communicator, which stays with the particle when it
/// is sorted or sent to another process. IDs are assigned collectively
/// when particles are created, numbering them in order: the particles
/// of process 0 in the order given, then those of process 1, and so on,
/// continuing from the largest ID previously assigned. IDs of deleted
/// particles are not reused.
///
/// Fields are addressed by name or by handle, the std::int32_t returned
/// by add_field(). Handles are 0, 1, 2, ... in the order the fields were
/// added, and stay valid for the lifetime of the particles. Resolve a
/// name to a handle once, with field_handle(), outside loops. References
/// to a Field also stay valid when fields are added, although spans of
/// its data do not survive changes to the particles.
///
/// Each field has its own value type, any particle_value_type (double,
/// float, std::int8_t, std::int32_t or std::int64_t), independent of T. The type is
/// given to add_field() and to field(), and defaults to T.
template <std::floating_point T>
class Particles
{
public:
  /// Initialise particles with position, the index of the containing cell
  /// and the number of components stored per position (2 or 3).
  /// Positions are stored with gdim components per particle. Routines
  /// which interface with DOLFINx geometry pad these to three components
  /// internally.
  ///
  /// Collective over \p comm, which is duplicated.
  ///
  /// @note The particles are stored sorted by cell, so they are in the
  /// order given only if \p cells is non-decreasing. Particles with a
  /// negative cell are dropped, and are not given a global ID.
  Particles(
    MPI_Comm comm, const std::vector<T>& x,
    const std::vector<std::int32_t>& cells, const std::size_t gdim);

  // Copy constructor
  Particles(const Particles& ptcls) = delete;

  /// Move constructor
  Particles(Particles&& ptcls) = default;

  /// Destructor
  ~Particles() = default;

  /// Add a field to the particles, with name, value shape and value
  /// type U. Its values are zero.
  /// @return The field's handle
  /// @throws std::invalid_argument if a field with the name exists
  template <particle_value_type U = T>
  std::int32_t add_field(
    std::string name, const std::vector<std::size_t>& shape)
  {
    if (field_exists(name))
      throw std::invalid_argument(
        "Field name \"" + name + "\" already in use");
    if (_fields.size()
        >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("Too many fields");

    // One entry per particle, as for the positions
    _fields.emplace_back(std::in_place_type<Field<U>>, std::move(name), shape,
                         _x.size());
    return static_cast<std::int32_t>(_fields.size() - 1);
  }

  /// Number of particles on this process
  std::int32_t num_particles() const
  {
    return static_cast<std::int32_t>(_particle_to_cell.size());
  }

  /// Number of cells the particles are indexed over. At least one more
  /// than the largest cell containing a particle.
  std::int32_t num_cells() const
  {
    return static_cast<std::int32_t>(_cell_offsets.size()) - 1;
  }

  /// Offsets of each cell's particles. The particles in cell c are those
  /// with indices offsets[c], ..., offsets[c + 1] - 1. Size num_cells() + 1.
  std::span<const std::int32_t> cell_offsets() const { return _cell_offsets; }

  /// Cell containing each particle. Non-decreasing.
  std::span<const std::int32_t> particle_to_cell() const
  {
    return _particle_to_cell;
  }

  /// Global ID of each particle (see the class description)
  std::span<const std::int64_t> global_ids() const
  {
    return _global_ids.data();
  }

  /// The communicator over which global IDs are unique
  MPI_Comm comm() const { return _comm.comm(); }

  /// Add particles. Every field of a new particle is zero. Collective:
  /// every process calls it, possibly with no particles, to assign the
  /// new particles' global IDs.
  ///
  /// @param x Positions, shape `(cells.size(), x().value_size())`,
  /// row-major
  /// @param cells Cell containing each new particle
  /// @return Index of each new particle, in the order given
  /// @note Changes particle indices (see the class description).
  /// New particles follow the existing particles of their cell.
  std::vector<std::int32_t> add_particles(
    std::span<const T> x, std::span<const std::int32_t> cells);

  /// Delete particles
  ///
  /// @param pidxs Indices of the particles to delete
  /// @note Changes particle indices (see the class description).
  void delete_particles(std::span<const std::int32_t> pidxs);

  /// Number of fields, excluding the positions x()
  std::int32_t num_fields() const
  {
    return static_cast<std::int32_t>(_fields.size());
  }

  /// Handle of the field with the given name
  /// @throws std::out_of_range if there is no such field
  std::int32_t field_handle(std::string_view name) const
  {
    for (std::size_t h = 0; h < _fields.size(); ++h)
    {
      if (leopart::name(_fields[h]) == name)
        return static_cast<std::int32_t>(h);
    }
    throw std::out_of_range("No field named \"" + std::string(name) + "\"");
  }

  /// Whether a field with the given name exists
  bool field_exists(std::string_view name) const
  {
    return std::ranges::any_of(
      _fields, [name](const AnyField& f) { return leopart::name(f) == name; });
  }

  /// Field with the given handle, of any value type
  /// @throws std::out_of_range if no field has the handle
  AnyField& any_field(std::int32_t handle) { return _fields.at(handle); }

  /// Field with the given handle, of any value type
  /// @throws std::out_of_range if no field has the handle
  const AnyField& any_field(std::int32_t handle) const
  {
    return _fields.at(handle);
  }

  /// Field with the given handle and value type U
  /// @throws std::out_of_range if no field has the handle
  /// @throws std::invalid_argument if the field's value type is not U
  template <particle_value_type U = T>
  Field<U>& field(std::int32_t handle)
  {
    return get_field<U>(_fields.at(handle));
  }

  /// Field with the given handle and value type U
  /// @throws std::out_of_range if no field has the handle
  /// @throws std::invalid_argument if the field's value type is not U
  template <particle_value_type U = T>
  const Field<U>& field(std::int32_t handle) const
  {
    return get_field<U>(_fields.at(handle));
  }

  /// Field with the given name and value type U. Looks the name up on
  /// each call, so in loops use field_handle() and field(std::int32_t)
  /// instead.
  /// @throws std::out_of_range if there is no such field
  /// @throws std::invalid_argument if the field's value type is not U
  template <particle_value_type U = T>
  Field<U>& field(std::string_view name)
  {
    return get_field<U>(_fields[field_handle(name)]);
  }

  /// Field with the given name, as field(std::string_view)
  template <particle_value_type U = T>
  const Field<U>& field(std::string_view name) const
  {
    return get_field<U>(_fields[field_handle(name)]);
  }

  /// Particle positions field (non-const)
  Field<T>& x() { return _x; };

  /// Particle positions (non-const)
  const Field<T>& x() const { return _x; };

  /// Gather the positions of the provided particles, padded with zeros
  /// to three components per particle as required by DOLFINx's geometry
  /// routines.
  ///
  /// @param pidxs Process local particle indices
  /// @return Positions, shape `(pidxs.size(), 3)`, row-major
  std::vector<T> positions_padded(std::span<const std::int32_t> pidxs) const
  {
    const std::size_t xdim = _x.value_size();
    const std::size_t ncopy = std::min<std::size_t>(xdim, 3);
    std::span<const T> xp_all = _x.data();
    std::vector<T> xp(pidxs.size() * 3, 0.0);
    for (std::size_t i = 0; i < pidxs.size(); ++i)
      std::copy_n(xp_all.begin() + pidxs[i] * xdim, ncopy, xp.begin() + i * 3);
    return xp;
  }

  /// As relocate_bbox. Non-parallel version.
  void relocate_bbox_on_proc(
    const dolfinx::mesh::Mesh<T>& mesh,
    std::span<const std::int32_t> pidxs);

  /// Using a bounding box tree, compute the colliding cells of the
  /// provided process local particles, and assign them to those cells,
  /// sending them to another process if it owns the cell. Particles
  /// outside the mesh are deleted.
  ///
  /// Afterwards the particles are indexed over the cells of \p mesh.
  ///
  /// Collective over the communicator of \p mesh, which must have the
  /// same processes, in the same order, as comm(); otherwise
  /// std::invalid_argument is thrown.
  ///
  /// @note Changes particle indices (see the class description).
  void relocate_bbox(
    const dolfinx::mesh::Mesh<T>& mesh,
    std::span<const std::int32_t> pidxs);

  /// Relocate every particle, as relocate_bbox.
  void relocate_bbox(const dolfinx::mesh::Mesh<T>& mesh);

  /// Adapted from dolfinx::geomety::utils::determine_point_ownership
  ///
  /// @brief Globally determine cell ownerships of provided points.
  ///
  /// Ownerships is determined by finding the processes with which
  /// the provided points collide. Cell collision is then employed
  /// on the colliding processes' cells to determine ownership.
  /// If no collision is found, ownership is given to the cell which
  /// minimises the l2 distance from the cell using the GJK algorithm.
  ///
  /// @param[in] mesh The mesh
  /// @param[in] points Points to check for collision (`shape=(num_points,
  /// 3)`). Storage is row-major.
  /// @return Tuple (src_owner, dest_owner, dest_points,
  /// dest_cells, dest_data, dest_global_ids). src_owner is a list of the ranks on which
  /// each input point is initialised. dest_owner is a list of ranks found to own
  /// the input ranks. dest_points is the original point data communicated to 
  /// the dest_owner rank. dest_cells contains the corresponding cell owning each
  /// point entry in dest_points. dest_data[h] holds the values of the
  /// field with handle h for each point in dest_points, as a field of the
  /// same name, shape and value type. dest_global_ids holds the
  /// particles' global IDs.
  ///
  /// @note dest_owner is sorted
  /// @note Returns -1 if no colliding process is found
  /// @note dest_points is flattened row-major, shape (dest_owner.size(), 3)
  /// @note Only looks through cells owned by the process
  std::tuple<std::vector<std::int32_t>, std::vector<std::int32_t>, std::vector<T>,
            std::vector<std::int32_t>, std::vector<AnyField>,
            std::vector<std::int64_t>>
  determine_point_ownership(
    const dolfinx::mesh::Mesh<T>& mesh,
    std::span<const std::int32_t> pidxs,
    T padding=1.0e-4);

  /// @brief Generate particles such that a minimum number per mesh cell
  /// is available
  ///
  /// @note The underlying particles are assumed to be configured for
  ///       the provided mesh. Consider relocating particles prior to call.
  /// @note Collective over comm(), to assign the new particles' global
  ///       IDs.
  ///
  /// @param[in] np_per_cell Minimum number of particles per cell
  void generate_minimum_particles_per_cell(
    const dolfinx::mesh::Mesh<T>& mesh, const std::size_t np_per_cell);

private:
  /// The alternative Field<U> of \p f
  /// @throws std::invalid_argument if \p f holds another value type
  template <particle_value_type U, class F>
    requires std::same_as<std::remove_const_t<F>, AnyField>
  static auto& get_field(F& f)
  {
    if (auto* g = std::get_if<Field<U>>(&f))
      return *g;
    throw std::invalid_argument(
      "Field \"" + leopart::name(f) + "\" has value type "
      + std::string(value_type_name(f)) + ", not "
      + std::string(value_type_name<U>()));
  }

  /// Marks a particle for deletion by the next sort_by_cell()
  static constexpr std::int32_t INVALID_CELL = -1;

  /// Throw std::out_of_range unless every index is that of a particle
  void check_indices(std::span<const std::int32_t> pidxs) const;

  /// Append n particles to the end of storage, with every field zero,
  /// cell zero and global ID zero, leaving the storage unsorted until
  /// sort_by_cell().
  /// @return Index of the first new particle
  /// @throws std::overflow_error if the number of particles would exceed
  /// the largest std::int32_t
  std::int32_t append(std::size_t n);

  /// Give each entry of \p ids a new global ID, in order. Collective
  /// over comm().
  void assign_new_global_ids(std::span<std::int64_t> ids);

  /// Throw std::invalid_argument unless \p comm has the same processes,
  /// in the same order, as comm()
  void check_comm(MPI_Comm comm) const;

  /// Reorder the particles so that each cell's particles are a
  /// contiguous range of indices, in increasing cell order, and drop
  /// particles whose cell is INVALID_CELL. Particles in the same cell
  /// keep their relative order. Restores the storage invariant after
  /// append() or after changing particles' cells.
  ///
  /// @param num_cells Number of cells to index over. Increased if a
  /// particle is in a cell beyond it.
  /// @note Changes particle indices, and reallocates the data of every
  /// field, so previously obtained indices, spans and views are invalid.
  void sort_by_cell(std::int32_t num_cells);

  // Cell containing each particle. Non-decreasing, except between
  // append() or a change of cell and the following sort_by_cell().
  std::vector<std::int32_t> _particle_to_cell;

  // The particles of cell c are [_cell_offsets[c], _cell_offsets[c + 1])
  std::vector<std::int32_t> _cell_offsets;

  // Data in fields over particles
  Field<T> _x;

  // Fields, indexed by handle. A std::deque, unlike a std::vector, keeps
  // references to its elements valid when one is appended, so a Field
  // held by a caller (e.g. from Python) survives add_field().
  std::deque<AnyField> _fields;

  // Global ID of each particle, permuted with the fields
  Field<std::int64_t> _global_ids;

  // Communicator over which global IDs are unique
  dolfinx::MPI::Comm _comm;

  // The next global ID to assign. The same on every process.
  std::int64_t _next_global_id = 0;
};
} // namespace leopart
