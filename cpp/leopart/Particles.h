// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Property.h>
#include <algorithm>
#include <concepts>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <dolfinx/common/MPI.h>

namespace dolfinx
{
namespace common
{
  class IndexMap;
}
namespace geometry
{
  template <std::floating_point T>
  class BoundingBoxTree;
}
namespace mesh
{
  template <std::floating_point T>
  class Mesh;
}
}

namespace leopart
{
namespace relocate
{
  template <std::floating_point T>
  class PeriodicFacetPairing;
  struct ProcessCells;
}

namespace generation
{
  /// The index of a cell that selects the cell's sequence of random
  /// points (see generation::mesh_fill)
  enum class CellKey
  {
    /// The cell's index in the mesh as it was created
    /// (`Topology::original_cell_index`), which does not depend on the
    /// partition unless the mesh was created by refinement, whose new
    /// cells are numbered process by process. A topology not created
    /// from cells, such as a submesh's, does not hold it.
    original_index,
    /// The cell's global index in the cell index map, which every
    /// topology has and which depends on the partition
    global_index
  };
}

/// In place of a particle's cell, marks the particle as having none: it
/// is deleted by the next Particles::sort_by_cell()
inline constexpr std::int32_t INVALID_CELL = -1;

/// Particles in the cells of a mesh, each carrying the data of a set of
/// properties.
///
/// Particles are stored sorted by cell: the particles of cell c are the
/// contiguous range of indices given by cell_offsets(), and there are no
/// deleted particles in storage. Any operation that adds, deletes or
/// relocates particles keeps this so, and therefore changes particle
/// indices and reallocates the data of every property.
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
/// Properties are addressed by name or by handle, the std::int32_t returned
/// by add_property(). Handles are 0, 1, 2, ... in the order the properties were
/// added, and stay valid for the lifetime of the particles. Resolve a
/// name to a handle once, with property_handle(), outside loops. References
/// to a Property also stay valid when properties are added, although spans of
/// its data do not survive changes to the particles.
///
/// Each property has its own value type, any of particle_value_types,
/// independent of T. The type is given to add_property() and to property(),
/// and defaults to T.
///
/// @tparam T Value type of the positions, float or double. Particles
/// are located in meshes of the same geometry type,
/// dolfinx::mesh::Mesh<T>.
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
    MPI_Comm comm, std::span<const T> x,
    std::span<const std::int32_t> cells, const std::size_t gdim);

  /// A property to create of particles being created from points (see
  /// from_points()): its name and value shape, and its values at the
  /// points of this process, of the property's value type, shape
  /// `(number of points, value size)`, row-major
  struct NewPointProperty
  {
    /// Name of the property
    std::string name;

    /// Shape of a particle's value
    std::vector<std::size_t> shape;

    /// The value of each point
    AnyValues values;
  };

  /// Create particles from points whose cells are not known, with
  /// properties of them. Each process gives points of its own, anywhere
  /// in the mesh, and each point is given by one process: all of them
  /// by one process and none by the rest, for example. Each point is
  /// found in the mesh and becomes a particle of the process that owns
  /// its cell, as relocate_bbox() finds it, with its values of the
  /// properties. Points outside the mesh are dropped.
  ///
  /// Collective over the communicator of \p mesh, which is that of the
  /// particles. Every process gives the same properties, in the same
  /// order, also a process without points.
  ///
  /// @param mesh The mesh
  /// @param tree Tree of the owned cells of \p mesh, as for
  /// relocate_bbox()
  /// @param global_tree The global tree, as for relocate_bbox()
  /// @param x Positions, shape `(number of points, xdim)`, row-major
  /// @param xdim Number of components stored per position (2 or 3)
  /// @param properties The properties to create, and their values at
  /// the points
  /// @param global_ids The global ID of each point of this process, in
  /// place of new ones, given by every process or by none. They are
  /// unique over all processes, which is not checked.
  /// @param next_global_id With \p global_ids, the least ID that
  /// particles added later may take, the same on every process. They
  /// are numbered from it, or from after the largest of \p global_ids
  /// if that is greater.
  /// @throws std::invalid_argument if a property's name repeats, its
  /// values have the wrong size, or the sizes of \p global_ids and \p x
  /// differ
  static Particles from_points(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    std::span<const T> x, std::size_t xdim,
    std::span<const NewPointProperty> properties = {},
    std::optional<std::span<const std::int64_t>> global_ids = std::nullopt,
    std::int64_t next_global_id = 0);

  // Copy constructor
  Particles(const Particles& ptcls) = delete;

  /// Move constructor
  Particles(Particles&& ptcls) = default;

  /// Destructor
  ~Particles() = default;

  /// Add a property to the particles, with name, value shape and value
  /// type U. Its values are zero.
  /// @return The property's handle
  /// @throws std::invalid_argument if a property with the name exists
  template <particle_value_type U = T>
  std::int32_t add_property(
    std::string name, const std::vector<std::size_t>& shape)
  {
    if (property_exists(name))
      throw std::invalid_argument(
        "Property name \"" + name + "\" already in use");
    if (_properties.size()
        >= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::overflow_error("Too many properties");

    // One entry per particle, as for the positions
    _properties.emplace_back(std::in_place_type<Property<U>>, std::move(name),
                             shape, _x.size());
    return static_cast<std::int32_t>(_properties.size() - 1);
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

  /// The global ID the next particle created takes. The same on every
  /// process.
  std::int64_t next_global_id() const { return _next_global_id; }

  /// The communicator over which global IDs are unique
  MPI_Comm comm() const { return _comm.comm(); }

  /// Initial values of one property for particles being added: the property's
  /// handle, and its values for each new particle, of the property's value
  /// type, shape `(num_new, value_size)`, row-major
  using InitialValues = std::pair<std::int32_t, AnyValues>;

  /// Add particles. Each new particle's properties take the values given in
  /// \p values, written directly into their final storage, and any
  /// property not listed is zero. Collective: every process calls it,
  /// possibly with no particles, to assign the new particles' global
  /// IDs.
  ///
  /// @param x Positions, shape `(cells.size(), x().value_size())`,
  /// row-major
  /// @param cells Cell containing each new particle
  /// @param values Initial values of some properties, each property at most
  /// once
  /// @return Index of each new particle, in the order given
  /// @throws std::out_of_range if a handle is not that of a property
  /// @throws std::invalid_argument if the sizes of \p x and \p cells
  /// differ, a cell is negative, or an entry of \p values repeats a
  /// property or has the wrong value type or size
  /// @note Changes particle indices (see the class description).
  /// New particles follow the existing particles of their cell.
  std::vector<std::int32_t> add_particles(
    std::span<const T> x, std::span<const std::int32_t> cells,
    std::span<const InitialValues> values = {});

  /// Delete particles
  ///
  /// @param pidxs Indices of the particles to delete
  /// @note Changes particle indices (see the class description).
  void delete_particles(std::span<const std::int32_t> pidxs);

  /// Delete particles and add particles, as delete_particles() followed
  /// by add_particles() do, with one sort in place of two. A process
  /// that neither deletes nor adds a particle does not sort. Collective,
  /// as add_particles() is.
  ///
  /// @param pidxs Indices of the particles to delete
  /// @param x Positions of the new particles, as for add_particles()
  /// @param cells Cell containing each new particle
  /// @param values Initial values of some properties, as for add_particles()
  /// @return Index of each new particle, in the order given
  /// @throws std::out_of_range, std::invalid_argument as
  /// delete_particles() and add_particles() do
  /// @note Changes particle indices (see the class description).
  /// New particles follow the remaining particles of their cell.
  std::vector<std::int32_t> delete_and_add_particles(
    std::span<const std::int32_t> pidxs, std::span<const T> x,
    std::span<const std::int32_t> cells,
    std::span<const InitialValues> values = {});

  /// Number of properties, excluding the positions x()
  std::int32_t num_properties() const
  {
    return static_cast<std::int32_t>(_properties.size());
  }

  /// Handle of the property with the given name
  /// @throws std::out_of_range if there is no such property
  std::int32_t property_handle(std::string_view name) const
  {
    for (std::size_t h = 0; h < _properties.size(); ++h)
    {
      if (leopart::name(_properties[h]) == name)
        return static_cast<std::int32_t>(h);
    }
    throw std::out_of_range("No property named \"" + std::string(name) + "\"");
  }

  /// Whether a property with the given name exists
  bool property_exists(std::string_view name) const
  {
    return std::ranges::any_of(_properties, [name](const AnyProperty& f)
                               { return leopart::name(f) == name; });
  }

  /// Property with the given handle, of any value type
  /// @throws std::out_of_range if no property has the handle
  AnyProperty& any_property(std::int32_t handle)
  {
    return _properties.at(handle);
  }

  /// Property with the given handle, of any value type
  /// @throws std::out_of_range if no property has the handle
  const AnyProperty& any_property(std::int32_t handle) const
  {
    return _properties.at(handle);
  }

  /// Property with the given handle and value type U
  /// @throws std::out_of_range if no property has the handle
  /// @throws std::invalid_argument if the property's value type is not U
  template <particle_value_type U = T>
  Property<U>& property(std::int32_t handle)
  {
    return get_property<U>(_properties.at(handle));
  }

  /// Property with the given handle and value type U
  /// @throws std::out_of_range if no property has the handle
  /// @throws std::invalid_argument if the property's value type is not U
  template <particle_value_type U = T>
  const Property<U>& property(std::int32_t handle) const
  {
    return get_property<U>(_properties.at(handle));
  }

  /// Property with the given name and value type U. Looks the name up on
  /// each call, so in loops use property_handle() and property(std::int32_t)
  /// instead.
  /// @throws std::out_of_range if there is no such property
  /// @throws std::invalid_argument if the property's value type is not U
  template <particle_value_type U = T>
  Property<U>& property(std::string_view name)
  {
    return get_property<U>(_properties[property_handle(name)]);
  }

  /// Property with the given name, as property(std::string_view)
  template <particle_value_type U = T>
  const Property<U>& property(std::string_view name) const
  {
    return get_property<U>(_properties[property_handle(name)]);
  }

  /// Particle positions property (non-const)
  Property<T>& x() { return _x; };

  /// Particle positions (non-const)
  const Property<T>& x() const { return _x; };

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

  /// As relocate_bbox, on this process alone: the particles are
  /// assigned to cells of this process, and those in none are deleted.
  /// Searches \p tree only. Not collective.
  void relocate_bbox_on_proc(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    std::span<const std::int32_t> pidxs);

  /// Using bounding-box trees, find the cell containing each of the
  /// provided process local particles, and assign them to those cells,
  /// sending them to another process if it owns the cell. Particles
  /// outside the mesh are deleted.
  ///
  /// A particle is in a cell if its reference coordinates are within
  /// relocate::reference_tol (1e-6) of the reference cell, as in relocate(),
  /// so within a distance relative to the cell's size. On meshes this
  /// test does not apply to (see relocate::ReferenceContainment::supported:
  /// with more than one cell type, or gdim above tdim) it is within an
  /// absolute distance of 1e-6 instead. On a mesh of lower gdim than
  /// the particles' positions, a particle with a non-zero component
  /// beyond gdim is outside the mesh, however small the component, with
  /// either test.
  ///
  /// Each particle is sent to the processes whose boxes in
  /// \p global_tree contain it, and they test it against the cells whose
  /// boxes in their \p tree contain it.
  /// Its new owner is the process of lowest rank that found a cell
  /// containing it, and only that process is sent the particle's data,
  /// in one message per process.
  ///
  /// Afterwards the particles are indexed over the cells of \p mesh.
  ///
  /// Collective over the communicator of \p mesh, which must have the
  /// same processes, in the same order, as comm(); otherwise
  /// std::invalid_argument is thrown.
  ///
  /// The trees are the caller's to build, once per mesh, and to build
  /// again after the mesh changes, usually with
  /// relocate::create_relocation_trees(); relocation never builds them, and
  /// nothing checks that they are of \p mesh as it is now. Trees of
  /// another mesh, or of other cells, give wrong results.
  ///
  /// The communicator over the processes particles are sent between,
  /// which depends on where the particles go, is kept for later calls,
  /// and rebuilt, with the processes it has and those now needed, when
  /// a process sends to one outside it. It loses processes only in
  /// drop_search_neighbourhood().
  ///
  /// @param mesh The mesh
  /// @param tree Tree of the owned cells of \p mesh, and of no others,
  /// each box padded by at least relocate::containment_padding(mesh), as
  /// relocate::create_relocation_trees(mesh) creates it
  /// @param global_tree tree.create_global_tree(mesh.comm()), as
  /// relocate::create_relocation_trees(mesh) creates it
  /// @param pidxs Particles to relocate
  /// @note Changes particle indices (see the class description).
  void relocate_bbox(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    std::span<const std::int32_t> pidxs);

  /// Relocate every particle, as relocate_bbox.
  void relocate_bbox(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree);

  /// Drop the communicator relocate_bbox() keeps, and the processes it
  /// reaches. The next relocate_bbox(), or relocate() with a particle
  /// falling back to it, builds one over the processes it sends between
  /// alone.
  ///
  /// Each process exchanges messages with every process of the
  /// communicator on every call, whether or not it has particles for
  /// them, so call this after sending particles further than they will
  /// usually go, e.g. after relocating particles created or read on one
  /// process, or onto another mesh, or after the mesh moved.
  ///
  /// The processes kept are ranks of the communicator of the mesh they
  /// were found for, so this must be called before relocating on a mesh
  /// with another communicator.
  ///
  /// Communicates nothing. A process keeps the processes that did not
  /// call this and still reach it, so call it on every process of
  /// comm() to drop them all.
  void drop_search_neighbourhood()
  {
    _search_comm.reset();
    _search_neighbours.clear();
  }

  /// Relocate the provided process local particles after their
  /// positions have changed, searching locally first: each particle
  /// walks from its current cell to neighbouring cells, through the
  /// facet it lies beyond, until a cell contains it (see
  /// relocate::CellWalker).
  ///
  /// The walk passes through ghost cells. A particle whose walk ends in
  /// a ghost cell is handed over to the process owning that cell, with
  /// all its data, and that process continues the walk if the ghost
  /// cell did not contain it. Hand-over goes to neighbouring processes
  /// only, in rounds until no particle is left to hand over. A
  /// particle's walk visits at most relocate::max_walk_steps cells in all,
  /// across processes.
  ///
  /// Particles whose walk fails, for example because they moved further
  /// than a walk is allowed, left the mesh, or crossed a process
  /// boundary of a mesh without ghost cells, are relocated by
  /// relocate_bbox, with \p tree and \p global_tree, which sends them to another process or deletes them
  /// if they are outside the mesh. On a mesh without ghost cells on any
  /// process, of more than one process, every particle changing process
  /// takes that path, and the first call logs a warning.
  ///
  /// The cost is proportional to the distance particles moved, so this
  /// is the method to use when particles move a few cells at most, as
  /// in a time step. When particles move further, or their cells are not
  /// of \p mesh, e.g. after the mesh was replaced, relocate_bbox() is
  /// faster.
  ///
  /// Both methods assign each particle to an owned cell that contains
  /// it, with the same test (see relocate_bbox), so they keep and delete
  /// the same particles. They may choose differently for a particle on
  /// a facet shared by two cells or two processes, which both contain
  /// it: the walk keeps the cell or process it reaches first.
  ///
  /// Collective over the communicator of \p mesh, as relocate_bbox. On
  /// first use on a mesh, creates its facets and the connectivities
  /// between cells and facets, and the communicator for hand-over, which
  /// are collective too. The communicator is kept for later calls on the
  /// same mesh.
  ///
  /// A particle that leaves the mesh is deleted, unless its walk left
  /// through a facet of \p stop_facets: it then stops in the cell of
  /// that facet, at the point of the cell nearest to it in the cell's
  /// reference coordinates, which is on the cell's boundary, keeping
  /// its global ID and data. On a skewed cell that point is not the
  /// nearest in space, nor is it where the particle's path crossed the
  /// facet (see relocate::ReferenceContainment::move_into). The walk leaves
  /// through the facet the particle is furthest beyond, and the global
  /// search comes first: a particle it finds in the mesh, e.g. round a
  /// re-entrant corner, goes to the cell found and does not stop. So
  /// every walk ending at a stop facet falls back, and is counted in
  /// the value returned. Only walks stop: a particle outside the mesh
  /// whose walk failed otherwise is deleted, e.g. by moving further
  /// than a walk is allowed, or where a non-affine pull-back did not
  /// converge, which on strongly distorted cells happens to particles
  /// well outside them. So is one whose walk left this process's cells
  /// through the process boundary of a mesh without ghost cells, where
  /// only a hand-over could have taken it on to a stop facet. A stopped
  /// particle does not slide along the boundary: while each move takes
  /// it further beyond the stop facet than beyond the other facets of
  /// its cell, its walk leaves through the stop facet at once, and it
  /// gets no further than that cell's corner. A position stored with
  /// fewer components than the mesh's gdim keeps only those components
  /// of the point.
  ///
  /// @pre relocate::CellWalker<T>::supported(mesh). On a mesh with gdim
  /// above tdim, use relocate_bbox(); no relocation supports more than
  /// one cell type.
  /// @param stop_facets Facets of \p mesh, local indices, sorted, at
  /// which particles leaving the mesh stop: exterior facets of owned
  /// cells. Others have no effect. Nothing checks that they are sorted.
  /// @return The number of particles whose walk failed on this process,
  /// including those handed over to it, and which were relocated by
  /// relocate_bbox
  /// @throws std::invalid_argument if the walk does not support
  /// \p mesh, or with \p stop_facets on a mesh of pyramids
  /// @note Changes particle indices (see the class description).
  std::int32_t relocate(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    std::span<const std::int32_t> pidxs,
    std::span<const std::int32_t> stop_facets = {});

  /// Relocate every particle, as relocate without stop facets.
  std::int32_t relocate(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree);

  /// As relocate, with periodic boundaries: a particle whose walk leaves
  /// an owned cell through a facet of \p periodic is translated by the
  /// facet's translation, and walks on from the cell beyond the paired
  /// facet, handed over to the process owning it if another does (see
  /// relocate::PeriodicFacetPairing). Each crossing counts towards the
  /// walk's limit of relocate::max_walk_steps cells.
  ///
  /// Only walks cross periodic facets. A particle that falls back to
  /// relocate_bbox, e.g. because it moved further than a walk is
  /// allowed, or crossed a process boundary of a mesh without ghost
  /// cells, is deleted if it is outside the mesh.
  ///
  /// \p periodic is of \p mesh as it is now, and replaces the
  /// communicator relocate keeps for hand-over. Nothing checks that it
  /// is of \p mesh.
  ///
  /// A position stored with fewer components than the mesh's gdim keeps
  /// only those components of its translation.
  ///
  /// A facet in both \p periodic and \p stop_facets is periodic. A
  /// particle stopping after crossing periodic facets stays translated,
  /// with the translated properties; stopping itself moves the position
  /// only.
  ///
  /// @param translated_properties Handles of properties translated with the
  /// positions, e.g. a stored earlier position. Each has value type T and
  /// the value size of x().
  /// @param stop_facets As for relocate without periodic boundaries
  /// @throws std::invalid_argument if the walk does not support \p mesh,
  /// a translated property has another value type or size, or with
  /// \p stop_facets on a mesh of pyramids
  /// @note Changes particle indices (see the class description).
  std::int32_t relocate(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    const relocate::PeriodicFacetPairing<T>& periodic,
    std::span<const std::int32_t> translated_properties,
    std::span<const std::int32_t> pidxs,
    std::span<const std::int32_t> stop_facets = {});

  /// Relocate every particle, as relocate with periodic boundaries,
  /// without stop facets.
  std::int32_t relocate(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    const relocate::PeriodicFacetPairing<T>& periodic,
    std::span<const std::int32_t> translated_properties);

  /// Relocate every particle into the cells of a mesh refined from the
  /// one the particles are in, without searching: each particle is
  /// tested only against the children of its cell, and assigned to the
  /// first that contains it, with the tolerance of relocate_bbox (on
  /// meshes ReferenceContainment does not support, a squared distance of
  /// at most relocate::gjk_tol squared, where relocate_bbox requires less).
  /// A particle in no child, e.g. one within tolerance of its cell but
  /// outside it, is assigned to the child it is least far outside,
  /// measured in each child's reference coordinates (or as a physical
  /// distance on meshes ReferenceContainment does not support). With
  /// the preconditions below met, no particle is deleted or sent to
  /// another process; otherwise particles in a cell with no child on
  /// this process are deleted.
  ///
  /// \p mesh and \p parent_cell are the refined mesh and the parent
  /// cells dolfinx::refinement::refine returns, with its default
  /// partitioner, which keeps each child on the process owning its
  /// parent. \p parent_cell is in the order of the cells refinement
  /// creates, not of the cells of \p mesh, which creating the mesh
  /// reorders; this method maps it through the cells' original indices.
  /// The particles must be in their owned cells of the coarse mesh, as
  /// after relocation. Nothing checks either; a \p parent_cell of
  /// another refinement gives undefined behaviour.
  ///
  /// Afterwards the particles are indexed over the cells of \p mesh.
  /// The relocation trees of the coarse mesh do not apply to \p mesh:
  /// create those of \p mesh (relocate::create_relocation_trees) before
  /// relocating on it.
  ///
  /// The tolerance is relative to the cell's size, so it is smaller in a
  /// child than in its parent. A particle the coarse mesh kept just
  /// outside the domain may be further outside its child than the
  /// tolerance, and is then deleted by the next relocation on \p mesh,
  /// as it would be had it been located on \p mesh from the start.
  ///
  /// Collective over the communicator of \p mesh, to number the
  /// refinement's cells.
  ///
  /// @param mesh The refined mesh
  /// @param parent_cell The parent cell, a local cell of the coarse mesh,
  /// of each cell refinement created on this process
  /// @note Changes particle indices (see the class description).
  void relocate_refined(const dolfinx::mesh::Mesh<T>& mesh,
                        std::span<const std::int32_t> parent_cell);

private:
  /// The alternative Property<U> of \p f
  /// @throws std::invalid_argument if \p f holds another value type
  template <particle_value_type U, class F>
    requires std::same_as<std::remove_const_t<F>, AnyProperty>
  static auto& get_property(F& f)
  {
    if (auto* g = std::get_if<Property<U>>(&f))
      return *g;
    throw std::invalid_argument(
      "Property \"" + leopart::name(f) + "\" has value type "
      + std::string(value_type_name(f)) + ", not "
      + std::string(value_type_name<U>()));
  }

  /// Throw std::out_of_range unless every index is that of a particle
  void check_indices(std::span<const std::int32_t> pidxs) const;

  /// Particles for sort_by_cell() to add, as the rows of arrays held by
  /// the caller. Row r is added if cells[r] is not INVALID_CELL.
  struct NewRows
  {
    /// Cell of each row's particle, or INVALID_CELL to skip the row
    std::span<const std::int32_t> cells;

    /// Positions, x_stride values per row (see Property::gather)
    std::span<const T> x;
    std::size_t x_stride;

    /// Global ID of each row's particle
    std::span<const std::int64_t> global_ids;

    /// Indexed by property handle: values of the property, value_size() per
    /// row. A property without an entry, or whose entry is empty, is zero.
    std::span<const AnyValues> properties;
  };

  /// Give each entry of \p ids a new global ID, in order. Collective
  /// over comm().
  void assign_new_global_ids(std::span<std::int64_t> ids);

  /// Throw std::invalid_argument unless \p comm has the same processes,
  /// in the same order, as comm()
  void check_comm(MPI_Comm comm) const;

  /// Find the process owning the position of each particle in \p pidxs,
  /// as its index in _search_neighbours, and its cell there, local to
  /// that process, as described for relocate_bbox(). Afterwards
  /// _search_comm reaches every owner. Collective over the communicator
  /// of \p mesh.
  relocate::ProcessCells
  find_owners(const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              std::span<const std::int32_t> pidxs);

  /// relocate_bbox_on_proc(), except that a particle in no cell stays
  /// if its entry of \p stop_cells is a cell, an owned cell of a mesh
  /// relocate::ReferenceContainment supports: it moves to the point of that
  /// cell nearest to it in reference coordinates (see
  /// relocate::ReferenceContainment::move_into), and is assigned to it.
  ///
  /// @param stop_cells Empty, or for each particle of \p pidxs a cell,
  /// or INVALID_CELL to delete it
  void relocate_bbox_on_proc_or_stop(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    std::span<const std::int32_t> pidxs,
    std::span<const std::int32_t> stop_cells);

  /// relocate_bbox(), except that a particle no process finds stays if
  /// its entry of \p stop_cells is a cell, as for
  /// relocate_bbox_on_proc_or_stop()
  void relocate_bbox_or_stop(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    std::span<const std::int32_t> pidxs,
    std::span<const std::int32_t> stop_cells);

  /// relocate(), with the periodic facets of \p periodic unless it is
  /// nullptr
  std::int32_t relocate_walk(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    const relocate::PeriodicFacetPairing<T>* periodic,
    std::span<const std::int32_t> translated_properties,
    std::span<const std::int32_t> pidxs,
    std::span<const std::int32_t> stop_facets);

  /// The neighbourhood communicator relocate() hands particles over on,
  /// for the mesh whose cell index map is \p cell_map: each process
  /// sends to the owners of its ghost cells, cell_map->src(), and
  /// receives from the processes ghosting its cells, cell_map->dest().
  /// Created on the first call for a mesh, and kept until a call for
  /// another. Collective over cell_map->comm() when it is created.
  MPI_Comm handover_comm(
    const std::shared_ptr<const dolfinx::common::IndexMap>& cell_map);

  /// Reorder the particles so that each cell's particles are a
  /// contiguous range of indices, in increasing cell order, add the
  /// particles of \p rows, and drop particles whose cell is
  /// INVALID_CELL. Restores the storage invariant after changing
  /// particles' cells.
  ///
  /// The sort is stable, and the rows follow the existing particles in
  /// it, in order: in each cell, the existing particles keep their
  /// relative order, followed by the added particles in row order. Each
  /// value is copied once, into its final position.
  ///
  /// @param num_cells Number of cells to index over. Increased if a
  /// particle is in a cell beyond it.
  /// @param rows Particles to add
  /// @throws std::overflow_error if the number of particles plus rows
  /// exceeds the largest std::int32_t
  /// @note Changes particle indices, and reallocates the data of every
  /// property, so previously obtained indices, spans and views are invalid.
  void sort_by_cell(std::int32_t num_cells, const NewRows& rows = {});

  // Cell containing each particle. Non-decreasing, except between a
  // change of cell and the following sort_by_cell().
  std::vector<std::int32_t> _particle_to_cell;

  // The particles of cell c are [_cell_offsets[c], _cell_offsets[c + 1])
  std::vector<std::int32_t> _cell_offsets;

  // Data in properties over particles
  Property<T> _x;

  // Properties, indexed by handle. A std::deque, unlike a std::vector, keeps
  // references to its elements valid when one is appended, so a Property
  // held by a caller (e.g. from Python) survives add_property().
  std::deque<AnyProperty> _properties;

  // Global ID of each particle, permuted with the properties
  Property<std::int64_t> _global_ids;

  // Communicator over which global IDs are unique
  dolfinx::MPI::Comm _comm;

  // The next global ID to assign. The same on every process.
  std::int64_t _next_global_id = 0;

  // The cell index map of the mesh _handover_comm was created for. A
  // weak pointer, so that a later mesh is not mistaken for it, even if
  // allocated at the same address.
  std::weak_ptr<const dolfinx::common::IndexMap> _handover_cell_map;

  // See handover_comm()
  std::optional<dolfinx::MPI::Comm> _handover_comm;

  // Whether relocate() has warned about a mesh without ghost cells
  bool _warned_unghosted = false;

  // The neighbourhood communicator relocate_bbox() sends points and
  // particles over, with the same processes as sources and as
  // destinations, _search_neighbours, sorted. Every process sending to
  // another is a neighbour of it, so it is one of the other's too. Kept
  // for later calls while each process sends only to its neighbours,
  // and rebuilt with more neighbours, never fewer, when one does not.
  std::optional<dolfinx::MPI::Comm> _search_comm;
  std::vector<int> _search_neighbours;
};
} // namespace leopart
