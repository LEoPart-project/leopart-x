// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/relocate/sentinels.h>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <dolfinx/common/MPI.h>
#include <iterator>
#include <optional>
#include <span>
#include <vector>

namespace dolfinx
{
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
} // namespace dolfinx

namespace leopart::relocate
{
/// Periodic boundaries for Particles::relocate: pairs exterior facets
/// of a mesh with a translation. A particle whose walk leaves an owned
/// cell through a paired facet is moved by the facet's translation, and
/// walks on, within the same limit of relocate::max_walk_steps, from the
/// cell containing the translated facet: the cell beyond the facet's
/// partner on the other side of the domain, on any process. A particle
/// leaving through a corner crosses one facet after another.
///
/// Both sides of a periodic pair of boundaries are given: e.g. for a
/// unit square periodic in x, the facets on x = 1 with translation
/// (-1, 0), and those on x = 0 with translation (1, 0).
///
/// Only a walk crosses periodic facets. A particle that falls back to
/// the global search (Particles::relocate_bbox), e.g. after moving
/// further than a walk is allowed, or across a process boundary of a
/// mesh without ghost cells, is deleted if it is outside the mesh, as
/// without periodic facets.
///
/// Building the pairing locates each facet's midpoint, translated, in
/// the owned cells of every process, with relocation's containment test.
/// The pairing also holds the communicator Particles::relocate hands
/// particles over on: from each process to the owners of its ghost cells
/// and to the processes holding the cells its periodic facets lead to.
///
/// The pairing is of the mesh as it is when built, and is not updated
/// when it changes: build it again, with new trees, after moving the
/// mesh's nodes or replacing the mesh. Nothing checks that it is of the
/// mesh it is used with.
template <std::floating_point T>
class PeriodicFacetPairing
{
public:
  /// Pair facets of a mesh. Collective over the communicator of
  /// \p mesh. Creates the mesh's facets and the connectivities between
  /// cells and facets, if they do not exist, as relocation does.
  ///
  /// @param mesh The mesh
  /// @param tree, global_tree The relocation trees of \p mesh (see
  /// create_relocation_trees), searched for the translated midpoints.
  /// Not used afterwards.
  /// @param facets Exterior facets of \p mesh, local indices, e.g. from
  /// dolfinx::mesh::locate_entities_boundary, in any order. Only facets
  /// of owned cells are used: a walk leaving a ghost cell is continued
  /// by the cell's owner.
  /// @param translations Translation of each facet, shape
  /// `(facets.size(), gdim)`, row-major
  /// @throws std::invalid_argument if the sizes of \p facets and
  /// \p translations differ
  /// @throws std::runtime_error, on every process, if a translated
  /// midpoint is in no cell
  PeriodicFacetPairing(
    const dolfinx::mesh::Mesh<T>& mesh,
    const dolfinx::geometry::BoundingBoxTree<T>& tree,
    const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
    std::span<const std::int32_t> facets, std::span<const T> translations);

  PeriodicFacetPairing(const PeriodicFacetPairing&) = delete;
  PeriodicFacetPairing(PeriodicFacetPairing&&) = default;
  PeriodicFacetPairing& operator=(const PeriodicFacetPairing&) = delete;
  PeriodicFacetPairing& operator=(PeriodicFacetPairing&&) = default;

  /// Index of the pair of the local facet \p facet, or NO_PAIR if it is
  /// not a periodic facet of an owned cell
  std::int32_t pair(std::int32_t facet) const
  {
    auto it = std::ranges::lower_bound(_facets, facet);
    return it != _facets.end() and *it == facet
             ? static_cast<std::int32_t>(std::distance(_facets.begin(), it))
             : NO_PAIR;
  }

  /// The periodic facets of owned cells, local indices, sorted. Pair k
  /// is of facet facets()[k].
  std::span<const std::int32_t> facets() const { return _facets; }

  /// Translation of pair \p k's facet, gdim components
  std::span<const T> translation(std::int32_t k) const
  {
    return std::span<const T>(_translations.data() + k * _gdim, _gdim);
  }

  /// The local cell a particle crossing pair \p k's facet walks on from,
  /// if this process owns it, and otherwise NO_CELL
  std::int32_t cell(std::int32_t k) const { return _cells[k]; }

  /// Global index of the cell a particle crossing pair \p k's facet
  /// walks on from
  std::int64_t global_cell(std::int32_t k) const { return _global_cells[k]; }

  /// Index in destination_ranks() of the process owning the cell a
  /// particle crossing pair \p k's facet walks on from, if it is another
  /// process, and otherwise NO_PROCESS
  int destination_index(std::int32_t k) const { return _destination_index[k]; }

  /// The processes particles are handed over to: the owners of the
  /// mesh's ghost cells and the processes periodic facets lead to,
  /// sorted. Empty on one process.
  std::span<const int> destination_ranks() const { return _destination_ranks; }

  /// The neighbourhood communicator particles are handed over on, with
  /// destination_ranks() as its destinations, or MPI_COMM_NULL on one
  /// process
  MPI_Comm comm() const { return _comm ? _comm->comm() : MPI_COMM_NULL; }

private:
  /// Set _facets and _translations: those of \p facets a walk can leave
  /// the owned cells through, sorted, each with its translation
  void filter_facets(const dolfinx::mesh::Mesh<T>& mesh,
                     std::span<const std::int32_t> facets,
                     std::span<const T> translations);

  /// Locate the translated midpoint of each of _facets in the owned
  /// cells of every process, and set _global_cells. Collective.
  /// @return Rank of the process owning the cell found for each, the
  /// lowest if several do
  /// @throws std::runtime_error, on every process, if a midpoint is in
  /// no cell
  std::vector<int>
  locate_midpoints(const dolfinx::mesh::Mesh<T>& mesh,
                   const dolfinx::geometry::BoundingBoxTree<T>& tree,
                   const dolfinx::geometry::BoundingBoxTree<T>& global_tree);

  /// Set _cells, and on more than one process create the hand-over
  /// communicator, setting _destination_index, _destination_ranks and
  /// _comm. Collective.
  /// @param owners Rank of the process owning each pair's cell, from
  /// locate_midpoints
  void create_handover(const dolfinx::mesh::Mesh<T>& mesh,
                       std::span<const int> owners);

  std::size_t _gdim;
  std::vector<std::int32_t> _facets;
  std::vector<T> _translations;
  std::vector<std::int32_t> _cells;
  std::vector<std::int64_t> _global_cells;
  std::vector<int> _destination_index;
  std::vector<int> _destination_ranks;
  std::optional<dolfinx::MPI::Comm> _comm;
};

} // namespace leopart::relocate
