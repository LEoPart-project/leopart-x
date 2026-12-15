// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/relocate/containment.h>
#include <leopart/relocate/sentinels.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <iterator>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace leopart::relocate
{
/// Create the bounding-box trees that Particles::relocate_bbox searches,
/// and Particles::relocate (and advect::rk) for particles whose walk
/// fails: a tree of this process's owned cells, and a tree of every
/// process's cells as a whole.
///
/// Purpose. Relocation searches two trees. The global tree, of one box
/// per process around all its owned cells, gives the processes that may
/// contain a point; each of those searches its own tree, of a box per
/// owned cell, for the cells that may contain it, and tests them
/// exactly. Relocation takes the trees as arguments, and never builds
/// them itself, so that building them is the caller's explicit choice
/// and cost: once per mesh, rather than on every call.
///
/// Utility. The trees must be built in a particular way, which a
/// default dolfinx::geometry::BoundingBoxTree is not, and relocation
/// does not check:
/// - Of owned cells only. A tree that includes ghost cells, as
///   DOLFINx's does by default, lets two processes both keep a particle
///   in a cell that one owns and the other ghosts, duplicating it.
/// - Each box padded by at least containment_padding(mesh), since the
///   containment test accepts points just outside a cell. With less,
///   particles near the boundaries of cells may be lost.
/// - The global tree created from that tree, over the communicator of
///   the mesh, whose ranks relocation sends to.
/// This function builds them so. Use it unless the trees need to be
/// built otherwise, e.g. with more padding.
///
/// The trees are of the mesh as it is when they are created, and are
/// not updated when it changes: create them again after moving the
/// mesh's nodes or replacing the mesh. Relocating with trees of another
/// geometry gives wrong results.
///
/// Collective over the communicator of \p mesh, which creating the
/// global tree gathers every process's box over.
///
/// @param mesh The mesh particles are to be relocated in
/// @return The tree of the owned cells, and the global tree
template <std::floating_point T>
std::pair<dolfinx::geometry::BoundingBoxTree<T>,
          dolfinx::geometry::BoundingBoxTree<T>>
create_relocation_trees(const dolfinx::mesh::Mesh<T>& mesh)
{
  dolfinx::common::Timer timer("leopart::relocate::create_relocation_trees");
  const int tdim = mesh.topology()->dim();
  std::vector<std::int32_t> owned(
    mesh.topology()->index_map(tdim)->size_local());
  std::iota(owned.begin(), owned.end(), 0);
  dolfinx::geometry::BoundingBoxTree<T> tree(
    mesh, tdim, containment_padding(mesh),
    std::span<const std::int32_t>(owned));
  dolfinx::geometry::BoundingBoxTree<T> global_tree
    = tree.create_global_tree(mesh.comm());
  return {std::move(tree), std::move(global_tree)};
}

/// Whether the components of a point beyond a mesh's gdim, if it has
/// any, are zero, so that the point lies in the space of the mesh. On a
/// mesh of lower gdim, a point with a non-zero component beyond it is
/// outside the mesh, however small the component.
template <std::floating_point T>
bool in_gdim(std::span<const T> x, std::size_t gdim)
{
  return x.size() <= gdim
         or std::all_of(x.begin() + gdim, x.end(),
                        [](T v) { return v == T(0); });
}

/// For each point, the first of its candidate cells that contains it
/// in reference coordinates (ReferenceContainment), or NO_CELL. Points off
/// the space of a mesh of lower gdim are in no cell.
/// @pre ReferenceContainment<T>::supported(mesh)
/// @param points Points padded to 3 components, row-major
template <std::floating_point T>
std::vector<std::int32_t> containing_cells(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::graph::AdjacencyList<std::int32_t>& candidates,
  std::span<const T> points)
{
  const std::size_t gdim = mesh.geometry().dim();
  ReferenceContainment<T> containment(mesh);
  std::vector<std::int32_t> cells(points.size() / 3, NO_CELL);
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    std::span<const T> x = points.subspan(3 * i, 3);
    if (!in_gdim(x, gdim))
      continue;
    for (const std::int32_t c : candidates.links(i))
    {
      if (containment.contains(x.first(gdim), c))
      {
        cells[i] = c;
        break;
      }
    }
  }
  return cells;
}

/// For each point, the first of its candidate cells within gjk_tol of
/// it, or NO_CELL. Points off the space of a mesh of lower gdim are in no
/// cell, as in containing_cells.
/// @param points Points padded to 3 components, row-major
template <std::floating_point T>
std::vector<std::int32_t> colliding_cells_gjk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::graph::AdjacencyList<std::int32_t>& candidates,
  std::span<const T> points)
{
  const std::size_t gdim = mesh.geometry().dim();
  std::vector<std::int32_t> cells(points.size() / 3, NO_CELL);
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    if (!in_gdim(points.subspan(3 * i, 3), gdim))
      continue;
    std::array<T, 3> x;
    std::copy_n(points.begin() + 3 * i, 3, x.begin());
    // DOLFINx gives a negative cell for none
    const std::int32_t c = dolfinx::geometry::compute_first_colliding_cell(
      mesh, candidates.links(i), x, static_cast<T>(gjk_tol * gjk_tol));
    cells[i] = exists(c) ? c : NO_CELL;
  }
  return cells;
}

/// For each point, the first of the candidate cells of \p tree that
/// contains it, with relocation's containment test, or NO_CELL: the reference
/// test (containing_cells) on meshes ReferenceContainment supports, and
/// GJK (colliding_cells_gjk) on others
/// @param points Points padded to 3 components, row-major
template <std::floating_point T>
std::vector<std::int32_t> locate_in_tree(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  std::span<const T> points)
{
  const dolfinx::graph::AdjacencyList<std::int32_t> candidates
    = dolfinx::geometry::compute_collisions<T>(tree, points);
  return ReferenceContainment<T>::supported(mesh)
           ? containing_cells(mesh, candidates, points)
           : colliding_cells_gjk(mesh, candidates, points);
}

/// Result of locate_on_processes
struct ProcessCells
{
  /// Index among the neighbours of the process owning each point, the
  /// lowest rank whose cells contain it, or NO_PROCESS if none does
  std::vector<std::int32_t> neighbour;

  /// The cell of that process containing each point: its local index
  /// there plus the cell_offset that process gave, or NO_CELL
  std::vector<std::int64_t> cell;
};

/// Locate points in the owned cells of the processes whose boxes may
/// contain them: send each point to its candidate processes, which
/// search their \p tree and test the cells found (locate_in_tree), and
/// reply with the cell containing it, if any. Collective over
/// \p neighbourhood.
///
/// @param neighbourhood A neighbourhood communicator with the same
/// processes, \p neighbours, as sources and as destinations
/// @param neighbours Ranks of the neighbours in the communicator of
/// \p mesh, sorted, including every candidate process
/// @param candidates Rank of each candidate process of each point
/// @param points Points padded to 3 components, row-major
/// @param cell_offset Added to the local index of each cell this process
/// replies with, e.g. 0 for local or the first owned cell's global index
/// for global indices
/// @param timer_prefix Start of the names of the timers of the three
/// stages, the caller's own timer name
template <std::floating_point T>
ProcessCells locate_on_processes(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree, MPI_Comm neighbourhood,
  std::span<const int> neighbours,
  const dolfinx::graph::AdjacencyList<std::int32_t>& candidates,
  std::span<const T> points, std::int64_t cell_offset,
  const std::string& timer_prefix)
{
  // -----------------------------------------------------------------------
  // Send each point to its candidate processes
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer2(timer_prefix + " send points");
  const std::size_t num_neighbours = neighbours.size();
  const std::size_t num_points = points.size() / 3;
  std::span<const std::int32_t> candidate_ranks = candidates.array();
  std::span<const std::int32_t> candidate_offsets = candidates.offsets();

  // Index in neighbours of each candidate
  std::vector<int> send_counts(num_neighbours, 0);
  std::vector<int> candidate_neighbours(candidate_ranks.size());
  for (std::size_t k = 0; k < candidate_ranks.size(); ++k)
  {
    candidate_neighbours[k] = static_cast<int>(std::distance(
      neighbours.begin(),
      std::ranges::lower_bound(neighbours, candidate_ranks[k])));
    ++send_counts[candidate_neighbours[k]];
  }
  std::vector<int> send_displs(num_neighbours + 1, 0);
  std::partial_sum(send_counts.begin(), send_counts.end(),
                   send_displs.begin() + 1);

  // Entry j sent is point sent[j]
  std::vector<std::int32_t> sent(send_displs.back());
  std::vector<T> send_points(3 * sent.size());
  {
    std::vector<int> next(send_displs.begin(), send_displs.end() - 1);
    for (std::size_t i = 0; i < num_points; ++i)
    {
      for (std::int32_t k = candidate_offsets[i];
           k < candidate_offsets[i + 1]; ++k)
      {
        const int j = next[candidate_neighbours[k]]++;
        sent[j] = static_cast<std::int32_t>(i);
        std::copy_n(points.begin() + 3 * i, 3, send_points.begin() + 3 * j);
      }
    }
  }

  std::vector<int> recv_counts(num_neighbours);
  send_counts.reserve(1);
  recv_counts.reserve(1);
  MPI_Neighbor_alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                        MPI_INT, neighbourhood);
  std::vector<int> recv_displs(num_neighbours + 1, 0);
  std::partial_sum(recv_counts.begin(), recv_counts.end(),
                   recv_displs.begin() + 1);
  std::vector<T> received_points(3 * recv_displs.back());

  MPI_Datatype point_type;
  MPI_Type_contiguous(3, dolfinx::MPI::mpi_t<T>, &point_type);
  MPI_Type_commit(&point_type);
  MPI_Neighbor_alltoallv(send_points.data(), send_counts.data(),
                         send_displs.data(), point_type,
                         received_points.data(), recv_counts.data(),
                         recv_displs.data(), point_type, neighbourhood);
  MPI_Type_free(&point_type);
  std::vector<T>().swap(send_points);
  timer2.stop();
  timer2.flush();

  // -----------------------------------------------------------------------
  // Locate the received points in this process's cells
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer3(timer_prefix + " locate points");
  const std::vector<std::int32_t> found_local
    = locate_in_tree(mesh, tree, std::span<const T>(received_points));
  std::vector<std::int64_t> found(found_local.size());
  std::ranges::transform(found_local, found.begin(), [cell_offset](auto c)
                         { return exists(c) ? c + cell_offset : NO_CELL; });
  timer3.stop();
  timer3.flush();

  // -----------------------------------------------------------------------
  // Return the cell found for each point, or NO_CELL, and choose each point's
  // owner: the process of lowest rank that found it
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer4(timer_prefix + " return cells");
  std::vector<std::int64_t> replies(sent.size());
  MPI_Neighbor_alltoallv(found.data(), recv_counts.data(), recv_displs.data(),
                         MPI_INT64_T, replies.data(), send_counts.data(),
                         send_displs.data(), MPI_INT64_T, neighbourhood);

  // Replies are in order of neighbour, so of rank
  ProcessCells own{
    .neighbour = std::vector<std::int32_t>(num_points, NO_PROCESS),
    .cell = std::vector<std::int64_t>(num_points, NO_CELL)};
  for (std::size_t n = 0; n < num_neighbours; ++n)
  {
    for (int j = send_displs[n]; j < send_displs[n + 1]; ++j)
    {
      const std::int32_t i = sent[j];
      if (exists(replies[j]) and !exists(own.neighbour[i]))
      {
        own.neighbour[i] = static_cast<std::int32_t>(n);
        own.cell[i] = replies[j];
      }
    }
  }
  timer4.stop();
  timer4.flush();
  return own;
}

} // namespace leopart::relocate
