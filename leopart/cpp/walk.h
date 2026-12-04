// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "utils.h"

#include <algorithm>
#include <array>
#include <basix/cell.h>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace leopart::walk
{
namespace md = dolfinx::md;

/// Tolerance of the containment test in reference coordinates: a point
/// is in a cell if its reference coordinates are within this distance of
/// every facet of the reference cell. It is relative to the cell's size,
/// unlike dolfinx::geometry::compute_colliding_cells' absolute distance
/// of 1e-6. Every relocation uses it, walking or searching bounding
/// boxes, on the meshes ReferenceContainment supports.
constexpr double reference_tol = 1.0e-6;

/// Largest number of cells a walk visits before giving up. A time step
/// within the CFL limit moves a particle about a cell at most, which a
/// walk crosses in a few steps, even through the several simplices
/// around an edge or vertex. The limit also bounds a walk that cycles,
/// which a walk through the most violated facet can on some meshes, and
/// the cost of a walk that cannot succeed, which falls back to the
/// global search. A walk handed over to another process continues with
/// what is left of the limit.
constexpr int max_walk_steps = 16;

/// Result of CellWalker::locate
struct Walk
{
  /// The cell containing the point, if found. Otherwise the ghost cell
  /// the walk left the local cells from, if it did, and else -1.
  std::int32_t cell = -1;

  /// Whether the point is in cell
  bool found = false;

  /// Whether the walk crossed a periodic facet, and so translated the
  /// point, even if it then failed
  bool translated = false;

  /// Number of cells visited
  int steps = 0;

  /// If the walk crossed a periodic facet (see PeriodicFacetPairing)
  /// into a cell of another process, and stopped so that process can
  /// continue it, the index of the facet's pair. Otherwise -1.
  std::int32_t pair = -1;
};

/// Tests whether points are in cells of a mesh, in the cells' reference
/// coordinates: a point is in a cell if, pulled back to the reference
/// cell, it is within reference_tol of every reference facet.
///
/// The pull-back uses coordinates relative to the cell's first node, so
/// that its rounding is at the scale of the cell rather than of the
/// coordinates (see utils::cell_nodes_relative_to_first). Otherwise, in
/// float32, on fine meshes or far from the origin, the test can misjudge
/// which side of a facet the point is on. On a non-affine cell the error
/// still grows with how far the point is outside the cell, so in float32
/// a pull-back from around ten cells away may not converge, and the
/// point is taken to be outside.
///
/// Consecutive tests in the same cell reuse its geometry, so testing
/// points in the order of their cells is fastest.
template <std::floating_point T>
class ReferenceContainment
{
public:
  /// Whether the test applies to the mesh: one cell type, with the
  /// topological and geometric dimensions equal. Elsewhere a point
  /// within tolerance of a cell's reference coordinates could be far
  /// from the cell.
  static bool supported(const dolfinx::mesh::Mesh<T>& mesh)
  {
    return mesh.geometry().cmaps().size() == 1
           and mesh.topology()->cell_types().size() == 1
           and mesh.topology()->dim() == mesh.geometry().dim();
  }

  /// Padding of the bounding boxes of a supported mesh's cells within
  /// which every point the test accepts in the cell lies, so that a
  /// search of the padded boxes finds every cell that may contain a
  /// point. Relative to the largest cell on this process, like the
  /// tolerance.
  ///
  /// A point accepted in a cell is within 4 reference_tol of the
  /// reference cell (near the vertices of the reference tetrahedron
  /// other than its origin; less on other cells), so on an affine cell
  /// within 4 reference_tol |J| of the cell. |J| is at most sqrt(tdim)
  /// times the longest edge, which is at most the diagonal of the
  /// cell's bounding box. The factor of 16 leaves room for non-affine
  /// cells, whose Jacobian varies.
  static T padding(const dolfinx::mesh::Mesh<T>& mesh)
  {
    const std::size_t gdim = mesh.geometry().dim();
    std::span<const T> x_g = mesh.geometry().x();
    auto x_dofmap = mesh.geometry().dofmaps().front();
    const std::int32_t num_cells
      = mesh.topology()->index_map(mesh.topology()->dim())->size_local();
    T diag2 = 0;
    for (std::int32_t c = 0; c < num_cells; ++c)
    {
      std::array<T, 3> lo, hi;
      lo.fill(std::numeric_limits<T>::max());
      hi.fill(std::numeric_limits<T>::lowest());
      for (std::size_t n = 0; n < x_dofmap.extent(1); ++n)
      {
        const std::size_t pos = 3 * x_dofmap(c, n);
        for (std::size_t j = 0; j < gdim; ++j)
        {
          lo[j] = std::min(lo[j], x_g[pos + j]);
          hi[j] = std::max(hi[j], x_g[pos + j]);
        }
      }
      T d2 = 0;
      for (std::size_t j = 0; j < gdim; ++j)
        d2 += (hi[j] - lo[j]) * (hi[j] - lo[j]);
      diag2 = std::max(diag2, d2);
    }
    return static_cast<T>(16 * reference_tol) * std::sqrt(diag2);
  }

  /// @pre supported(mesh)
  explicit ReferenceContainment(const dolfinx::mesh::Mesh<T>& mesh)
      : _cmap(mesh.geometry().cmaps().front()),
        _x_dofmap(mesh.geometry().dofmaps().front()),
        _x_g(mesh.geometry().x()), _gdim(mesh.geometry().dim()),
        _tdim(mesh.topology()->dim()), _coords_b(_cmap.dim() * _gdim)
  {
    if (!supported(mesh))
      throw std::invalid_argument(
        "Mesh not supported by ReferenceContainment");

    // Reference facets as planes n . X = n . v, with unit outward
    // normal n and v a vertex of the facet. Local facet f of a cell is
    // reference facet f.
    const basix::cell::type ctype = dolfinx::mesh::cell_type_to_basix_type(
      mesh.topology()->cell_type());
    const auto [normals, nshape]
      = basix::cell::facet_outward_normals<double>(ctype);
    const auto [vertices, vshape] = basix::cell::geometry<double>(ctype);
    const std::vector<std::vector<int>> facets
      = basix::cell::topology(ctype)[_tdim - 1];
    _num_facets = facets.size();
    _normals.resize(_num_facets * _tdim);
    _offsets.resize(_num_facets);
    for (std::size_t f = 0; f < _num_facets; ++f)
    {
      double norm = 0;
      for (std::size_t i = 0; i < _tdim; ++i)
        norm += normals[f * nshape[1] + i] * normals[f * nshape[1] + i];
      norm = std::sqrt(norm);
      double offset = 0;
      for (std::size_t i = 0; i < _tdim; ++i)
      {
        _normals[f * _tdim + i] = normals[f * nshape[1] + i] / norm;
        offset += _normals[f * _tdim + i]
                  * vertices[facets[f][0] * vshape[1] + i];
      }
      _offsets[f] = offset;
    }

    if (_cmap.is_affine())
    {
      // Derivatives of the geometry basis, constant on an affine cell
      // phi has shape (tdim + 1, 1, number of geometry nodes, 1): the
      // basis, then its derivative in each reference direction
      const std::array<std::size_t, 4> shape = _cmap.tabulate_shape(1, 1);
      std::vector<T> phi(shape[0] * shape[1] * shape[2] * shape[3]);
      _cmap.tabulate(1, std::vector<T>(_tdim, 0), {1, _tdim}, phi);
      const std::size_t num_nodes = shape[2];
      _dphi0.resize(_tdim * num_nodes);
      for (std::size_t i = 0; i < _tdim; ++i)
        for (std::size_t j = 0; j < num_nodes; ++j)
          _dphi0[i * num_nodes + j] = phi[((i + 1) * num_nodes + j) * shape[3]];
    }
  }

  /// Where a point lies relative to a cell
  struct Position
  {
    /// Whether the point is in the cell
    bool inside = false;

    /// If not inside, the local facet of the cell the point is furthest
    /// beyond, or -1 if there is none: the pull-back failed or gave NaN
    int exit = -1;
  };

  /// Where the point \p x, gdim components, lies relative to the local
  /// cell \p cell
  ///
  /// Always inlined: called from CellWalker::locate's loop, it was
  /// otherwise not inlined there, and the small-step walk took 10-15%
  /// longer than with the test written in the loop.
  [[gnu::always_inline]] Position locate(std::span<const T> x,
                                         std::int32_t cell)
  {
    std::array<T, 3> X;
    if (!pull_back(cell, x, X))
      return {};

    // Signed distance of X beyond each reference facet. The point is
    // inside if no distance exceeds the tolerance, and otherwise
    // leaves through the facet it is furthest beyond. A NaN distance
    // is neither inside nor an exit.
    bool inside = true;
    int exit = -1;
    double furthest = reference_tol;
    for (std::size_t f = 0; f < _num_facets; ++f)
    {
      double d = -_offsets[f];
      for (std::size_t i = 0; i < _tdim; ++i)
        d += _normals[f * _tdim + i] * X[i];
      inside = inside and d <= reference_tol;
      if (d > furthest)
      {
        furthest = d;
        exit = static_cast<int>(f);
      }
    }
    return {.inside = inside, .exit = inside ? -1 : exit};
  }

  /// Whether the point \p x, gdim components, is in the local cell
  /// \p cell
  bool contains(std::span<const T> x, std::int32_t cell)
  {
    return locate(x, cell).inside;
  }

  /// How far the point \p x, gdim components, lies beyond the local cell
  /// \p cell, in the cell's reference coordinates: the largest signed
  /// distance of its pull-back beyond a reference facet. At most
  /// reference_tol if contains(x, cell), and negative inside the cell
  /// away from its facets. Infinite if the pull-back fails or gives NaN.
  double distance_beyond(std::span<const T> x, std::int32_t cell)
  {
    std::array<T, 3> X;
    if (!pull_back(cell, x, X))
      return std::numeric_limits<double>::infinity();
    double furthest = std::numeric_limits<double>::lowest();
    for (std::size_t f = 0; f < _num_facets; ++f)
    {
      double d = -_offsets[f];
      for (std::size_t i = 0; i < _tdim; ++i)
        d += _normals[f * _tdim + i] * X[i];
      if (std::isnan(d))
        return std::numeric_limits<double>::infinity();
      furthest = std::max(furthest, d);
    }
    return furthest;
  }

private:
  /// Reference coordinates X of the point x in a local cell
  /// @return false if a non-affine pull-back did not converge
  bool pull_back(std::int32_t cell, std::span<const T> x,
                 std::array<T, 3>& X)
  {
    using mdspan2_t = md::mdspan<T, md::dextents<std::size_t, 2>>;
    using cmdspan2_t = md::mdspan<const T, md::dextents<std::size_t, 2>>;
    if (cell != _cell)
      load_cell(cell);

    // The point relative to the cell's first node
    std::array<T, 3> dx{};
    for (std::size_t j = 0; j < _gdim; ++j)
      dx[j] = x[j] - _origin[j];

    if (_cmap.is_affine())
    {
      // X = K (x - x0)
      for (std::size_t i = 0; i < _tdim; ++i)
      {
        T Xi = 0;
        for (std::size_t j = 0; j < _gdim; ++j)
          Xi += _K[i * _gdim + j] * dx[j];
        X[i] = Xi;
      }
      return true;
    }

    try
    {
      _cmap.pull_back_nonaffine(
        mdspan2_t(X.data(), 1, _tdim), cmdspan2_t(dx.data(), 1, _gdim),
        cmdspan2_t(_coords_b.data(), _cmap.dim(), _gdim),
        leopart::utils::newton_tol<T>(), 15);
    }
    catch (const std::runtime_error&)
    {
      return false;
    }
    return true;
  }

  /// Gather a cell's geometry nodes, relative to its first node, and on
  /// an affine cell compute the inverse of its Jacobian
  void load_cell(std::int32_t cell)
  {
    using mdspan2_t = md::mdspan<T, md::dextents<std::size_t, 2>>;
    using cmdspan2_t = md::mdspan<const T, md::dextents<std::size_t, 2>>;
    _origin = utils::cell_nodes_relative_to_first<T>(_x_g, _x_dofmap, cell,
                                                     _gdim, _coords_b);
    _cell = cell;

    if (_cmap.is_affine())
    {
      std::array<T, 9> J_b{};
      mdspan2_t J(J_b.data(), _gdim, _tdim);
      dolfinx::fem::CoordinateElement<T>::compute_jacobian(
        cmdspan2_t(_dphi0.data(), _tdim, _cmap.dim()),
        cmdspan2_t(_coords_b.data(), _cmap.dim(), _gdim), J);
      dolfinx::fem::CoordinateElement<T>::compute_jacobian_inverse(
        J, mdspan2_t(_K.data(), _tdim, _gdim));
    }
  }

  const dolfinx::fem::CoordinateElement<T>& _cmap;
  md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> _x_dofmap;
  std::span<const T> _x_g;
  std::size_t _gdim;
  std::size_t _tdim;

  // Reference facet f is the plane _normals[f] . X = _offsets[f]
  std::size_t _num_facets = 0;
  std::vector<double> _normals;
  std::vector<double> _offsets;

  // Derivatives of the geometry basis on an affine cell, shape
  // (tdim, number of geometry nodes)
  std::vector<T> _dphi0;

  // The cell whose geometry is loaded: its first node, its nodes
  // relative to the first, shape (number of geometry nodes, gdim), and
  // on an affine cell the inverse of its Jacobian, shape (tdim, gdim)
  std::int32_t _cell = -1;
  std::array<T, 3> _origin{};
  std::vector<T> _coords_b;
  std::array<T, 9> _K{};
};

/// Distance within which a point is in a cell, on meshes
/// ReferenceContainment does not support, as in
/// dolfinx::geometry::compute_colliding_cells
constexpr double gjk_tol = 1.0e-6;

/// The least padding of the bounding boxes of a mesh's cells in a
/// dolfinx::geometry::BoundingBoxTree that Particles::relocate_bbox
/// searches: the distance from a cell within which relocation's
/// containment test may accept a point. On meshes ReferenceContainment
/// supports, relative to the largest cell on this process (see
/// ReferenceContainment::padding), and otherwise gjk_tol. A tree padded
/// by less may miss particles near the boundaries of cells. Not
/// collective; computed from every owned cell's nodes.
template <std::floating_point T>
T containment_padding(const dolfinx::mesh::Mesh<T>& mesh)
{
  return ReferenceContainment<T>::supported(mesh)
           ? ReferenceContainment<T>::padding(mesh)
           : static_cast<T>(gjk_tol);
}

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
  dolfinx::common::Timer timer("leopart::walk::create_relocation_trees");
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
/// in reference coordinates (ReferenceContainment), or -1. Points off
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
  std::vector<std::int32_t> cells(points.size() / 3, -1);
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
/// it, or -1. Points off the space of a mesh of lower gdim are in no
/// cell, as in containing_cells.
/// @param points Points padded to 3 components, row-major
template <std::floating_point T>
std::vector<std::int32_t> colliding_cells_gjk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::graph::AdjacencyList<std::int32_t>& candidates,
  std::span<const T> points)
{
  const std::size_t gdim = mesh.geometry().dim();
  std::vector<std::int32_t> cells(points.size() / 3, -1);
  for (std::size_t i = 0; i < cells.size(); ++i)
  {
    if (!in_gdim(points.subspan(3 * i, 3), gdim))
      continue;
    std::array<T, 3> x;
    std::copy_n(points.begin() + 3 * i, 3, x.begin());
    cells[i] = dolfinx::geometry::compute_first_colliding_cell(
      mesh, candidates.links(i), x, static_cast<T>(gjk_tol * gjk_tol));
  }
  return cells;
}

/// For each point, the first of the candidate cells of \p tree that
/// contains it, with relocation's containment test, or -1: the reference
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
  /// lowest rank whose cells contain it, or -1 if none does
  std::vector<std::int32_t> neighbour;

  /// The cell of that process containing each point: its local index
  /// there plus the cell_offset that process gave, or -1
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
                         { return c >= 0 ? c + cell_offset : -1; });
  timer3.stop();
  timer3.flush();

  // -----------------------------------------------------------------------
  // Return the cell found for each point, or -1, and choose each point's
  // owner: the process of lowest rank that found it
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer4(timer_prefix + " return cells");
  std::vector<std::int64_t> replies(sent.size());
  MPI_Neighbor_alltoallv(found.data(), recv_counts.data(), recv_displs.data(),
                         MPI_INT64_T, replies.data(), send_counts.data(),
                         send_displs.data(), MPI_INT64_T, neighbourhood);

  // Replies are in order of neighbour, so of rank
  ProcessCells own{.neighbour = std::vector<std::int32_t>(num_points, -1),
                   .cell = std::vector<std::int64_t>(num_points, -1)};
  for (std::size_t n = 0; n < num_neighbours; ++n)
  {
    for (int j = send_displs[n]; j < send_displs[n + 1]; ++j)
    {
      const std::int32_t i = sent[j];
      if (replies[j] >= 0 and own.neighbour[i] < 0)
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

/// Periodic boundaries for Particles::relocate: pairs exterior facets
/// of a mesh with a translation. A particle whose walk leaves an owned
/// cell through a paired facet is moved by the facet's translation, and
/// walks on, within the same limit of walk::max_walk_steps, from the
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
    std::span<const std::int32_t> facets, std::span<const T> translations)
      : _gdim(mesh.geometry().dim())
  {
    dolfinx::common::Timer timer("leopart::walk::PeriodicFacetPairing");
    if (translations.size() != facets.size() * _gdim)
      throw std::invalid_argument(
        "Number of periodic facets and translations differ");

    const int tdim = mesh.topology()->dim();
    {
      // Creating facets is collective
      std::shared_ptr<dolfinx::mesh::Topology> topology
        = mesh.topology_mutable();
      topology->create_entities(tdim - 1);
      topology->create_connectivity(tdim - 1, tdim);
      topology->create_connectivity(tdim, tdim - 1);
    }
    const std::shared_ptr<const dolfinx::common::IndexMap> cell_map
      = mesh.topology()->index_map(tdim);
    const std::int32_t num_owned_cells = cell_map->size_local();
    const std::int64_t first_cell = cell_map->local_range()[0];
    auto f_to_c = mesh.topology()->connectivity(tdim - 1, tdim);

    // The facets a walk can leave the owned cells through, sorted
    std::vector<std::size_t> kept;
    for (std::size_t i = 0; i < facets.size(); ++i)
    {
      std::span<const std::int32_t> cells = f_to_c->links(facets[i]);
      if (cells.size() == 1 and cells.front() < num_owned_cells)
        kept.push_back(i);
    }
    std::ranges::sort(kept, {}, [&facets](std::size_t i) { return facets[i]; });
    _facets.resize(kept.size());
    _translations.resize(kept.size() * _gdim);
    for (std::size_t k = 0; k < kept.size(); ++k)
    {
      _facets[k] = facets[kept[k]];
      std::copy_n(translations.begin() + kept[k] * _gdim, _gdim,
                  _translations.begin() + k * _gdim);
    }

    // The translated midpoints, padded to 3 components
    std::vector<T> points
      = dolfinx::mesh::compute_midpoints(mesh, tdim - 1, _facets);
    for (std::size_t k = 0; k < _facets.size(); ++k)
      for (std::size_t j = 0; j < _gdim; ++j)
        points[3 * k + j] += _translations[k * _gdim + j];

    // The process and cell containing each, the lowest rank's if several
    MPI_Comm comm = mesh.comm();
    const int rank = dolfinx::MPI::rank(comm);
    const bool parallel = dolfinx::MPI::size(comm) > 1;
    std::vector<int> owner(_facets.size(), -1);
    _global_cells.assign(_facets.size(), -1);
    if (!parallel)
    {
      const std::vector<std::int32_t> found
        = locate_in_tree(mesh, tree, std::span<const T>(points));
      for (std::size_t k = 0; k < found.size(); ++k)
      {
        if (found[k] >= 0)
        {
          owner[k] = rank;
          _global_cells[k] = found[k];
        }
      }
    }
    else
    {
      const dolfinx::graph::AdjacencyList<std::int32_t> candidates
        = dolfinx::geometry::compute_collisions(global_tree,
                                                std::span<const T>(points));
      std::vector<int> out_ranks(candidates.array().begin(),
                                 candidates.array().end());
      std::ranges::sort(out_ranks);
      out_ranks.erase(std::ranges::unique(out_ranks).begin(),
                      out_ranks.end());
      std::vector<int> in_ranks
        = dolfinx::MPI::compute_graph_edges_nbx(comm, out_ranks);
      std::ranges::sort(in_ranks);
      std::vector<int> neighbours;
      std::ranges::set_union(out_ranks, in_ranks,
                             std::back_inserter(neighbours));

      MPI_Comm neighbourhood;
      MPI_Dist_graph_create_adjacent(
        comm, neighbours.size(), neighbours.data(), MPI_UNWEIGHTED,
        neighbours.size(), neighbours.data(), MPI_UNWEIGHTED, MPI_INFO_NULL,
        false, &neighbourhood);
      const dolfinx::MPI::Comm search_comm(neighbourhood, false);
      const ProcessCells found = locate_on_processes(
        mesh, tree, search_comm.comm(), std::span<const int>(neighbours),
        candidates, std::span<const T>(points), first_cell,
        "leopart::walk::PeriodicFacetPairing");
      for (std::size_t k = 0; k < _facets.size(); ++k)
      {
        if (found.neighbour[k] >= 0)
        {
          owner[k] = neighbours[found.neighbour[k]];
          _global_cells[k] = found.cell[k];
        }
      }
    }

    int missing = std::ranges::any_of(owner, [](int r) { return r < 0; });
    if (parallel)
      MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX, comm);
    if (missing)
      throw std::runtime_error(
        "A periodic facet's translated midpoint is in no cell of the mesh");

    // Pairs leading to this process continue the walk in the local cell;
    // others hand the particle over to the process holding the cell
    std::vector<int> remote;
    _cells.assign(_facets.size(), -1);
    for (std::size_t k = 0; k < _facets.size(); ++k)
    {
      if (owner[k] == rank)
        _cells[k] = static_cast<std::int32_t>(_global_cells[k] - first_cell);
      else
        remote.push_back(owner[k]);
    }
    std::ranges::sort(remote);
    remote.erase(std::ranges::unique(remote).begin(), remote.end());
    _destination.assign(_facets.size(), -1);
    if (!parallel)
      return;

    // Hand-over: to the owners of ghost cells and the processes periodic
    // facets lead to, and from those ghosting this process's cells and
    // those whose periodic facets lead here
    std::span<const int> ghost_dest = cell_map->src();
    std::ranges::set_union(ghost_dest, remote,
                           std::back_inserter(_destinations));
    std::vector<int> remote_src
      = dolfinx::MPI::compute_graph_edges_nbx(comm, remote);
    std::ranges::sort(remote_src);
    std::vector<int> sources;
    std::ranges::set_union(cell_map->dest(), remote_src,
                           std::back_inserter(sources));
    MPI_Comm handover;
    MPI_Dist_graph_create_adjacent(
      comm, sources.size(), sources.data(), MPI_UNWEIGHTED,
      _destinations.size(), _destinations.data(), MPI_UNWEIGHTED,
      MPI_INFO_NULL, false, &handover);
    _comm.emplace(handover, false);

    for (std::size_t k = 0; k < _facets.size(); ++k)
    {
      if (owner[k] != rank)
      {
        _destination[k] = static_cast<int>(std::distance(
          _destinations.begin(),
          std::ranges::lower_bound(_destinations, owner[k])));
      }
    }
  }

  PeriodicFacetPairing(const PeriodicFacetPairing&) = delete;
  PeriodicFacetPairing(PeriodicFacetPairing&&) = default;
  PeriodicFacetPairing& operator=(const PeriodicFacetPairing&) = delete;
  PeriodicFacetPairing& operator=(PeriodicFacetPairing&&) = default;

  /// Index of the pair of the local facet \p facet, or -1 if it is not a
  /// periodic facet of an owned cell
  std::int32_t pair(std::int32_t facet) const
  {
    auto it = std::ranges::lower_bound(_facets, facet);
    return it != _facets.end() and *it == facet
             ? static_cast<std::int32_t>(std::distance(_facets.begin(), it))
             : -1;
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
  /// if this process owns it, and otherwise -1
  std::int32_t cell(std::int32_t k) const { return _cells[k]; }

  /// Global index of the cell a particle crossing pair \p k's facet
  /// walks on from
  std::int64_t global_cell(std::int32_t k) const { return _global_cells[k]; }

  /// Index in destinations() of the process owning the cell a particle
  /// crossing pair \p k's facet walks on from, if it is another process,
  /// and otherwise -1
  int destination(std::int32_t k) const { return _destination[k]; }

  /// The processes particles are handed over to: the owners of the
  /// mesh's ghost cells and the processes periodic facets lead to,
  /// sorted. Empty on one process.
  std::span<const int> destinations() const { return _destinations; }

  /// The neighbourhood communicator particles are handed over on, with
  /// destinations() as its destinations, or MPI_COMM_NULL on one process
  MPI_Comm comm() const { return _comm ? _comm->comm() : MPI_COMM_NULL; }

private:
  std::size_t _gdim;
  std::vector<std::int32_t> _facets;
  std::vector<T> _translations;
  std::vector<std::int32_t> _cells;
  std::vector<std::int64_t> _global_cells;
  std::vector<int> _destination;
  std::vector<int> _destinations;
  std::optional<dolfinx::MPI::Comm> _comm;
};

/// Locates points in the local cells of a mesh, owned and ghost, by
/// walking from a given cell to its neighbours, through the facet the
/// point lies beyond, until a cell contains the point.
///
/// Each step tests the point against the current cell in reference
/// coordinates (see ReferenceContainment). The walk passes through
/// ghost cells as through owned ones, so the cell found may be a ghost,
/// which another process owns. A walk that would leave the local cells
/// through a facet of a ghost cell stops there, unfound, so that the
/// ghost cell's owner can continue it. The walk fails, so that the
/// caller can fall back to a global search, if it would leave the local
/// cells through a facet of an owned cell: an exterior facet, or on a
/// mesh without ghost cells a facet on the process boundary. It also
/// fails if a non-affine pull-back does not converge, or after the
/// given number of cells.
///
/// With a PeriodicFacetPairing, a walk leaving an owned cell through a
/// periodic facet translates the point and goes on from the paired
/// cell, or, if another process holds that cell, stops for it to go on
/// (see Walk::pair).
///
/// Consecutive calls from the same cell reuse its geometry, so
/// locating points in the order of their cells is fastest.
template <std::floating_point T>
class CellWalker
{
public:
  /// Whether CellWalker supports the mesh (see
  /// ReferenceContainment::supported)
  static bool supported(const dolfinx::mesh::Mesh<T>& mesh)
  {
    return ReferenceContainment<T>::supported(mesh);
  }

  /// @pre supported(mesh), and the mesh's facet-to-cell and
  /// cell-to-facet connectivities exist
  /// @param periodic Periodic facets of \p mesh, or nullptr for none.
  /// Referenced, not copied.
  explicit CellWalker(const dolfinx::mesh::Mesh<T>& mesh,
                      const PeriodicFacetPairing<T>* periodic = nullptr)
      : _containment(mesh), _periodic(periodic),
        _num_owned_cells(mesh.topology()
                           ->index_map(mesh.topology()->dim())
                           ->size_local()),
        _num_cells(_num_owned_cells
                   + mesh.topology()
                       ->index_map(mesh.topology()->dim())
                       ->num_ghosts()),
        _c_to_f(mesh.topology()->connectivity(mesh.topology()->dim(),
                                              mesh.topology()->dim() - 1)),
        _f_to_c(mesh.topology()->connectivity(mesh.topology()->dim() - 1,
                                              mesh.topology()->dim()))
  {
    if (!_c_to_f or !_f_to_c)
      throw std::runtime_error(
        "CellWalker needs the mesh's cell-facet connectivities");
  }

  /// Walk from \p cell to the cell containing a point
  ///
  /// @param x The point, gdim components, translated in place when the
  /// walk crosses a periodic facet
  /// @param cell The local cell to start from. A negative cell fails the
  /// walk.
  /// @param max_steps The largest number of cells to visit
  /// @return Where the walk ended (see Walk and the class description).
  /// A failed walk has cell -1, though the point may still be in the
  /// mesh.
  Walk locate(std::span<T> x, std::int32_t cell,
              int max_steps = max_walk_steps)
  {
    return _periodic ? locate_periodic(x, cell, max_steps)
                     : walk_cells(x, cell, max_steps);
  }

  /// The sum of the translations of the periodic facets crossed by the
  /// last walk that crossed any (one whose Walk is `translated`), gdim
  /// components and zeros. This, rather than the rounded change of the
  /// point, is what moves anything else with the particle.
  std::span<const T, 3> translation() const { return _translation; }

private:
  /// The walk of locate(), not crossing periodic facets. A walk failing
  /// at an exterior facet of an owned cell sets _exit_facet to it, and
  /// counts the cells it visited in steps.
  [[gnu::always_inline]] Walk walk_cells(std::span<const T> x,
                                         std::int32_t cell, int max_steps)
  {
    for (int step = 0; step < max_steps; ++step)
    {
      if (cell < 0 or cell >= _num_cells)
        return {};
      const auto [inside, exit] = _containment.locate(x, cell);
      if (inside)
        return {.cell = cell, .found = true, .steps = step + 1};
      if (exit < 0)
        return {};

      // A facet with one local cell is exterior, on the process
      // boundary, or on the outside of the ghost cells. Beyond a ghost
      // cell, its owner can continue the walk.
      const std::int32_t facet = _c_to_f->links(cell)[exit];
      std::span<const std::int32_t> cells = _f_to_c->links(facet);
      if (cells.size() != 2)
      {
        if (cell >= _num_owned_cells)
          return {.cell = cell, .found = false, .steps = step + 1};
        _exit_facet = facet;
        return {.steps = step + 1};
      }
      cell = cells[0] == cell ? cells[1] : cells[0];
    }
    return {};
  }

  /// The walk of locate() with periodic facets: walk_cells, and on
  /// leaving an owned cell through a periodic facet, translate the point
  /// and walk on from the paired cell, unless another process holds it.
  ///
  /// Out of line, so that walks without periodic facets run walk_cells
  /// inlined, with no call in its loop: with the crossing in the loop,
  /// the walk was not inlined into Particles::relocate, and took 2%
  /// longer on tetrahedra.
  [[gnu::noinline]] Walk locate_periodic(std::span<T> x, std::int32_t cell,
                                         int max_steps)
  {
    int steps = 0;
    bool translated = false;
    for (;;)
    {
      _exit_facet = -1;
      Walk w = walk_cells(x, cell, max_steps - steps);
      w.steps += steps;
      w.translated = translated;
      if (w.found or w.cell >= 0 or _exit_facet < 0)
        return w;
      const std::int32_t pair = _periodic->pair(_exit_facet);
      if (pair < 0)
        return w;

      std::span<const T> t = _periodic->translation(pair);
      if (!translated)
        _translation.fill(T(0));
      for (std::size_t j = 0; j < t.size(); ++j)
      {
        x[j] += t[j];
        _translation[j] += t[j];
      }
      translated = true;
      steps = w.steps;
      cell = _periodic->cell(pair);
      if (cell < 0)
      {
        return {.found = false, .translated = true, .steps = steps,
                .pair = pair};
      }
    }
  }

  ReferenceContainment<T> _containment;
  const PeriodicFacetPairing<T>* _periodic;

  // See translation()
  std::array<T, 3> _translation{};

  // The facet the last walk_cells failed at, if exterior to an owned
  // cell
  std::int32_t _exit_facet = -1;
  std::int32_t _num_owned_cells;
  std::int32_t _num_cells;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _c_to_f;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _f_to_c;
};

} // namespace leopart::walk
