// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "utils.h"

#include <array>
#include <basix/cell.h>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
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

  /// Number of cells visited
  int steps = 0;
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
  explicit CellWalker(const dolfinx::mesh::Mesh<T>& mesh)
      : _containment(mesh),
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
  /// @param x The point, gdim components
  /// @param cell The local cell to start from. A negative cell fails the
  /// walk.
  /// @param max_steps The largest number of cells to visit
  /// @return Where the walk ended (see Walk and the class description).
  /// A failed walk has cell -1, though the point may still be in the
  /// mesh.
  Walk locate(std::span<const T> x, std::int32_t cell,
              int max_steps = max_walk_steps)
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
        return {};
      }
      cell = cells[0] == cell ? cells[1] : cells[0];
    }
    return {};
  }

private:
  ReferenceContainment<T> _containment;
  std::int32_t _num_owned_cells;
  std::int32_t _num_cells;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _c_to_f;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _f_to_c;
};

} // namespace leopart::walk
