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
#include <span>
#include <stdexcept>
#include <vector>

namespace leopart::walk
{
namespace md = dolfinx::md;

/// Tolerance of the containment test in reference coordinates: a point
/// is in a cell if its reference coordinates are within this distance of
/// the reference cell. It is relative to the cell's size, unlike
/// dolfinx::geometry::compute_colliding_cells' absolute distance of 1e-6.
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

/// Locates points in the local cells of a mesh, owned and ghost, by
/// walking from a given cell to its neighbours, through the facet the
/// point lies beyond, until a cell contains the point.
///
/// Each step pulls the point back to the reference coordinates of the
/// current cell, where containment is a test against the reference
/// cell's facets, using reference_tol. The walk passes through ghost
/// cells as through owned ones, so the cell found may be a ghost, which
/// another process owns. A walk that would leave the local cells
/// through a facet of a ghost cell stops there, unfound, so that the
/// ghost cell's owner can continue it. The walk fails, so that the
/// caller can fall back to a global search, if it would leave the local
/// cells through a facet of an owned cell: an exterior facet, or on a
/// mesh without ghost cells a facet on the process boundary. It also
/// fails if a non-affine pull-back does not converge, or after the
/// given number of cells.
///
/// The pull-back uses coordinates relative to the cell's first node.
/// Tabulated basis values are not exact, and multiplying them by
/// absolute coordinates scales their error by the cell's distance from
/// the origin in cell widths. In float32, on fine meshes or far from the
/// origin, that is enough to misjudge which side of a facet the point
/// is on. Relative coordinates keep the error at the scale of the cell.
/// On a non-affine cell the error still grows with how far the point is
/// outside the cell, so in float32 a pull-back from around ten cells
/// away may not converge, and the walk fails.
///
/// Consecutive calls from the same cell reuse its geometry, so
/// locating points in the order of their cells is fastest.
template <std::floating_point T>
class CellWalker
{
public:
  /// Whether CellWalker supports the mesh: one cell type, with the
  /// topological and geometric dimensions equal. Elsewhere a point
  /// within tolerance of a cell's reference coordinates could be far
  /// from the cell.
  static bool supported(const dolfinx::mesh::Mesh<T>& mesh)
  {
    return mesh.geometry().cmaps().size() == 1
           and mesh.topology()->cell_types().size() == 1
           and mesh.topology()->dim() == mesh.geometry().dim();
  }

  /// @pre supported(mesh), and the mesh's facet-to-cell and
  /// cell-to-facet connectivities exist
  explicit CellWalker(const dolfinx::mesh::Mesh<T>& mesh)
      : _cmap(mesh.geometry().cmaps().front()),
        _x_dofmap(mesh.geometry().dofmaps().front()),
        _x_g(mesh.geometry().x()), _gdim(mesh.geometry().dim()),
        _tdim(mesh.topology()->dim()),
        _num_owned_cells(
          mesh.topology()->index_map(_tdim)->size_local()),
        _num_cells(_num_owned_cells
                   + mesh.topology()->index_map(_tdim)->num_ghosts()),
        _c_to_f(mesh.topology()->connectivity(_tdim, _tdim - 1)),
        _f_to_c(mesh.topology()->connectivity(_tdim - 1, _tdim)),
        _coords_b(_cmap.dim() * _gdim)
  {
    if (!supported(mesh))
      throw std::invalid_argument("Mesh not supported by CellWalker");
    if (!_c_to_f or !_f_to_c)
      throw std::runtime_error(
        "CellWalker needs the mesh's cell-facet connectivities");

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
    std::array<T, 3> X;
    for (int step = 0; step < max_steps; ++step)
    {
      if (cell < 0 or cell >= _num_cells or !pull_back(cell, x, X))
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
    auto dofs = md::submdspan(_x_dofmap, cell, md::full_extent);
    for (std::size_t j = 0; j < _gdim; ++j)
      _origin[j] = _x_g[3 * dofs[0] + j];
    for (std::size_t i = 0; i < dofs.size(); ++i)
      for (std::size_t j = 0; j < _gdim; ++j)
        _coords_b[i * _gdim + j] = _x_g[3 * dofs[i] + j] - _origin[j];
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
  std::int32_t _num_owned_cells;
  std::int32_t _num_cells;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _c_to_f;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _f_to_c;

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

} // namespace leopart::walk
