// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/relocate/containment.h>
#include <leopart/relocate/periodic.h>
#include <leopart/relocate/sentinels.h>

#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <span>
#include <stdexcept>

namespace leopart::relocate
{
/// Largest number of cells a walk visits before giving up. A time step
/// within the CFL limit moves a particle about a cell at most, which a
/// walk crosses in a few steps, even through the several simplices
/// around an edge or vertex. The limit also bounds a walk that cycles,
/// which a walk through the most violated facet can on some meshes, and
/// the cost of a walk that cannot succeed, which falls back to the
/// global search. A walk handed over to another process continues with
/// what is left of the limit.
constexpr int max_walk_steps = 16;

/// Result of CellWalker::locate and CellWalker::locate_periodic
struct Walk
{
  /// The cell containing the point, if found. Otherwise the ghost cell
  /// the walk left the local cells from, if it did, and else NO_CELL.
  std::int32_t cell = NO_CELL;

  /// Whether the point is in cell
  bool found = false;

  /// Whether the walk crossed a periodic facet, and so translated the
  /// point, even if it then failed
  bool translated = false;

  /// Number of cells visited
  int steps = 0;

  /// If the walk failed on leaving the local cells through a facet of
  /// an owned cell, that facet. Otherwise NO_FACET.
  std::int32_t exit_facet = NO_FACET;

  /// If the walk crossed a periodic facet (see PeriodicFacetPairing)
  /// into a cell of another process, and stopped so that process can
  /// continue it, the index of the facet's pair. Otherwise NO_PAIR.
  std::int32_t pair = NO_PAIR;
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
/// With a PeriodicFacetPairing, locate_periodic walks likewise, except
/// that a walk leaving an owned cell through a periodic facet
/// translates the point and goes on from the paired cell, or, if
/// another process holds that cell, stops for it to go on (see
/// Walk::pair).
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
  /// @param periodic Periodic facets of \p mesh, for locate_periodic,
  /// or nullptr for none. Referenced, not copied.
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

  /// Walk from \p cell to the cell containing a point, not crossing
  /// periodic facets
  ///
  /// @param x The point, gdim components
  /// @param cell The local cell to start from. A negative cell fails the
  /// walk.
  /// @param max_steps The largest number of cells to visit
  /// @return Where the walk ended (see Walk and the class description).
  /// A failed walk has cell NO_CELL, though the point may still be in the
  /// mesh.
  [[gnu::always_inline]] Walk locate(std::span<const T> x, std::int32_t cell,
                                     int max_steps = max_walk_steps)
  {
    for (int step = 0; step < max_steps; ++step)
    {
      if (!exists(cell) or cell >= _num_cells)
        return {};
      const auto [inside, exit] = _containment.locate(x, cell);
      if (inside)
        return {.cell = cell, .found = true, .steps = step + 1};
      if (!exists(exit))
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
        return {.steps = step + 1, .exit_facet = facet};
      }
      cell = cells[0] == cell ? cells[1] : cells[0];
    }
    return {};
  }

  /// As locate, crossing the periodic facets of the pairing the walker
  /// was created with: on leaving an owned cell through a periodic
  /// facet, translate the point and walk on from the paired cell, unless
  /// another process holds it.
  ///
  /// Out of line, so that walks without periodic facets run locate
  /// inlined, with no call in its loop.
  ///
  /// @pre The walker was created with a pairing
  /// @param x The point, gdim components, translated in place at each
  /// periodic facet crossed
  /// @param translation gdim components, to which the translation of
  /// each periodic facet crossed is added. Their sum, rather than the
  /// rounded change of the point, is what moves anything else with the
  /// particle. Unchanged unless the Walk returned is `translated`.
  /// @param cell, max_steps As for locate
  [[gnu::noinline]] Walk locate_periodic(std::span<T> x, std::int32_t cell,
                                         std::span<T> translation,
                                         int max_steps = max_walk_steps)
  {
    int steps = 0;
    bool translated = false;
    for (;;)
    {
      Walk w = locate(x, cell, max_steps - steps);
      w.steps += steps;
      w.translated = translated;
      if (!exists(w.exit_facet))
        return w;
      const std::int32_t pair = _periodic->pair(w.exit_facet);
      if (!exists(pair))
        return w;

      std::span<const T> t = _periodic->translation(pair);
      for (std::size_t j = 0; j < t.size(); ++j)
      {
        x[j] += t[j];
        translation[j] += t[j];
      }
      translated = true;
      steps = w.steps;
      cell = _periodic->cell(pair);
      if (!exists(cell))
      {
        return {.found = false, .translated = true, .steps = steps,
                .pair = pair};
      }
    }
  }

private:
  ReferenceContainment<T> _containment;
  const PeriodicFacetPairing<T>* _periodic;
  std::int32_t _num_owned_cells;
  std::int32_t _num_cells;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _c_to_f;
  std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>> _f_to_c;
};

} // namespace leopart::relocate
