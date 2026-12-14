// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include "containment.h"
#include <leopart/Field.h>
#include <leopart/Particles.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <optional>
#include <span>

namespace leopart::relocate::impl
{
/// Stops particles that no process found in the mesh in the cells their
/// walks left it from (see Particles::relocate)
template <std::floating_point T>
class Stopper
{
public:
  /// @param mesh A mesh relocate::ReferenceContainment supports, unless
  /// \p stop_cells is empty
  /// @param x The particles' positions
  /// @param stop_cells Empty, or for each particle being relocated the
  /// cell to stop it in, or INVALID_CELL for none
  Stopper(const dolfinx::mesh::Mesh<T>& mesh, Field<T>& x,
          std::span<const std::int32_t> stop_cells)
      : _x(x), _gdim(mesh.geometry().dim()), _stop_cells(stop_cells)
  {
    if (!stop_cells.empty())
      _containment.emplace(mesh);
  }

  /// Move particle \p p, the i-th being relocated, into its stop cell
  /// @return The cell, or INVALID_CELL if it has none, or cannot be
  /// moved into it
  std::int32_t stop(std::size_t i, std::int32_t p)
  {
    if (_stop_cells.empty() or _stop_cells[i] == INVALID_CELL)
      return INVALID_CELL;
    std::span<T> xp = _x.data(p);
    const std::size_t ncopy = std::min(xp.size(), _gdim);
    std::array<T, 3> x{};
    std::copy_n(xp.begin(), ncopy, x.begin());
    if (!_containment->move_into(std::span<T>(x.data(), _gdim),
                                 _stop_cells[i]))
      return INVALID_CELL;
    std::copy_n(x.begin(), ncopy, xp.begin());
    return _stop_cells[i];
  }

private:
  Field<T>& _x;
  std::size_t _gdim;
  std::span<const std::int32_t> _stop_cells;
  std::optional<relocate::ReferenceContainment<T>> _containment;
};
} // namespace leopart::relocate::impl
