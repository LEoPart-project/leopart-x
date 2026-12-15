// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <concepts>
#include <cstdint>

namespace leopart::relocate
{
/// In place of the index of a cell, local or global: no cell, e.g. of a
/// point a search or a walk found in none. Not INVALID_CELL, which marks
/// a particle for deletion. Widens to -1 where an index is 64-bit, as a
/// global one is: test such an index with exists(), never narrowed.
inline constexpr std::int32_t NO_CELL = -1;

/// In place of the index of a facet, of a mesh or of a cell: no facet
inline constexpr std::int32_t NO_FACET = -1;

/// In place of the index of a pair of a PeriodicFacetPairing: no pair
inline constexpr std::int32_t NO_PAIR = -1;

/// In place of the rank of a process, or of its index in a list of
/// processes: no process
inline constexpr int NO_PROCESS = -1;

/// Whether an index is of something, and is none of the above. Tests
/// the sign, not equality with a name: the two compile to different
/// code, and CellWalker's walk is measurably slower with the latter.
constexpr bool exists(std::signed_integral auto index) { return index >= 0; }

} // namespace leopart::relocate
