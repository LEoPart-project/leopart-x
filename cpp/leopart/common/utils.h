// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <iostream>
#include <limits>
#include <span>
#include <leopart/Particles.h>


namespace leopart::utils
{
namespace md = dolfinx::md;

/// @brief Utility alias for frequently used mdpsan with dynamic extents
/// @tparam T Data type
/// @tparam d Rank
template <typename T, std::size_t d>
using mdspan_t = md::mdspan<T, md::dextents<std::size_t, d>>;

/// @brief Format and print prefixing the message with the source
/// MPI rank on MPI_COMM_WORLD
///
/// @param str Message to print
inline void print(const std::string str)
{
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  const std::string msg = "[" + std::to_string(rank) + "]: " + str;
  std::cout << msg << std::endl << std::flush;
}

/// Format and print
/// @param[in] span Rank 2 mdspan to format and print.
/// @param[in] prefix An identifier prefixing the string
void print_mdspan(
  const auto span, const std::string prefix = "")
{
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  std::string msg = "[" + std::to_string(rank) + "]: " + prefix + "\n";
  for (std::size_t i = 0; i < span.extent(0); ++i)
  {
    for (std::size_t j = 0; j < span.extent(1); ++j)
      msg += std::to_string(span(i, j)) + ", ";
    msg += "\n";
  }
  std::cout << msg << std::endl << std::flush;
}

/// Format and print
void print_iterable(
  const auto span, const std::string prefix = "")
{
  const int rank = dolfinx::MPI::rank(MPI_COMM_WORLD);
  std::string msg = "[" + std::to_string(rank) + "]: " + prefix + "\n";
  for (const auto& item: span)
    msg += std::to_string(item) + ", ";
  std::cout << msg << std::endl << std::flush;
}


/// Default tolerance of the Newton solver in non-affine pull-backs to
/// reference coordinates, which stops when a Newton step is shorter than
/// it. A step much shorter than 1000 * epsilon is lost in rounding, so
/// in single precision the solver could fail to converge at 1e-6.
/// Newton converges quadratically, so the error after a step of length
/// 1000 * epsilon is far smaller than the step.
template <std::floating_point U>
constexpr double newton_tol()
{
  return std::max(1.0e-6, 1000.0 * std::numeric_limits<U>::epsilon());
}

/// Gather the geometry nodes of a cell relative to its first node.
///
/// Rounding is relative to the magnitude of the numbers rounded. A
/// push-forward or pull-back on absolute coordinates sums products of
/// tabulated basis values, which are not exact, and coordinates, so its
/// error scales with the coordinates rather than with the cell. In
/// float32 at coordinates of 100 that is about 8e-6, a large part of a
/// small cell: enough to place a pushed-forward point outside its cell,
/// or to misjudge which side of a facet a pulled-back point is on.
///
/// Relative to the first node, the subtraction of nearby nodes is
/// exact, and the push-forward or pull-back rounds at the scale of the
/// cell. Subtract the returned node from a point before pulling it back,
/// and add it to a point after pushing it forward. That addition rounds
/// once, and not past a node's coordinates, which are representable.
///
/// @param[in] x_g The coordinates of the mesh's geometry nodes, three
/// per node
/// @param[in] x_dofmap The geometry dofmap, shape (number of cells,
/// number of geometry nodes per cell)
/// @param[in] cell The cell
/// @param[in] gdim The geometric dimension
/// @param[out] coords The cell's geometry nodes relative to its first
/// node, shape (number of geometry nodes per cell, gdim), row major
/// @return The first node, with its components past gdim zero
template <std::floating_point T>
std::array<T, 3> cell_nodes_relative_to_first(
  std::span<const T> x_g,
  md::mdspan<const std::int32_t, md::dextents<std::size_t, 2>> x_dofmap,
  std::int32_t cell, std::size_t gdim, std::span<T> coords)
{
  auto dofs = md::submdspan(x_dofmap, cell, md::full_extent);
  assert(coords.size() == dofs.size() * gdim);
  std::array<T, 3> origin{};
  for (std::size_t j = 0; j < gdim; ++j)
    origin[j] = x_g[3 * dofs[0] + j];
  for (std::size_t i = 0; i < dofs.size(); ++i)
    for (std::size_t j = 0; j < gdim; ++j)
      coords[i * gdim + j] = x_g[3 * dofs[i] + j] - origin[j];
  return origin;
}
} // namespace leopart::utils
