// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/common/utils.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>


namespace leopart::math
{
using leopart::utils::mdspan_t;

/// Solve A X = B for a symmetric positive-definite A by Cholesky
/// factorisation, in place and without allocating.
///
/// @param[in,out] A The matrix, shape (n, n). Only its lower triangle
/// is read, and it is overwritten with the factor L of A = L L^T.
/// @param[in,out] B The right-hand sides, shape (n, m), one per column,
/// overwritten with the solutions
/// @return false if a pivot is not positive to the rounding of the
/// factorisation, so that A is not numerically positive definite. A and
/// B are then partly overwritten. A singular A whose entries are
/// themselves rounded, such as an assembled Q^T Q, may still pass.
inline bool cholesky_solve(mdspan_t<double, 2> A, mdspan_t<double, 2> B)
{
  const std::size_t n = A.extent(0);

  // The pivot of a dependent column is zero only up to the rounding of
  // the sum below, which is of this size relative to the diagonal
  // entry, and may come out positive
  const double rtol = n * std::numeric_limits<double>::epsilon();
  for (std::size_t j = 0; j < n; ++j)
  {
    const double a = A(j, j);
    double d = a;
    for (std::size_t k = 0; k < j; ++k)
      d -= A(j, k) * A(j, k);
    if (!(d > rtol * a))
      return false;
    d = std::sqrt(d);
    A(j, j) = d;
    for (std::size_t i = j + 1; i < n; ++i)
    {
      double s = A(i, j);
      for (std::size_t k = 0; k < j; ++k)
        s -= A(i, k) * A(j, k);
      A(i, j) = s / d;
    }
  }

  for (std::size_t c = 0; c < B.extent(1); ++c)
  {
    // L Y = B
    for (std::size_t i = 0; i < n; ++i)
    {
      double s = B(i, c);
      for (std::size_t k = 0; k < i; ++k)
        s -= A(i, k) * B(k, c);
      B(i, c) = s / A(i, i);
    }

    // L^T X = Y
    for (std::size_t i = n; i-- > 0;)
    {
      double s = B(i, c);
      for (std::size_t k = i + 1; k < n; ++k)
        s -= A(k, i) * B(k, c);
      B(i, c) = s / A(i, i);
    }
  }
  return true;
}

/// Solve A X = B by LU factorisation with partial pivoting, in place and
/// without allocating.
///
/// @param[in,out] A The matrix, shape (n, n), overwritten with its
/// factors
/// @param[in,out] B The right-hand sides, shape (n, m), one per column,
/// overwritten with the solutions
/// @return false if a pivot is zero to the rounding of the
/// factorisation, so that A is numerically singular. A and B are then
/// partly overwritten. Each pivot is compared with its own column, so
/// that blocks of A of different scales, as those of a saddle point
/// problem, are not taken for a singular matrix.
inline bool lu_solve(mdspan_t<double, 2> A, mdspan_t<double, 2> B)
{
  const std::size_t n = A.extent(0);
  const std::size_t m = B.extent(1);

  const double rtol = n * std::numeric_limits<double>::epsilon();

  for (std::size_t j = 0; j < n; ++j)
  {
    // The largest entry of the column, at or below the diagonal
    std::size_t pivot = j;
    for (std::size_t i = j + 1; i < n; ++i)
      if (std::abs(A(i, j)) > std::abs(A(pivot, j)))
        pivot = i;

    // The pivot of a dependent column is zero only up to the rounding
    // of the elimination, which is of this size relative to the
    // column: its entries above the diagonal are those of U, and with
    // multipliers no greater than one they are of the scale of the
    // column of A
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i)
      scale = std::max(scale, std::abs(A(i, j)));
    if (!(std::abs(A(pivot, j)) > rtol * scale))
      return false;
    if (pivot != j)
    {
      for (std::size_t k = 0; k < n; ++k)
        std::swap(A(j, k), A(pivot, k));
      for (std::size_t k = 0; k < m; ++k)
        std::swap(B(j, k), B(pivot, k));
    }

    // Eliminate the column below the diagonal, in A and in B
    const double d = 1.0 / A(j, j);
    for (std::size_t i = j + 1; i < n; ++i)
    {
      const double l = A(i, j) * d;
      if (l == 0.0)
        continue;
      for (std::size_t k = j + 1; k < n; ++k)
        A(i, k) -= l * A(j, k);
      for (std::size_t k = 0; k < m; ++k)
        B(i, k) -= l * B(j, k);
    }
  }

  // U X = Y
  for (std::size_t i = n; i-- > 0;)
  {
    const double d = 1.0 / A(i, i);
    for (std::size_t k = 0; k < m; ++k)
    {
      double s = B(i, k);
      for (std::size_t j = i + 1; j < n; ++j)
        s -= A(i, j) * B(j, k);
      B(i, k) = s * d;
    }
  }
  return true;
}

} // namespace leopart::math
