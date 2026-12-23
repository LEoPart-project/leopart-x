// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/common/math.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>
#include <leopart/transfer/l2_projection.h>
#include <leopart/transfer/pull_back.h>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

/// The PDE-constrained projection of a particle property (Maljaars et al.,
/// Comput. Methods Appl. Mech. Engrg. 348, 2019), statically condensed.
///
/// The projection \f(\psi\f) in a discontinuous space W, the Lagrange
/// multiplier \f(\lambda\f) in a discontinuous space T and the flux
/// variable \f(\bar\psi\f) in a space on the facets solve
///
/// \f[
///    \begin{pmatrix} M_p + N & G & L \\ G^T & 0 & H \\ L^T & H^T & B
///    \end{pmatrix}
///    \begin{pmatrix} \psi \\ \lambda \\ \bar\psi \end{pmatrix}
///    = \begin{pmatrix} \chi_p + Q \\ R \\ S \end{pmatrix},
/// \f]
///
/// where \f(M_p\f) and \f(\chi_p\f) are the particles' mass matrix and
/// load vector on W (see leopart::forms). The first two unknowns
/// couple the DoFs of one cell only, so with
///
/// \f[
///    K = \begin{pmatrix} M_p + N & G \\ G^T & 0 \end{pmatrix}, \quad
///    C = \begin{pmatrix} L \\ H \end{pmatrix}, \quad
///    f = \begin{pmatrix} \chi_p + Q \\ R \end{pmatrix},
/// \f]
///
/// K is inverted cell by cell, which leaves a system for the flux
/// variable alone,
///
/// \f[
///    (B - C^T K^{-1} C) \bar\psi = S - C^T K^{-1} f,
/// \f]
///
/// and the other two follow cell by cell from its solution.
namespace leopart::projection
{
using leopart::utils::mdspan_t;

/// The static condensation of the PDE-constrained projection (see
/// leopart::projection): assemble() adds what the elimination of the
/// cells' unknowns contributes to the system of the flux variable, and
/// backsubstitute() recovers the cells' unknowns from its solution.
///
/// The blocks N, G, L and H come as matrices that DOLFINx assembled,
/// and Q and R as vectors. This class reads each cell's part of them,
/// and adds the particles' mass matrix and load vector, computed in one
/// pass over the particles.
///
/// @tparam T The scalar type of the matrices and vectors, and the
/// property's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
template <std::floating_point T, std::floating_point U = T>
class StaticCondensation
{
public:
  /// @param W The space of the projection: discontinuous, not blocked,
  /// with a scalar-valued basis mapped by the identity (see
  /// transfer::check_scalar_basis)
  /// @param T_space The space of the Lagrange multiplier,
  /// discontinuous, on the mesh of \p W
  /// @param L A matrix with the sparsity pattern of the block L: rows
  /// in \p W, columns in the space of the flux variable
  /// @param H A matrix with the sparsity pattern of the block H: rows
  /// in \p T_space, columns in the space of the flux variable
  /// @throws std::runtime_error if the basis of \p W does not qualify
  StaticCondensation(std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> W,
                     std::shared_ptr<const dolfinx::fem::FunctionSpace<U>>
                         T_space,
                     const dolfinx::la::MatrixCSR<T>& L,
                     const dolfinx::la::MatrixCSR<T>& H)
      : _W(W), _T(T_space),
        _num_cells(W->mesh()
                       ->topology()
                       ->index_map(W->mesh()->topology()->dim())
                       ->size_local()),
        _nw(W->dofmap()->element_dof_layout().num_dofs()),
        _nt(T_space->dofmap()->element_dof_layout().num_dofs())
  {
    transfer::check_scalar_basis(*W->element(),
                                 "The PDE-constrained projection");
    if (W->element()->block_size() != 1)
    {
      throw std::runtime_error(
          "The PDE-constrained projection is not supported for blocked "
          "spaces.");
    }

    // Where each DoF of W and of T is in its cell
    _w_position = positions(*W->dofmap());
    _t_position = positions(*T_space->dofmap());

    // The flux variable's DoFs that a cell is coupled to are the
    // columns of the cell's rows of L and H: those of its facets
    _bar_offsets.reserve(_num_cells + 1);
    _bar_offsets.push_back(0);
    std::vector<std::int32_t> dofs;
    for (std::int32_t c = 0; c < _num_cells; ++c)
    {
      const std::int32_t w = W->dofmap()->cell_dofs(c).front();
      const std::int32_t t = T_space->dofmap()->cell_dofs(c).front();
      dofs.assign(L.cols().begin() + L.row_ptr()[w],
                  L.cols().begin() + L.row_ptr()[w + 1]);
      dofs.insert(dofs.end(), H.cols().begin() + H.row_ptr()[t],
                  H.cols().begin() + H.row_ptr()[t + 1]);
      std::ranges::sort(dofs);
      const auto last = std::ranges::unique(dofs).begin();
      _bar_dofs.insert(_bar_dofs.end(), dofs.begin(), last);
      _bar_offsets.push_back(_bar_dofs.size());
    }
    _X.resize((_nw + _nt) * (_bar_dofs.size() + _num_cells));
  }

  /// The DoFs of the flux variable that a cell is coupled to, sorted
  std::span<const std::int32_t> bar_dofs(std::int32_t c) const
  {
    return std::span<const std::int32_t>(_bar_dofs.data() + _bar_offsets[c],
                                         _bar_offsets[c + 1]
                                             - _bar_offsets[c]);
  }

  /// Insert the nonzeros of the condensed matrix into a sparsity
  /// pattern on the space of the flux variable: it couples the DoFs on
  /// the facets of each cell
  void insert_sparsity(dolfinx::la::SparsityPattern& pattern) const
  {
    for (std::int32_t c = 0; c < _num_cells; ++c)
      pattern.insert(bar_dofs(c), bar_dofs(c));
  }

  /// Add what the elimination of the cells' unknowns contributes to the
  /// system of the flux variable: \f(-C^T K^{-1} C\f) to a matrix and
  /// \f(-C^T K^{-1} f\f) to a vector (see leopart::projection). The
  /// block B and the vector S are the caller's to add.
  ///
  /// As for DOLFINx's assembly of a form, the matrix and the vector are
  /// neither zeroed nor finalised, and the values added to ghost DoFs
  /// are left for the caller to send to their owners.
  ///
  /// Each cell's system is assembled and solved in double precision.
  /// Its solution is kept for backsubstitute().
  ///
  /// @param mat_add The function that adds a cell's values to the
  /// matrix (see dolfinx::fem::assemble_matrix)
  /// @param b The vector's array, including its ghosts
  /// @param pax The particles, sorted by cell
  /// @param property The scalar property of \p pax to project
  /// @param N The block N, assembled. Entries that couple the DoFs of
  /// different cells are not read.
  /// @param G The block G, assembled: rows in W, columns in T
  /// @param L The block L, assembled, with the sparsity pattern given
  /// at construction
  /// @param H The block H, assembled, likewise
  /// @param Q The vector Q, on W, or empty for none
  /// @param R The vector R, on T
  /// @param timer_name The time spent is registered under this name,
  /// and its sections under the name followed by " pull back",
  /// " tabulate" and " condense"
  /// @throws std::runtime_error if the property is not scalar, the
  /// pull-back of a particle does not converge, or a cell's system is
  /// singular
  void assemble(auto mat_add, std::span<T> b, const Particles<U>& pax,
                const Property<T>& property, const dolfinx::la::MatrixCSR<T>& N,
                const dolfinx::la::MatrixCSR<T>& G,
                const dolfinx::la::MatrixCSR<T>& L,
                const dolfinx::la::MatrixCSR<T>& H, std::span<const T> Q,
                std::span<const T> R,
                const std::string& timer_name
                = "leopart::projection::StaticCondensation::assemble")
  {
    transfer::check_property_value_size(*_W->element(), property);
    dolfinx::common::Timer timer(timer_name);
    utils::SectionTimer timer_condense(timer_name + " condense");

    const std::size_t nw = _nw, nk = _nw + _nt;
    const dolfinx::fem::DofMap& w_dofmap = *_W->dofmap();
    const dolfinx::fem::DofMap& t_dofmap = *_T->dofmap();
    const std::span<const T> values = property.data();
    transfer::TabulatedBatch<U> batch(*_W->mesh(), *_W->element(),
                                      pax.cell_offsets(), pax.x(),
                                      timer_name);

    // One cell's problem
    std::vector<double> M_b(nw * nw), chi_b(nw), K_b(nk * nk);
    std::vector<double> C_b, X_b, Ae_b;
    std::vector<T> Ae_T;
    const mdspan_t<double, 2> M(M_b.data(), nw, nw);
    const mdspan_t<double, 2> chi(chi_b.data(), nw, 1);
    const mdspan_t<double, 2> K(K_b.data(), nk, nk);

    for (std::int32_t c0 = 0; c0 < _num_cells;)
    {
      const std::int32_t c1 = batch.load(c0, _num_cells);

      timer_condense.resume();
      for (std::int32_t c = c0; c < c1; ++c)
      {
        const std::span<const std::int32_t> w_dofs = w_dofmap.cell_dofs(c);
        const std::span<const std::int32_t> t_dofs = t_dofmap.cell_dofs(c);
        const std::span<const std::int32_t> bar = bar_dofs(c);
        const std::size_t nb = bar.size();
        C_b.assign(nk * nb, 0.0);
        X_b.assign(nk * (nb + 1), 0.0);
        const mdspan_t<double, 2> C(C_b.data(), nk, nb);
        const mdspan_t<double, 2> X(X_b.data(), nk, nb + 1);

        // The particles' mass matrix and load vector
        const std::int32_t q0 = batch.begin(c);
        const std::size_t cell_np = batch.begin(c + 1) - q0;
        transfer::assemble_l2_cell<U, T>(
            mdspan_t<const U, 2>(batch.basis(c).data(), cell_np, nw),
            mdspan_t<const T, 2>(values.data() + q0, cell_np, 1), M, chi);

        // K = [M_p + N, G; G^T, 0] and f = [chi_p + Q; R], f the last
        // column of X
        std::ranges::fill(K_b, 0.0);
        for (std::size_t i = 0; i < nw; ++i)
        {
          for (std::size_t j = 0; j < nw; ++j)
            K(i, j) = M(i, j);
          X(i, nb) = chi(i, 0);
          if (!Q.empty())
            X(i, nb) += Q[w_dofs[i]];

          const std::int32_t row = w_dofs[i];
          for (std::int64_t e = N.row_ptr()[row]; e < N.row_ptr()[row + 1];
               ++e)
          {
            const std::int32_t position = cell_position(_w_position,
                                                        N.cols()[e], c, nw);
            if (position >= 0)
              K(i, position) += N.values()[e];
          }
          for (std::int64_t e = G.row_ptr()[row]; e < G.row_ptr()[row + 1];
               ++e)
          {
            const std::int32_t position = cell_position(_t_position,
                                                        G.cols()[e], c, _nt);
            if (position >= 0)
            {
              K(i, nw + position) = G.values()[e];
              K(nw + position, i) = G.values()[e];
            }
          }
        }
        for (std::size_t i = 0; i < _nt; ++i)
          X(nw + i, nb) = R[t_dofs[i]];

        // C = [L; H], and the first columns of X
        for (std::size_t i = 0; i < nk; ++i)
        {
          const dolfinx::la::MatrixCSR<T>& block = i < nw ? L : H;
          const std::int32_t row = i < nw ? w_dofs[i] : t_dofs[i - nw];
          for (std::int64_t e = block.row_ptr()[row];
               e < block.row_ptr()[row + 1]; ++e)
          {
            const std::size_t j = std::ranges::lower_bound(bar,
                                                           block.cols()[e])
                                  - bar.begin();
            if (j < nb and bar[j] == block.cols()[e])
            {
              C(i, j) = block.values()[e];
              X(i, j) = block.values()[e];
            }
          }
        }

        // X = K^{-1} [C, f]
        if (!math::lu_solve(K, X))
        {
          throw std::runtime_error(
              "The PDE-constrained projection's system is singular in "
              "cell "
              + std::to_string(c) + ", which has " + std::to_string(cell_np)
              + " particles.");
        }

        // -C^T K^{-1} C to the matrix and -C^T K^{-1} f to the vector
        Ae_b.assign(nb * (nb + 1), 0.0);
        const mdspan_t<double, 2> Ae(Ae_b.data(), nb, nb + 1);
        for (std::size_t k = 0; k < nk; ++k)
          for (std::size_t i = 0; i < nb; ++i)
            for (std::size_t j = 0; j < nb + 1; ++j)
              Ae(i, j) -= C(k, i) * X(k, j);
        Ae_T.resize(nb * nb);
        for (std::size_t i = 0; i < nb; ++i)
        {
          for (std::size_t j = 0; j < nb; ++j)
            Ae_T[i * nb + j] = static_cast<T>(Ae(i, j));
          b[bar[i]] += static_cast<T>(Ae(i, nb));
        }
        mat_add(bar, bar, std::span<const T>(Ae_T));

        std::ranges::transform(X_b, _X.begin() + solution_offset(c),
                               [](double x) { return static_cast<T>(x); });
      }
      timer_condense.stop();

      c0 = c1;
    }
  }

  /// The projection and the Lagrange multiplier, from the flux variable
  /// that solves the system of the last assemble(): cell by cell,
  /// \f(K^{-1} (f - C \bar\psi)\f).
  ///
  /// @param psibar The flux variable's array, with its ghosts up to
  /// date
  /// @param[out] psi The projection's array. The DoFs of the owned
  /// cells are set.
  /// @param[out] lambda The Lagrange multiplier's array, likewise
  void backsubstitute(std::span<const T> psibar, std::span<T> psi,
                      std::span<T> lambda) const
  {
    const std::size_t nk = _nw + _nt;
    const dolfinx::fem::DofMap& w_dofmap = *_W->dofmap();
    const dolfinx::fem::DofMap& t_dofmap = *_T->dofmap();
    for (std::int32_t c = 0; c < _num_cells; ++c)
    {
      const std::span<const std::int32_t> w_dofs = w_dofmap.cell_dofs(c);
      const std::span<const std::int32_t> t_dofs = t_dofmap.cell_dofs(c);
      const std::span<const std::int32_t> bar = bar_dofs(c);
      const std::size_t nb = bar.size();
      const mdspan_t<const T, 2> X(_X.data() + solution_offset(c), nk,
                                   nb + 1);
      for (std::size_t i = 0; i < nk; ++i)
      {
        double x = X(i, nb);
        for (std::size_t j = 0; j < nb; ++j)
          x -= static_cast<double>(X(i, j)) * psibar[bar[j]];
        if (i < _nw)
          psi[w_dofs[i]] = static_cast<T>(x);
        else
          lambda[t_dofs[i - _nw]] = static_cast<T>(x);
      }
    }
  }

private:
  /// For each DoF of a discontinuous space, its cell times the number
  /// of DoFs of a cell, plus its index among the cell's DoFs
  std::vector<std::int32_t> positions(const dolfinx::fem::DofMap& dofmap) const
  {
    const std::int32_t n = dofmap.element_dof_layout().num_dofs();
    std::vector<std::int32_t> position(
        dofmap.index_map->size_local() + dofmap.index_map->num_ghosts(), -n);
    for (std::int32_t c = 0; c < _num_cells; ++c)
    {
      const std::span<const std::int32_t> dofs = dofmap.cell_dofs(c);
      for (std::int32_t i = 0; i < n; ++i)
        position[dofs[i]] = c * n + i;
    }
    return position;
  }

  /// The index of a DoF among those of a cell, from positions() of its
  /// space, or -1 if it is not a DoF of the cell
  static std::int32_t cell_position(std::span<const std::int32_t> position,
                                    std::int32_t dof, std::int32_t c,
                                    std::int32_t n)
  {
    if (dof >= static_cast<std::int32_t>(position.size()))
      return -1;
    const std::int32_t i = position[dof] - c * n;
    return i >= 0 and i < n ? i : -1;
  }

  /// Where a cell's solution K^{-1} [C, f] starts in _X: each cell
  /// holds a column for each of its flux DoFs, and one more
  std::size_t solution_offset(std::int32_t c) const
  {
    return (_nw + _nt) * (static_cast<std::size_t>(_bar_offsets[c]) + c);
  }

  std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> _W, _T;

  /// The number of owned cells
  std::int32_t _num_cells;

  /// The numbers of DoFs of a cell in W and in T
  std::size_t _nw, _nt;

  /// positions() of W and of T
  std::vector<std::int32_t> _w_position, _t_position;

  /// The flux DoFs of cell c are _bar_dofs[_bar_offsets[c]] up to
  /// _bar_offsets[c + 1]
  std::vector<std::int32_t> _bar_offsets, _bar_dofs;

  /// Each cell's K^{-1} [C, f], shape (nw + nt, number of the cell's
  /// flux DoFs + 1), row major
  std::vector<T> _X;
};
} // namespace leopart::projection
