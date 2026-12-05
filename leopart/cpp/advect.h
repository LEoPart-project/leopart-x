// Copyright (c) 2020-2023 Jakob Maljaars, Chris Richardson and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <iostream>
#include <numeric>
#include <ranges>
#include <dolfinx.h>

#include "Particles.h"
#include "transfer.h"
#include "utils.h"
#include "periodic.h"


namespace leopart
{
namespace advect
{

using leopart::utils::mdspan_t;

template <std::floating_point T>
class Tableau
{
public:
  /// Butcher Tableau for use with time integration by
  /// (explicit) Runge-Kutta (RK) methods.
  ///
  /// The tableau for an RK method of order s is defined in the format
  ///
  /// c | a
  /// ------
  ///   | b
  ///
  /// where a is an s x s matrix of coefficients and b and c are arrays 
  /// of coefficients of length s.
  ///
  /// @tparam T The unknown scalar type.
  /// @param order Method order
  /// @param a Coefficient matrix, unrolled row major
  /// @param b Coefficient vector
  /// @param c Coefficient vector
  Tableau(
    const std::size_t order,
    const std::vector<T> a,
    const std::vector<T> b,
    const std::vector<T> c)
  : order(order), a(a), b(b), c(c)
  {
    const auto arg_shape_check = [&order](
      const std::size_t i, const std::string iname,
       const std::size_t expected) {
        if (i != expected)
          throw std::runtime_error(
            iname + " size " + std::to_string(i)
            + " does not match expected size " + std::to_string(expected)
            + " determined by order " + std::to_string(order));
      };
    arg_shape_check(a.size(), "a", order * order);
    arg_shape_check(b.size(), "b", order);
    arg_shape_check(c.size(), "c", order);
  };

  // Copy constructor
  Tableau(const Tableau& ptcls) = delete;

  /// Move constructor
  Tableau(Tableau&& ptcls) = default;

  /// Destructor
  ~Tableau() = default;

  /// @brief Field name generator for each RK substep index
  ///
  /// @param substep_n Substep index (first substep is 0)
  std::string field_name_substep(const std::size_t substep_n) const
  {
    return std::string("k") + std::to_string(substep_n);
  };

  /// @brief Field name of the particles' original positions used
  /// in RK integration.
  ///
  /// @return Field name
  constexpr std::string field_name_xn() const { return "xn"; }

  /// @brief Ensure the particles object has Fields necessary
  /// to store RK integration data. The fields have the value type of
  /// the particles' positions, U.
  ///
  /// @param particles Particles data to be used in RK integration
  template <std::floating_point U>
  void check_and_create_fields(Particles<U>& particles) const
  {
    const std::size_t gdim = particles.x().value_size();

    if (!particles.field_exists(field_name_xn()))
      particles.add_field(field_name_xn(), {gdim});
    
    for (std::size_t i = 0; i < order; ++i)
      if (!particles.field_exists(field_name_substep(i)))
        particles.add_field(field_name_substep(i), {gdim});
  }

  /// @brief Map unrolled a matrix to mdspan with shape.
  /// @return a matrix as mdspan
  constexpr mdspan_t<const T, 2> a_md() const
  {
    return mdspan_t<const T, 2>(a.data(), order, order);
  }

  const std::size_t order;
  const std::vector<T> a;
  const std::vector<T> b;
  const std::vector<T> c;
};

namespace tableaus
{

namespace order1
{
template <std::floating_point T>
Tableau<T> forward_euler() { return Tableau<T>(1, {0.0}, {1.0}, {0.0}); }
} // end namespace order1

namespace order2
{
template <std::floating_point T>
Tableau<T> generic_alpha(const T alpha)
{
  return Tableau<T>(2,
    {0.0,   0.0,
     alpha, 0.0},
    {1.0 - 1.0 / (2.0 * alpha), 1.0 / (2.0 * alpha)},
    {0.0, alpha});
}

template <std::floating_point T>
Tableau<T> explicit_midpoint() { return generic_alpha<T>(0.5); }

template <std::floating_point T>
Tableau<T> heun() { return generic_alpha<T>(1.0); }

template <std::floating_point T>
Tableau<T> ralston() { return generic_alpha<T>(2.0 / 3.0); }
} // end namespace order2

namespace order3
{
template <std::floating_point T>
Tableau<T> generic_alpha(const T alpha)
{
  return Tableau<T>(3,
    {0.0,   0.0, 0.0,
     alpha, 0.0, 0.0,
     1.0 + (1.0 - alpha) / (alpha * (3.0 * alpha - 2.0)), - (1.0 - alpha) / (alpha * (3.0 * alpha - 2.0)), 0.0},
    {0.5 - 1.0 / (6.0 * alpha),
     1.0 / (6.0 * alpha * (1.0 - alpha)),
     (2.0 - 3.0 * alpha) / (6.0 * (1.0 - alpha))},
    {0.0, alpha, 1.0});
}

template <std::floating_point T>
Tableau<T> heun()
{
  return Tableau<T>(3,
    {0.0,       0.0,       0.0,
     1.0 / 3.0, 0.0,       0.0,
     0.0,       2.0 / 3.0, 0.0},
    {0.25,      0.0,       0.75},
    {0.0,       1.0 / 3.0, 2.0 / 3.0});
}

template <std::floating_point T>
Tableau<T> wray()
{
  return Tableau<T>(3,
    {0.0,        0.0,        0.0,
     8.0 / 15.0, 0.0,        0.0,
     0.25,       5.0 / 12.0, 0.0},
    {0.25,       0.0,        0.75},
    {0.0,        8.0 / 15.0, 2.0 / 3.0});
}

template <std::floating_point T>
Tableau<T> ralston()
{
  return Tableau<T>(3,
    {0.0, 0.0,  0.0,
     0.5, 0.0,  0.0,
     0.0, 0.75, 0.0},
    {2.0/9.0, 1.0/3.0, 4.0/9.0},
    {0.0, 0.5, 0.75});
}

template <std::floating_point T>
Tableau<T> ssp()
{
  return Tableau<T>(3,
    {0.0,  0.0,  0.0,
     1.0,  0.0,  0.0,
     0.25, 0.25, 0.0},
    {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0},
    {0.0, 1.0, 0.5});
}
} // end namespace order3

namespace order4
{
template <std::floating_point T>
Tableau<T> classic()
{
  return Tableau<T>(4,
    {0.0, 0.0, 0.0, 0.0,
     0.5, 0.0, 0.0, 0.0,
     0.0, 0.5, 0.0, 0.0,
     0.0, 0.0, 1.0, 0.0},
    {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0},
    {0.0, 0.5, 0.5, 1.0});
}

template <std::floating_point T>
Tableau<T> kutta1901()
{
  return Tableau<T>(4,
    {0.0,         0.0,       0.0,       0.0,
     1.0 / 3.0,   0.0,       0.0,       0.0,
     -1.0 / 3.0,  1.0,       0.0,       0.0,
     1.0,        -1.0,       1.0,       0.0},
    {1.0 / 8.0,   3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0},
    {0.0,         1.0 / 3.0, 2.0 / 3.0, 1.0});
}

template <std::floating_point T>
Tableau<T> ralston()
{
  return Tableau<T>(4,
    {0.0,         0.0,        0.0,        0.0,
     0.4,         0.0,        0.0,        0.0,
     0.29697761,  0.15875964, 0.0,        0.0,
     0.21810040, -3.05096516, 3.83286476, 0.0},
    {0.17476028, -0.55148066, 1.20553560, 0.17118478},
    {0.0,         0.4,        0.45573725, 1.0});
}
} // end namespace order4

} // end namespace tableaus


/// Explicit Runge-Kutta step of the particles' positions
///
/// @tparam T Value type of the positions, of the velocity and of the
/// mesh geometry
/// @tparam S Value type of the tableau's coefficients and of time. The
/// position increments are formed in S, then rounded to T.
/// @param ptcls The particles, whose fields include those of
/// Tableau::check_and_create_fields()
/// @param tableau The Runge-Kutta method
/// @param velocity_callback The velocity at a given time
/// @param relocation_callback Relocates the particles after their
/// positions change
/// @param t Time at the start of the step
/// @param dt Time step
template <std::floating_point T, std::floating_point S>
void rk(
  leopart::Particles<T>& ptcls,
  const Tableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  std::function<void(leopart::Particles<T>&)> relocation_callback,
  const S t, const S dt)
{
  dolfinx::common::Timer timer("leopart::advect::rk");

  const std::size_t num_steps = tableau.order;
  mdspan_t<const S, 2> a = tableau.a_md();
  const std::vector<S>& b = tableau.b;
  const std::vector<S>& c = tableau.c;

  // Fields created by Tableau::check_and_create_fields. Their handles
  // stay valid through relocation.
  const std::int32_t xn_field = ptcls.field_handle(tableau.field_name_xn());
  std::vector<std::int32_t> k_fields(num_steps);
  for (std::size_t s = 0; s < num_steps; ++s)
    k_fields[s] = ptcls.field_handle(tableau.field_name_substep(s));

  // Store initial position
  std::copy(ptcls.x().data().begin(), ptcls.x().data().end(),
            ptcls.field(xn_field).data().begin());

  for (std::size_t s = 0; s < num_steps; ++s)
  {
    // Compute k_s = u(t_n + c_s h, x_n + sum_{i=1}^{s-1} a_{si} k_i h)
    if (s != 0)
    {
      // a_{si} * k_i * h
      std::span<const T> xn = ptcls.field(xn_field).data();
      std::vector<T> suffix(xn.size(), 0.0);
      for (std::size_t i = 0; i < s; ++i)
      {
        std::span<const T> ks_data = ptcls.field(k_fields[i]).data();
        const T a_si_dt = static_cast<T>(a(s, i) * dt);
        for (std::size_t j = 0; j < ks_data.size(); ++j)
          suffix[j] += a_si_dt * ks_data[j];
      }
      
      // x_n + a_{si} * k_i * h
      std::span<T> xp = ptcls.x().data();
      for (std::size_t j = 0; j < xp.size(); ++j)
        xp[j] = xn[j] + suffix[j];
      
      relocation_callback(ptcls);
    }

    std::shared_ptr<dolfinx::fem::Function<T>> uh_t = velocity_callback(t + c[s] * dt);
    leopart::Field<T>& substep_field = ptcls.field(k_fields[s]);
    leopart::transfer::transfer_to_particles<T, T>(ptcls, substep_field, uh_t);
  }

  // Compute \sum^s_{i=1} b_i k_i
  std::span<const T> xn = ptcls.field(xn_field).data();
  std::vector<T> suffix(xn.size(), 0.0);
  for (std::size_t s = 0; s < num_steps; ++s)
  {
    std::span<const T> ks_data = ptcls.field(k_fields[s]).data();
    const T b_s = static_cast<T>(b[s]);
    for (std::size_t i = 0; i < suffix.size(); ++i)
      suffix[i] += b_s * ks_data[i];
  }

  // Compute \vec{x} = \vec{x}_0 + \Delta t \sum^s_{i=1} b_i k_i
  std::span<T> xp = ptcls.x().data();
  const T dt_T = static_cast<T>(dt);
  for (std::size_t i = 0; i < suffix.size(); ++i)
    xp[i] = xn[i] + dt_T * suffix[i];
  relocation_callback(ptcls);
};


/// As rk(), relocating the particles in \p mesh with
/// Particles::relocate(), which searches \p tree and \p global_tree
/// for particles whose walk fails
///
/// With \p stop_facets, a particle leaving the mesh through one of
/// them, at a stage or at the end of the step, stops in the facet's
/// cell (see Particles::relocate()). The stages after it take the
/// velocity where it stopped, and the step still ends at the start
/// position plus the step's increment, stopped again if that is outside.
///
/// @pre walk::CellWalker<T>::supported(mesh), as for
/// Particles::relocate(). On a mesh with gdim above tdim, use the rk()
/// taking a relocation callback, with Particles::relocate_bbox().
/// @param stop_facets As for Particles::relocate()
template <std::floating_point T, std::floating_point S>
void rk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  leopart::Particles<T>& ptcls,
  const Tableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  const S t, const S dt,
  std::span<const std::int32_t> stop_facets = {})
{
  std::function<void(leopart::Particles<T>&)> relocation_callback
    = [&mesh, &tree, &global_tree, stop_facets](leopart::Particles<T>& p)
  {
    std::vector<std::int32_t> pidxs(p.num_particles());
    std::iota(pidxs.begin(), pidxs.end(), 0);
    p.relocate(mesh, tree, global_tree, pidxs, stop_facets);
  };
  rk<T, S>(ptcls, tableau, velocity_callback, relocation_callback, t, dt);
};

/// As rk(), relocating the particles in \p mesh with
/// Particles::relocate() with the periodic facets of \p periodic, which
/// translates the stored start position of the step along with the
/// positions, so that the step ends on the side of the domain the
/// particles crossed to
///
/// @pre walk::CellWalker<T>::supported(mesh), as for
/// Particles::relocate()
/// @param stop_facets As for the rk() without periodic facets
template <std::floating_point T, std::floating_point S>
void rk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  leopart::Particles<T>& ptcls,
  const Tableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  const S t, const S dt,
  const leopart::walk::PeriodicFacetPairing<T>& periodic,
  std::span<const std::int32_t> stop_facets = {})
{
  const std::array<std::int32_t, 1> xn{
    ptcls.field_handle(tableau.field_name_xn())};
  std::function<void(leopart::Particles<T>&)> relocation_callback
    = [&mesh, &tree, &global_tree, &periodic, xn,
       stop_facets](leopart::Particles<T>& p)
  {
    std::vector<std::int32_t> pidxs(p.num_particles());
    std::iota(pidxs.begin(), pidxs.end(), 0);
    p.relocate(mesh, tree, global_tree, periodic, xn, pidxs, stop_facets);
  };
  rk<T, S>(ptcls, tableau, velocity_callback, relocation_callback, t, dt);
};

} // namespace advect
} // namespace leopart