// Copyright (c) 2020-2026 Jakob Maljaars, Chris Richardson and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <iostream>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <dolfinx.h>

#include <leopart/Particles.h>
#include <leopart/transfer/interpolate.h>
#include <leopart/common/utils.h>
#include <leopart/relocate/periodic.h>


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

  /// @brief Name of the property holding the rate of change of a
  /// property at an RK substep
  ///
  /// @param substep_n Substep index (first substep is 0)
  /// @param name Name of the property that evolves, "x" being the
  /// positions
  std::string property_name_substep(const std::size_t substep_n,
                                    const std::string& name) const
  {
    return name + "_rate_" + std::to_string(substep_n);
  }

  /// @brief Name of the property holding the value of a property at the
  /// start of an RK step
  ///
  /// @param name Name of the property that evolves, "x" being the
  /// positions
  std::string property_name_start(const std::string& name) const
  {
    return name + "_start";
  }

  /// @brief Ensure the particles object has Properties necessary
  /// to store RK integration data: for each property that evolves, its
  /// value at the start of a step and its rate of change at each
  /// substep, of its value shape and type. Those that exist already are
  /// used. If this throws, no property has been added.
  ///
  /// @param particles Particles data to be used in RK integration
  /// @param names Names of the properties that evolve, "x" being the
  /// positions
  /// @throws std::out_of_range if there is no property of a name
  /// @throws std::invalid_argument if a property to store data in is one
  /// that evolves, or exists with another value shape or type
  template <std::floating_point U>
  void check_and_create_properties(
    Particles<U>& particles, const std::vector<std::string>& names = {"x"}) const
  {
    // Call f with the property that evolves, of its value type
    const auto visit = [&particles](const std::string& name, auto&& f)
    {
      if (name == "x")
        f(std::as_const(particles).x());
      else
        std::visit(f, std::as_const(particles).any_property(
                        particles.property_handle(name)));
    };

    const auto storage_names = [this](const std::string& name)
    {
      std::vector<std::string> storage{property_name_start(name)};
      for (std::size_t i = 0; i < order; ++i)
        storage.push_back(property_name_substep(i, name));
      return storage;
    };

    for (const std::string& name : names)
    {
      visit(name, [&]<class V>(const Property<V>& evolving)
      {
        for (const std::string& storage : storage_names(name))
        {
          if (std::ranges::find(names, storage) != names.end())
            throw std::invalid_argument(
              "Particle property \"" + storage
              + "\" evolves, so a step cannot store its data in it.");
          // property() throws if the value type is another
          if (particles.property_exists(storage)
              and std::as_const(particles).template property<V>(storage)
                      .value_shape() != evolving.value_shape())
            throw std::invalid_argument(
              "Particle property \"" + storage
              + "\" has another value shape than \"" + name
              + "\", whose data a step stores in it.");
        }
      });
    }

    for (const std::string& name : names)
    {
      visit(name, [&]<class V>(const Property<V>& evolving)
      {
        for (const std::string& storage : storage_names(name))
          if (!particles.property_exists(storage))
            particles.template add_property<V>(storage, evolving.value_shape());
      });
    }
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

/// Coefficients of an explicit Runge-Kutta method in the low-storage
/// (2N) form of Williamson (1980). The particles carry one property, the
/// register dx, whatever the number of stages, where a Tableau's method
/// carries the start position and the velocity of every stage. Each
/// stage s is
///
///   dx = A_s dx + h u(t_n + c_s h, x)
///   x = x + B_s dx
///
/// followed by a relocation.
///
/// A step cannot stop particles at facets (the stop_facets of
/// Particles::relocate()): the register does not see a stop, so the
/// stages after it would move the particle from where it stopped by
/// increments computed for the path it did not take. To stop particles,
/// use a Tableau.
///
/// @tparam T The scalar type of the coefficients
template <std::floating_point T>
class LowStorageTableau
{
public:
  /// @param order The method's order of accuracy
  /// @param A Scale of the register at each stage. The first, zero in
  /// every such method, is stored as zero whatever is given: a step
  /// does not read the register left by the step before.
  /// @param B Weight of the register in the position at each stage
  /// @param c Time of each stage, as a fraction of the step
  /// @throws std::runtime_error if the three differ in size, or are
  /// empty
  LowStorageTableau(const std::size_t order, const std::vector<T> A,
                    const std::vector<T> B, const std::vector<T> c)
      : order(order), A(zero_first(A)), B(B), c(c)
  {
    if (A.empty())
      throw std::runtime_error("A, B and c are empty: no stages");
    if (A.size() != B.size() or A.size() != c.size())
    {
      throw std::runtime_error(
        "A, B and c differ in size: " + std::to_string(A.size()) + ", "
        + std::to_string(B.size()) + " and " + std::to_string(c.size()));
    }
  }

  // Copy constructor
  LowStorageTableau(const LowStorageTableau&) = delete;

  /// Move constructor
  LowStorageTableau(LowStorageTableau&&) = default;

  /// The number of stages
  std::size_t num_stages() const { return A.size(); }

  /// Name of the property holding the register
  constexpr std::string property_name_dx() const { return "rk_dx"; }

  /// Add the register to the particles' properties, with the value type
  /// and size of their positions. A property that already has the
  /// register's name is taken as the register, and a step overwrites
  /// it.
  /// @throws std::runtime_error if a property with the register's name
  /// does not have the value size of the positions
  /// @throws std::invalid_argument if it does not have their value type
  template <std::floating_point U>
  void check_and_create_properties(Particles<U>& particles) const
  {
    const std::size_t value_size = particles.x().value_size();
    if (!particles.property_exists(property_name_dx()))
    {
      particles.add_property(property_name_dx(), {value_size});
      return;
    }

    const std::size_t dx_size
      = particles.template property<U>(property_name_dx()).value_size();
    if (dx_size != value_size)
    {
      throw std::runtime_error(
        "Particle property \"" + property_name_dx() + "\" has value size "
        + std::to_string(dx_size) + ", not that of the positions, "
        + std::to_string(value_size) + ".");
    }
  }

  const std::size_t order;
  const std::vector<T> A;
  const std::vector<T> B;
  const std::vector<T> c;

private:
  static std::vector<T> zero_first(std::vector<T> A)
  {
    if (!A.empty())
      A[0] = 0;
    return A;
  }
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

/// Methods in low-storage form, which keep one property whatever their
/// number of stages (see LowStorageTableau)
namespace low_storage
{
namespace order1
{
template <std::floating_point T>
LowStorageTableau<T> forward_euler()
{
  return LowStorageTableau<T>(1, {0.0}, {1.0}, {0.0});
}
} // end namespace order1

namespace order2
{
/// Heun's method, of two stages
template <std::floating_point T>
LowStorageTableau<T> heun()
{
  return LowStorageTableau<T>(2, {0.0, -1.0}, {1.0, 0.5}, {0.0, 1.0});
}
} // end namespace order2

namespace order3
{
/// The third order method of three stages of Williamson, Low-storage
/// Runge-Kutta schemes, J. Comput. Phys. 35 (1980)
template <std::floating_point T>
LowStorageTableau<T> williamson()
{
  return LowStorageTableau<T>(3,
    {0.0, -5.0 / 9.0, -153.0 / 128.0},
    {1.0 / 3.0, 15.0 / 16.0, 8.0 / 15.0},
    {0.0, 1.0 / 3.0, 3.0 / 4.0});
}
} // end namespace order3

namespace order4
{
/// The fourth order method of five stages of Carpenter and Kennedy,
/// Fourth-order 2N-storage Runge-Kutta schemes, NASA TM 109112 (1994).
/// It takes one more interpolation and relocation in a step than a
/// fourth order Tableau of four stages.
template <std::floating_point T>
LowStorageTableau<T> carpenter_kennedy()
{
  return LowStorageTableau<T>(4,
    {0.0,
     -567301805773.0 / 1357537059087.0,
     -2404267990393.0 / 2016746695238.0,
     -3550918686646.0 / 2091501179385.0,
     -1275806237668.0 / 842570457699.0},
    {1432997174477.0 / 9575080441755.0,
     5161836677717.0 / 13612068292357.0,
     1720146321549.0 / 2090206949498.0,
     3134564353537.0 / 4481467310338.0,
     2277821191437.0 / 14882151754819.0},
    {0.0,
     1432997174477.0 / 9575080441755.0,
     2526269341429.0 / 6820363962896.0,
     2006345519317.0 / 3224310063776.0,
     2802321613138.0 / 2924317926251.0});
}
} // end namespace order4
} // end namespace low_storage

} // end namespace tableaus


/// Explicit Runge-Kutta step of the particles' positions
///
/// @tparam T Value type of the positions, of the velocity and of the
/// mesh geometry
/// @tparam S Value type of the tableau's coefficients and of time. The
/// position increments are formed in S, then rounded to T.
/// @param ptcls The particles, whose properties include those of
/// Tableau::check_and_create_properties()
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

  // Properties created by Tableau::check_and_create_properties. Their handles
  // stay valid through relocation.
  const std::int32_t xn_property
    = ptcls.property_handle(tableau.property_name_start("x"));
  std::vector<std::int32_t> k_properties(num_steps);
  for (std::size_t s = 0; s < num_steps; ++s)
    k_properties[s]
      = ptcls.property_handle(tableau.property_name_substep(s, "x"));

  // Store initial position
  std::copy(ptcls.x().data().begin(), ptcls.x().data().end(),
            ptcls.property(xn_property).data().begin());

  // Set x = x_n + sum_i w_i k_i over the stages whose weight is not
  // zero, a particle at a time, so that no array of the particles' size
  // is allocated
  const auto set_positions = [&](std::span<const S> w)
  {
    std::vector<std::span<const T>> k_data;
    std::vector<T> weights;
    for (std::size_t i = 0; i < w.size(); ++i)
    {
      if (w[i] != 0)
      {
        k_data.push_back(ptcls.property(k_properties[i]).data());
        weights.push_back(static_cast<T>(w[i]));
      }
    }
    std::span<const T> xn = ptcls.property(xn_property).data();
    std::span<T> xp = ptcls.x().data();
    for (std::size_t j = 0; j < xp.size(); ++j)
    {
      T sum = 0;
      for (std::size_t i = 0; i < k_data.size(); ++i)
        sum += weights[i] * k_data[i][j];
      xp[j] = xn[j] + sum;
    }
  };

  std::vector<S> w(num_steps);
  for (std::size_t s = 0; s < num_steps; ++s)
  {
    // Compute k_s = u(t_n + c_s h, x_n + sum_{i=1}^{s-1} a_{si} k_i h)
    if (s != 0)
    {
      for (std::size_t i = 0; i < s; ++i)
        w[i] = a(s, i) * dt;
      set_positions(std::span(w).first(s));
      relocation_callback(ptcls);
    }

    std::shared_ptr<dolfinx::fem::Function<T>> uh_t = velocity_callback(t + c[s] * dt);
    leopart::Property<T>& substep_property = ptcls.property(k_properties[s]);
    leopart::transfer::transfer_to_particles<T, T>(ptcls, substep_property,
                                                   uh_t);
  }

  // Compute \vec{x} = \vec{x}_0 + \Delta t \sum^s_{i=1} b_i k_i
  for (std::size_t i = 0; i < num_steps; ++i)
    w[i] = b[i] * dt;
  set_positions(w);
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
/// @pre relocate::CellWalker<T>::supported(mesh), as for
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
/// @pre relocate::CellWalker<T>::supported(mesh), as for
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
  const leopart::relocate::PeriodicFacetPairing<T>& periodic,
  std::span<const std::int32_t> stop_facets = {})
{
  const std::array<std::int32_t, 1> xn{
    ptcls.property_handle(tableau.property_name_start("x"))};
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

/// Explicit Runge-Kutta step of the particles' positions by a method
/// in low-storage form. Each stage interpolates the velocity into the
/// register, moves the particles and relocates them. The relocation
/// must not stop particles at facets (see LowStorageTableau).
///
/// @tparam T Value type of the positions, of the velocity and of the
/// mesh geometry
/// @tparam S Value type of the tableau's coefficients and of time
/// @param ptcls The particles, whose properties include that of
/// LowStorageTableau::check_and_create_properties()
/// @param tableau The Runge-Kutta method
/// @param velocity_callback The velocity at a given time
/// @param relocation_callback Relocates the particles after their
/// positions change
/// @param t Time at the start of the step
/// @param dt Time step
template <std::floating_point T, std::floating_point S>
void rk(
  leopart::Particles<T>& ptcls,
  const LowStorageTableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  std::function<void(leopart::Particles<T>&)> relocation_callback,
  const S t, const S dt)
{
  dolfinx::common::Timer timer("leopart::advect::rk");

  // The register's handle stays valid through relocation
  const std::int32_t dx_property
    = ptcls.property_handle(tableau.property_name_dx());
  for (std::size_t s = 0; s < tableau.num_stages(); ++s)
  {
    // dx = A_s dx + h u(t_n + c_s h, x)
    std::shared_ptr<dolfinx::fem::Function<T>> uh_t
      = velocity_callback(t + tableau.c[s] * dt);
    leopart::transfer::accumulate_to_particles<T, T>(
      ptcls, ptcls.property(dx_property), static_cast<T>(tableau.A[s]),
      static_cast<T>(dt), uh_t);

    // x = x + B_s dx
    std::span<const T> dx = ptcls.property(dx_property).data();
    std::span<T> xp = ptcls.x().data();
    const T B_s = static_cast<T>(tableau.B[s]);
    for (std::size_t j = 0; j < xp.size(); ++j)
      xp[j] += B_s * dx[j];
    relocation_callback(ptcls);
  }
};

/// As the rk() of a LowStorageTableau, relocating the particles in
/// \p mesh with Particles::relocate(), which searches \p tree and
/// \p global_tree for particles whose walk fails. Particles are not
/// stopped at facets (see LowStorageTableau).
///
/// @pre relocate::CellWalker<T>::supported(mesh), as for
/// Particles::relocate(). On a mesh with gdim above tdim, use the rk()
/// taking a relocation callback, with Particles::relocate_bbox().
template <std::floating_point T, std::floating_point S>
void rk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  leopart::Particles<T>& ptcls,
  const LowStorageTableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  const S t, const S dt)
{
  std::function<void(leopart::Particles<T>&)> relocation_callback
    = [&mesh, &tree, &global_tree](leopart::Particles<T>& p)
  { p.relocate(mesh, tree, global_tree); };
  rk<T, S>(ptcls, tableau, velocity_callback, relocation_callback, t, dt);
};

/// As the rk() of a LowStorageTableau, relocating the particles in
/// \p mesh with Particles::relocate() with the periodic facets of
/// \p periodic. The register is a displacement, so no property is
/// translated with the positions.
///
/// @pre relocate::CellWalker<T>::supported(mesh), as for
/// Particles::relocate()
template <std::floating_point T, std::floating_point S>
void rk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  leopart::Particles<T>& ptcls,
  const LowStorageTableau<S>& tableau,
  std::function<std::shared_ptr<dolfinx::fem::Function<T>>(S)> velocity_callback,
  const S t, const S dt,
  const leopart::relocate::PeriodicFacetPairing<T>& periodic)
{
  std::function<void(leopart::Particles<T>&)> relocation_callback
    = [&mesh, &tree, &global_tree, &periodic](leopart::Particles<T>& p)
  { p.relocate(mesh, tree, global_tree, periodic, {}); };
  rk<T, S>(ptcls, tableau, velocity_callback, relocation_callback, t, dt);
};

} // namespace advect
} // namespace leopart