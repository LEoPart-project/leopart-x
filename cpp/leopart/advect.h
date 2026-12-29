// Copyright (c) 2020-2026 Jakob Maljaars, Chris Richardson and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <dolfinx.h>

#include <leopart/Particles.h>
#include <leopart/common/utils.h>
#include <leopart/transfer/interpolate.h>


namespace leopart
{
namespace advect
{

using leopart::utils::mdspan_t;

namespace impl
{
/// Add to the particles the properties that a Runge-Kutta step stores
/// its data in, of the value shape and type of the property that
/// evolves. Those that exist already are used. If this throws, no
/// property has been added.
///
/// @param particles The particles
/// @param names Names of the properties that evolve, "x" being the
/// positions
/// @param storage_names The names of the properties that store the data
/// of the property of a given name
/// @throws std::out_of_range if there is no property of a name
/// @throws std::invalid_argument if a property to store data in is one
/// that evolves, or exists with another value shape or type
template <std::floating_point U, typename StorageNames>
void create_storage(Particles<U>& particles,
                    const std::vector<std::string>& names,
                    StorageNames&& storage_names)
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
} // namespace impl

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
    impl::create_storage(particles, names, [this](const std::string& name)
    {
      std::vector<std::string> storage{property_name_start(name)};
      for (std::size_t i = 0; i < order; ++i)
        storage.push_back(property_name_substep(i, name));
      return storage;
    });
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
/// (2N) form of Williamson (1980). For each property y that evolves, the
/// particles carry one increment dy, whatever the number of stages,
/// where a Tableau's method carries the value at the start of the step
/// and the rate of change at every stage. Each stage s is
///
///   dy = A_s dy + h f(t_n + c_s h, y)
///   y = y + B_s dy
///
/// followed by a relocation if the positions evolve.
///
/// A step cannot stop particles at facets (the stop_facets of
/// Particles::relocate()): the increment does not see a stop, so the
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
  /// @param A Scale of the increment at each stage. The first, zero in
  /// every such method, is stored as zero whatever is given: a step
  /// does not read the increment left by the step before.
  /// @param B Weight of the increment in the property at each stage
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

  /// Name of the property holding the increment of a property
  ///
  /// @param name Name of the property that evolves, "x" being the
  /// positions
  std::string property_name_increment(const std::string& name) const
  {
    return name + "_increment";
  }

  /// Name of the property holding the rate of change of a property at
  /// the current stage, for a rate that cannot be accumulated into the
  /// increment as it is evaluated
  ///
  /// @param name Name of the property that evolves, "x" being the
  /// positions
  std::string property_name_rate(const std::string& name) const
  {
    return name + "_rate";
  }

  /// Ensure the particles have the properties that a step stores its
  /// data in, of the value shape and type of the property that evolves.
  /// Those that exist already are used, and a step overwrites them. If
  /// this throws, no property has been added.
  ///
  /// @param particles The particles
  /// @param names Names of the properties that evolve, "x" being the
  /// positions, each of which gets an increment
  /// @param rate_names Those of \p names that get a rate too
  /// @throws std::out_of_range if there is no property of a name
  /// @throws std::invalid_argument if a property to store data in is one
  /// that evolves, or exists with another value shape or type
  template <std::floating_point U>
  void check_and_create_properties(
    Particles<U>& particles, const std::vector<std::string>& names = {"x"},
    const std::vector<std::string>& rate_names = {}) const
  {
    impl::create_storage(particles, names, [&](const std::string& name)
    {
      std::vector<std::string> storage{property_name_increment(name)};
      if (std::ranges::find(rate_names, name) != rate_names.end())
        storage.push_back(property_name_rate(name));
      return storage;
    });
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

/// The rate of change of a property of the particles: a function on the
/// mesh, evaluated as by transfer::transfer_to_particles(), or a callback
/// that sets the property it is given to the rate at each particle
///
/// @tparam T Value type of the property, of the positions and of the
/// mesh geometry
template <std::floating_point T>
using Rate = std::variant<std::shared_ptr<const dolfinx::fem::Function<T>>,
                          std::function<void(Property<T>&)>>;

namespace impl
{
/// The property of a name, "x" being the positions
template <std::floating_point T>
Property<T>& evolving_property(Particles<T>& ptcls, const std::string& name)
{
  return name == "x" ? ptcls.x() : ptcls.property(name);
}

/// Set a property to a rate of change at each particle
template <std::floating_point T>
void evaluate_rate(const Particles<T>& ptcls, const Rate<T>& f,
                   Property<T>& k)
{
  if (const auto* u = std::get_if<0>(&f))
    transfer::transfer_to_particles<T, T>(ptcls, k, *u);
  else
    std::get<1>(f)(k);
}

/// Set y = y_n + dt sum_i w_i k_i over the stages whose weight is not
/// zero, a value at a time, so that no array of the particles' size is
/// allocated
template <std::floating_point T, std::floating_point S>
void set_state(Property<T>& y, const Property<T>& y_n,
               const std::vector<const Property<T>*>& k,
               std::span<const S> w, const S dt)
{
  std::vector<std::span<const T>> k_data;
  std::vector<T> weights;
  for (std::size_t i = 0; i < w.size(); ++i)
  {
    if (w[i] != 0)
    {
      k_data.push_back(k[i]->data());
      weights.push_back(static_cast<T>(dt * w[i]));
    }
  }
  std::span<const T> start = y_n.data();
  std::span<T> values = y.data();
  for (std::size_t j = 0; j < values.size(); ++j)
  {
    T sum = 0;
    for (std::size_t i = 0; i < k_data.size(); ++i)
      sum += weights[i] * k_data[i][j];
    values[j] = start[j] + sum;
  }
}
} // namespace impl

/// Advance properties y of the particles together one step of an
/// explicit Runge-Kutta method,
///
///   dy/dt = f(y, t),
///
/// where the positions may be one of the properties. All the rates of a
/// stage are evaluated before any property changes.
///
/// @tparam T Value type of the properties, of the positions and of the
/// mesh geometry
/// @tparam S Value type of the tableau's coefficients and of time
/// @param ptcls The particles, whose properties include those of
/// Tableau::check_and_create_properties() for the names of \p rates
/// @param tableau The Runge-Kutta method
/// @param rates The name of each property that evolves, "x" being the
/// positions, and its rate of change
/// @param stage_callback Called with each stage and its time before its
/// rates are evaluated, to update what they read. It may be empty.
/// @param relocate Relocates the particles, each time their positions
/// change. It translates the property_name_start("x") of the tableau with
/// particles that cross a periodic boundary.
/// @param t Time at the start of the step
/// @param dt Time step
/// @throws std::out_of_range if a property does not exist
/// @throws std::invalid_argument if a property's value type is not T
template <std::floating_point T, std::floating_point S>
void rk(Particles<T>& ptcls, const Tableau<S>& tableau,
        const std::vector<std::pair<std::string, Rate<T>>>& rates,
        const std::function<void(std::size_t, S)>& stage_callback,
        const std::function<void(Particles<T>&)>& relocate,
        const S t, const S dt)
{
  dolfinx::common::Timer timer("leopart::advect::rk");

  const std::size_t num_stages = tableau.order;
  std::span<const S> a(tableau.a);
  std::span<const S> b(tableau.b);
  std::span<const S> c(tableau.c);
  const bool moves = std::ranges::any_of(
    rates, [](const auto& rate) { return rate.first == "x"; });

  const auto y = [&](const std::string& name) -> Property<T>&
  { return impl::evolving_property(ptcls, name); };
  const auto y_n = [&](const std::string& name) -> Property<T>&
  { return ptcls.property(tableau.property_name_start(name)); };
  const auto k = [&](const std::string& name, std::size_t s) -> Property<T>&
  { return ptcls.property(tableau.property_name_substep(s, name)); };

  // Set y = y_n + dt sum_i w_i k_i for every property
  const auto set_state = [&](std::span<const S> w)
  {
    for (const auto& [name, f] : rates)
    {
      std::vector<const Property<T>*> k_i;
      for (std::size_t i = 0; i < w.size(); ++i)
        k_i.push_back(&k(name, i));
      impl::set_state<T, S>(y(name), y_n(name), k_i, w, dt);
    }
    if (moves)
      relocate(ptcls);
  };

  // y_n = y
  for (const auto& [name, f] : rates)
    std::ranges::copy(y(name).data(), y_n(name).data().begin());

  for (std::size_t s = 0; s < num_stages; ++s)
  {
    // y = y_n + dt sum_{i<s} a_si k_i
    if (s > 0)
      set_state(a.subspan(s * num_stages, s));

    // k_s = f(y, t + c_s dt)
    if (stage_callback)
      stage_callback(s, t + c[s] * dt);
    for (const auto& [name, f] : rates)
      impl::evaluate_rate(ptcls, f, k(name, s));
  }

  // y_{n+1} = y_n + dt sum_i b_i k_i
  set_state(b);
}

/// As the rk() of a Tableau, by a method in low-storage form
///
/// @param ptcls The particles, whose properties include those of
/// LowStorageTableau::check_and_create_properties() for the names of
/// \p rates, those whose rate is a callback being its `rate_names`
/// @param relocate As for a Tableau, except that no property is
/// translated, the increment being a displacement, and that it must not
/// stop particles at facets (see LowStorageTableau)
template <std::floating_point T, std::floating_point S>
void rk(Particles<T>& ptcls, const LowStorageTableau<S>& tableau,
        const std::vector<std::pair<std::string, Rate<T>>>& rates,
        const std::function<void(std::size_t, S)>& stage_callback,
        const std::function<void(Particles<T>&)>& relocate,
        const S t, const S dt)
{
  dolfinx::common::Timer timer("leopart::advect::rk");

  const bool moves = std::ranges::any_of(
    rates, [](const auto& rate) { return rate.first == "x"; });

  const auto y = [&](const std::string& name) -> Property<T>&
  { return impl::evolving_property(ptcls, name); };
  const auto dy = [&](const std::string& name) -> Property<T>&
  { return ptcls.property(tableau.property_name_increment(name)); };

  for (std::size_t s = 0; s < tableau.num_stages(); ++s)
  {
    if (stage_callback)
      stage_callback(s, t + tableau.c[s] * dt);

    // dy = A_s dy + dt f(y, t + c_s dt)
    const T A_s = static_cast<T>(tableau.A[s]);
    const T h = static_cast<T>(dt);
    for (const auto& [name, f] : rates)
    {
      if (const auto* u = std::get_if<0>(&f))
      {
        transfer::accumulate_to_particles<T, T>(ptcls, dy(name), A_s, h, *u);
        continue;
      }
      Property<T>& k = ptcls.property(tableau.property_name_rate(name));
      impl::evaluate_rate(ptcls, f, k);
      std::span<const T> rate = k.data();
      std::span<T> increment = dy(name).data();
      // What an earlier step left is not read, as it may be NaN
      for (std::size_t j = 0; j < increment.size(); ++j)
        increment[j] = (A_s == 0 ? T(0) : A_s * increment[j]) + h * rate[j];
    }

    // y = y + B_s dy
    const T B_s = static_cast<T>(tableau.B[s]);
    for (const auto& [name, f] : rates)
    {
      std::span<const T> increment = dy(name).data();
      std::span<T> values = y(name).data();
      for (std::size_t j = 0; j < values.size(); ++j)
        values[j] += B_s * increment[j];
    }
    if (moves)
      relocate(ptcls);
  }
}

} // namespace advect
} // namespace leopart
