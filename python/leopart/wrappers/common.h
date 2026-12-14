// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Field.h>
#include <leopart/Particles.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <dolfinx.h>
#include <dolfinx_wrappers/caster_mpi.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

/// The bindings of LEoPart-x: each function adds the bindings of one
/// part of the library to the module, and module.cpp calls them all.
namespace leopart_wrappers
{
namespace nb = nanobind;
using leopart::Field;
using leopart::Particles;

/// Array data argument: a C-contiguous array of exactly value type T
/// and \p ndim dimensions, viewed rather than copied. Bind it with
/// nb::arg(...).noconvert(), so that anything else is rejected rather
/// than converted.
template <typename T, std::size_t ndim = 1>
using array_view = nb::ndarray<const T, nb::ndim<ndim>, nb::c_contig>;

/// The data of an array_view, flattened row-major
template <typename T, typename... Args>
std::span<const T> as_span(const nb::ndarray<const T, Args...>& a)
{
  return std::span<const T>(a.data(), a.size());
}

/// The data of an optional array_view, empty if there is none
template <typename T, typename... Args>
std::span<const T>
as_span(const std::optional<nb::ndarray<const T, Args...>>& a)
{
  return a ? as_span(*a) : std::span<const T>();
}

/// Create a numpy array which takes ownership of the data of a
/// std::vector.
template <typename V>
auto as_nbarray(V&& x, std::size_t ndim, const std::size_t* shape)
{
  using _V = std::decay_t<V>;
  _V* ptr = new _V(std::forward<V>(x));
  return nb::ndarray<typename _V::value_type, nb::numpy>(
      ptr->data(), ndim, shape,
      nb::capsule(ptr, [](void* p) noexcept { delete (_V*)p; }));
}

template <typename V>
auto as_nbarray(V&& x, std::initializer_list<std::size_t> shape)
{
  return as_nbarray(std::forward<V>(x), shape.size(), shape.begin());
}

/// Getter of a read-only property viewing the std::vector<double>
/// member \p v of a C. Bind it with nb::rv_policy::reference_internal.
template <typename C>
auto vector_view(const std::vector<double> C::* v)
{
  return [v](const C& self)
  {
    return nb::ndarray<const double, nb::numpy>((self.*v).data(),
                                                {(self.*v).size()});
  };
}

/// Return generated points as a 2D numpy array and the associated cells
/// as a 1D numpy array
template <std::floating_point T>
auto points_and_cells(std::vector<T>&& x, std::vector<std::int32_t>&& cells,
                      const std::size_t xdim)
{
  const std::size_t n = cells.size();
  return std::make_tuple(as_nbarray(std::move(x), {n, xdim}),
                         as_nbarray(std::move(cells), {n}));
}

/// Handles of the particles' fields with the given names
/// @throws std::out_of_range if there is no such field
template <std::floating_point T>
std::vector<std::int32_t> field_handles(const Particles<T>& ptcls,
                                        const std::vector<std::string>& names)
{
  std::vector<std::int32_t> handles;
  handles.reserve(names.size());
  for (const std::string& name : names)
    handles.push_back(ptcls.field_handle(name));
  return handles;
}

/// NumPy names of particle_value_types, each after \p prefix, as
/// "a, b, ... or z"
inline std::string value_type_names(std::string_view prefix = "")
{
  std::vector<std::string> names;
  leopart::for_each_value_type(
    [&]<class U>()
    {
      names.push_back(std::string(prefix)
                      + std::string(leopart::value_type_name<U>()));
    });
  std::string list;
  for (std::size_t i = 0; i < names.size(); ++i)
  {
    if (i > 0)
      list += (i + 1 == names.size()) ? " or " : ", ";
    list += names[i];
  }
  return list;
}

/// Fields and particles
void particles(nb::module_& m);

/// Generation of particles and balancing of their numbers per cell
void generation(nb::module_& m);

/// Output
void io(nb::module_& m);

/// Interpolation at particles and projection onto functions
void transfer(nb::module_& m);

/// Forms of sums over particles
void forms(nb::module_& m);

/// Runge-Kutta tableaus and advection
void advect(nb::module_& m);

/// Periodic boundaries and the trees of relocation
void relocate(nb::module_& m);
} // namespace leopart_wrappers
