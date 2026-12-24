// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <vector>
#include <string>
#include <span>
#include <string_view>
#include <type_traits>
#include <variant>


namespace leopart
{

/// A list of types
template <class... U>
struct type_list
{
};

/// The value types of the properties particles carry. The only list of
/// them: everything else, including the Python bindings, follows it.
using particle_value_types
  = type_list<double, float, std::int8_t, std::int32_t, std::int64_t>;

namespace impl
{
template <class T, class L>
struct contains;

template <class T, class... U>
struct contains<T, type_list<U...>>
  : std::bool_constant<(std::same_as<T, U> || ...)>
{
};
} // namespace impl

/// One of particle_value_types
template <class T>
concept particle_value_type = impl::contains<T, particle_value_types>::value;

/// Call f.template operator()<U>() for each U of particle_value_types,
/// in order
template <class F>
constexpr void for_each_value_type(F&& f)
{
  [&f]<class... U>(type_list<U...>)
  { (f.template operator()<U>(), ...); }(particle_value_types{});
}

/// Name of a value type, as NumPy names it
template <particle_value_type T>
constexpr std::string_view value_type_name()
{
  if constexpr (std::same_as<T, double>)
    return "float64";
  else if constexpr (std::same_as<T, float>)
    return "float32";
  else if constexpr (std::same_as<T, std::int8_t>)
    return "int8";
  else if constexpr (std::same_as<T, std::int32_t>)
    return "int32";
  else if constexpr (std::same_as<T, std::int64_t>)
    return "int64";
  else
    static_assert(sizeof(T) == 0, "No name for this value type");
}

template <particle_value_type T>
class Property
{
public:
  /// Constructor
  Property(std::string name_desc, const std::vector<std::size_t>& value_shape, std::size_t n) :
    name(name_desc), _value_shape(value_shape)
  {
    _value_size = 1;
    for (std::size_t q : value_shape)
      _value_size *= q;
    _data.resize(_value_size * n);
  }

  // Copy constructor
  Property(const Property& property) = delete;

  /// Move constructor
  Property(Property&& property) = default;

  /// Destructor
  ~Property() = default;

  /// Get the data for a given particle p (const)
  std::span<const T> data(std::size_t p) const
  {
    return std::span<const T>(_data).subspan(_value_size * p, _value_size);
  }

  /// Get the data for a given particle p (non-const)
  std::span<T> data(std::size_t p)
  {
    return std::span<T>(_data).subspan(_value_size * p, _value_size);
  }

  /// Get the associated property data (const)
  std::span<const T> data() const { return std::span<const T>(_data); }

  /// Get the associated property data (non-const)
  std::span<T> data() { return std::span<T>(_data); };

  /// Value shape
  const std::vector<std::size_t>& value_shape() const { return _value_shape; };

  /// Value size = product(value_shape). This is a convenience function, giving
  /// the cached value_size.
  std::size_t value_size() const { return _value_size; };

  /// Number of particles the property holds values for
  std::size_t size() const { return _data.size() / _value_size; };

  /// Replace the data with that of particles src[0], src[1], ..., in
  /// that order. Particles not listed in src are dropped.
  ///
  /// An index s >= size() refers to row r = s - size() of \p rows,
  /// which holds \p stride values per row (value_size() if \p stride is
  /// zero). The first min(stride, value_size()) values of the row are
  /// copied and any further values are zero. If \p rows is empty, such
  /// particles are zero.
  /// @note Reallocates storage, so spans and views of the data are
  /// invalidated.
  void gather(std::span<const std::int32_t> src, std::span<const T> rows = {},
              std::size_t stride = 0)
  {
    if (stride == 0)
      stride = _value_size;
    const std::size_t num_own = size();
    const std::size_t ncopy = std::min(stride, _value_size);
    std::vector<T> gathered(src.size() * _value_size);
    for (std::size_t i = 0; i < src.size(); ++i)
    {
      const std::size_t s = src[i];
      auto dst = gathered.begin() + i * _value_size;
      if (s < num_own)
        std::copy_n(_data.begin() + s * _value_size, _value_size, dst);
      else if (!rows.empty())
        std::copy_n(rows.begin() + (s - num_own) * stride, ncopy, dst);
    }
    _data = std::move(gathered);
  }

  /// Text name
  std::string name;

private:
  // Shape
  std::vector<std::size_t> _value_shape;
  std::size_t _value_size;

  // Storage, using vector because it is easier to resize.
  std::vector<T> _data;
};

namespace impl
{
template <class L>
struct any_property;

template <class... U>
struct any_property<type_list<U...>>
{
  using type = std::variant<Property<U>...>;
};
} // namespace impl

/// A property of any of particle_value_types
using AnyProperty = impl::any_property<particle_value_types>::type;

namespace impl
{
template <class L>
struct any_values;

template <class... U>
struct any_values<type_list<U...>>
{
  using type = std::variant<std::span<const U>...>;
};
} // namespace impl

/// Read-only values of any of particle_value_types, such as the initial
/// values of a property for particles being added
using AnyValues = impl::any_values<particle_value_types>::type;

/// Name of the property
inline const std::string& name(const AnyProperty& f)
{
  return std::visit([](const auto& g) -> const std::string& { return g.name; },
                    f);
}

/// Name of the property's value type, as NumPy names it
inline std::string_view value_type_name(const AnyProperty& f)
{
  return std::visit(
    []<class T>(const Property<T>&) { return value_type_name<T>(); }, f);
}
} // namespace leopart
