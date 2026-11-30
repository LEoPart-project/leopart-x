// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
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

/// The value types of the fields particles carry. The only list of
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
class Field
{
public:
  /// Constructor
  Field(std::string name_desc, const std::vector<std::size_t>& value_shape, std::size_t n) :
    name(name_desc), _value_shape(value_shape)
  {
    _value_size = 1;
    for (std::size_t q : value_shape)
      _value_size *= q;
    _data.resize(_value_size * n);
  }

  // Copy constructor
  Field(const Field& field) = delete;

  /// Move constructor
  Field(Field&& field) = default;

  /// Destructor
  ~Field() = default;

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

  /// Get the associated field data (const)
  std::span<const T> data() const { return std::span<const T>(_data); }

  /// Get the associated field data (non-const)
  std::span<T> data() { return std::span<T>(_data); };

  /// Value shape
  const std::vector<std::size_t>& value_shape() const { return _value_shape; };

  /// Value size = product(value_shape). This is a convenience function, giving
  /// the cached value_size.
  std::size_t value_size() const { return _value_size; };

  /// Total size of data - should be number of particles or more
  /// if some have been deleted (this will leave some unindexed, invalid
  /// entries).
  std::size_t size() const { return _data.size() / _value_size; };

  /// Resize. Increase storage for data for new particles.
  void resize(std::size_t n)  { _data.resize(n * _value_size); };

  /// Replace the data with that of particles src[0], src[1], ..., in
  /// that order. Particles not listed in src are dropped.
  /// @note Reallocates storage, so spans and views of the data are
  /// invalidated.
  void gather(std::span<const std::int32_t> src)
  {
    std::vector<T> gathered(src.size() * _value_size);
    for (std::size_t i = 0; i < src.size(); ++i)
      std::copy_n(_data.begin() + src[i] * _value_size, _value_size,
                  gathered.begin() + i * _value_size);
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
struct any_field;

template <class... U>
struct any_field<type_list<U...>>
{
  using type = std::variant<Field<U>...>;
};
} // namespace impl

/// A field of any of particle_value_types
using AnyField = impl::any_field<particle_value_types>::type;

/// Name of the field
inline const std::string& name(const AnyField& f)
{
  return std::visit([](const auto& g) -> const std::string& { return g.name; },
                    f);
}

/// Name of the field's value type, as NumPy names it
inline std::string_view value_type_name(const AnyField& f)
{
  return std::visit(
    []<class T>(const Field<T>&) { return value_type_name<T>(); }, f);
}
} // namespace leopart
