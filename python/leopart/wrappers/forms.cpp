// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/forms/expression.h>
#include <leopart/forms/forms.h>
#include <leopart/transfer/interpolate.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// The coefficients of a particle form from a list, each an array of
/// the values at the particles or a function of the mesh with whether
/// the coefficient is its gradient
template <std::floating_point T>
std::vector<leopart::forms::Coefficient<T, T>>
as_coefficients(nb::list coefficients)
{
  // Views of the arrays, which a conversion would not give.
  // The rows of an array may be the leading columns of a wider
  // one's.
  std::vector<leopart::forms::Coefficient<T, T>> data;
  for (nb::handle array : coefficients)
  {
    // A function and whether it is its gradient
    if (nb::isinstance<nb::tuple>(array))
    {
      const auto [f, gradient] = nb::cast<std::pair<
          std::shared_ptr<const dolfinx::fem::Function<T>>, bool>>(
        array, false);
      data.push_back(
        leopart::forms::FunctionValues<T, T>{f, gradient});
      continue;
    }
    const auto values
      = nb::cast<nb::ndarray<const T, nb::ndim<2>>>(array, false);
    const std::size_t rows = values.shape(0);
    const std::size_t value_size = values.shape(1);
    // NumPy's strides mean nothing along an axis of one entry
    // or in an array of none
    const std::int64_t stride
      = rows > 1 ? values.stride(0)
                 : static_cast<std::int64_t>(value_size);
    if ((rows > 0 and value_size > 1 and values.stride(1) != 1)
        or stride < static_cast<std::int64_t>(value_size))
    {
      throw nb::type_error(
        "A coefficient's values at the particles are an array "
        "with contiguous rows, in the order of the particles.");
    }
    data.push_back(leopart::forms::ParticleValues<T>{
      std::span<const T>(
        values.data(),
        rows > 0 ? (rows - 1) * stride + value_size : 0),
      value_size, static_cast<std::size_t>(stride)});
  }
  return data;
}

/// Bind the forms of sums over particles in a mesh of geometry type T
template <std::floating_point T>
void declare_forms(nb::module_& m)
{
  m.def("mass_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax)
        { return leopart::forms::mass_form<T, T>(V, pax); },
        nb::arg("V"), nb::arg("particles"), nb::keep_alive<0, 2>());
  m.def("load_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax, const Property<T>& property)
        { return leopart::forms::load_form<T, T>(V, pax, property); },
        nb::arg("V"), nb::arg("particles"), nb::arg("prop"),
        nb::keep_alive<0, 2>(), nb::keep_alive<0, 3>());
  m.def("cell_coefficients",
        [](const dolfinx::fem::FunctionSpace<T>& V)
        {
          std::shared_ptr<const dolfinx::mesh::Topology> topology
            = V.mesh()->topology();
          std::vector<T> cells = leopart::forms::cell_coefficients<T>(
            topology->index_map(topology->dim())->size_local());
          const std::size_t n = cells.size();
          return as_nbarray(std::move(cells), {n, 1});
        },
        nb::arg("V"));
  m.def("cell_coefficients",
        [](const dolfinx::mesh::Mesh<T>& mesh)
        {
          std::shared_ptr<const dolfinx::mesh::Topology> topology
            = mesh.topology();
          std::vector<T> cells = leopart::forms::cell_coefficients<T>(
            topology->index_map(topology->dim())->size_local());
          const std::size_t n = cells.size();
          return as_nbarray(std::move(cells), {n, 1});
        },
        nb::arg("mesh"));
  m.def("particle_form",
        [](const std::vector<
             std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>>& spaces,
           std::shared_ptr<const dolfinx::mesh::Mesh<T>> mesh,
           const Particles<T>& pax, std::uintptr_t integrand,
           nb::list coefficients, std::array<bool, 2> gradients)
        {
          const std::vector<leopart::forms::Coefficient<T, T>> data
            = as_coefficients<T>(coefficients);
          return leopart::forms::particle_form<T, T>(
            spaces, mesh, pax,
            reinterpret_cast<leopart::forms::integrand_fn<T, T>>(
              integrand),
            data, gradients);
        },
        nb::arg("spaces"), nb::arg("mesh"), nb::arg("particles"),
        nb::arg("integrand"), nb::arg("coefficients"),
        nb::arg("gradients") = std::array<bool, 2>{false, false},
        nb::keep_alive<0, 3>(), nb::keep_alive<0, 5>());
  m.def("evaluate_expression",
        [](const dolfinx::mesh::Mesh<T>& mesh, const Particles<T>& pax,
           std::uintptr_t integrand, nb::list coefficients,
           nb::ndarray<const T, nb::ndim<1>, nb::c_contig> constants,
           std::size_t value_size, Property<T>& property)
        {
          leopart::forms::evaluate_expression<T, T>(
            mesh, pax,
            reinterpret_cast<leopart::forms::integrand_fn<T, T>>(
              integrand),
            as_coefficients<T>(coefficients),
            std::span<const T>(constants.data(), constants.size()),
            value_size, property);
        },
        nb::arg("mesh"), nb::arg("particles"), nb::arg("integrand"),
        nb::arg("coefficients"), nb::arg("constants").noconvert(),
        nb::arg("value_size"), nb::arg("prop"));
  m.def("evaluate_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> shape
            = f->function_space()->element()->value_shape();
          Property<T> values("", std::vector(shape.begin(), shape.end()),
                             num_particles);
          leopart::transfer::transfer_to_particles<T, T>(pax, values, f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"));

  m.def("evaluate_gradient_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> value_shape
            = f->function_space()->element()->value_shape();
          std::vector<std::size_t> shape(value_shape.begin(),
                                         value_shape.end());
          shape.push_back(f->function_space()->mesh()->geometry().dim());
          Property<T> values("", shape, num_particles);
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, values,
                                                                  f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"));

  m.def("evaluate_value_and_gradient_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> value_shape
            = f->function_space()->element()->value_shape();
          std::vector<std::size_t> shape(value_shape.begin(),
                                         value_shape.end());
          Property<T> values("", shape, num_particles);
          shape.push_back(f->function_space()->mesh()->geometry().dim());
          Property<T> gradients("", shape, num_particles);
          leopart::transfer::transfer_value_and_gradient_to_particles<T, T>(
            pax, values, gradients, f);
          std::span<const T> u = values.data();
          std::span<const T> g = gradients.data();
          return std::pair(
            as_nbarray(std::vector<T>(u.begin(), u.end()),
                       {num_particles, values.value_size()}),
            as_nbarray(std::vector<T>(g.begin(), g.end()),
                       {num_particles, gradients.value_size()}));
        },
        nb::arg("particles"), nb::arg("f"));
}
} // namespace

void leopart_wrappers::forms(nb::module_& m)
{
  declare_forms<float>(m);
  declare_forms<double>(m);
}
