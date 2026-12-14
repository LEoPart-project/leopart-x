// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/forms/forms.h>
#include <leopart/transfer/interpolate.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind the forms of sums over particles in a mesh of geometry type T
template <std::floating_point T>
void declare_forms(nb::module_& m)
{
  m.def("mass_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax)
        { return leopart::forms::mass_form<T, T>(V, pax); },
        nb::arg("V"), nb::arg("particles"), nb::keep_alive<0, 2>(),
        "The bilinear form of the particles' mass matrix on V, M_ij = "
        "sum_p phi_i(x_p) phi_j(x_p), as a DOLFINx C++ form of one cell "
        "integral over the owned cells. On a blocked space each block "
        "has this matrix. V may be continuous; its basis must be "
        "scalar-valued, possibly blocked, and mapped by the identity. "
        "Assemble it with the coefficients of cell_coefficients, and "
        "not with those that DOLFINx packs for a form. It holds views "
        "of the particles' positions and cells as they are now: create "
        "it again once particles have been relocated, added or deleted.");
  m.def("load_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax, const Field<T>& field)
        { return leopart::forms::load_form<T, T>(V, pax, field); },
        nb::arg("V"), nb::arg("particles"), nb::arg("field"),
        nb::keep_alive<0, 2>(), nb::keep_alive<0, 3>(),
        "The linear form of the load vector of a field of the particles "
        "on V, b_i = sum_p phi_i(x_p) u_p, as a DOLFINx C++ form. On a "
        "blocked space, block k is the load of the field's kth "
        "component, and the field's value size is the block size. The "
        "space and the form's use are as for mass_form; it also holds a "
        "view of the field's data.");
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
        nb::arg("V"),
        "The coefficients that a particle form on V is assembled with: "
        "the index of each owned cell of V's mesh, in the form's scalar "
        "type, shape (number of cells, 1). Raises RuntimeError if the "
        "scalar type does not hold every index exactly (float32 past "
        "2^24 cells).");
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
        nb::arg("mesh"),
        "As cell_coefficients of a function space, for a particle form "
        "on the mesh.");
  m.def("particle_form",
        [](const std::vector<
             std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>>& spaces,
           std::shared_ptr<const dolfinx::mesh::Mesh<T>> mesh,
           const Particles<T>& pax, std::uintptr_t integrand,
           nb::list coefficients, std::array<bool, 2> gradients)
        {
          // Views of the arrays, which a conversion would not give.
          // The rows of an array may be the leading columns of a wider
          // one's.
          std::vector<leopart::forms::ParticleValues<T>> data;
          for (nb::handle array : coefficients)
          {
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
            data.push_back(
              {std::span<const T>(
                 values.data(),
                 rows > 0 ? (rows - 1) * stride + value_size : 0),
               value_size, static_cast<std::size_t>(stride)});
          }
          return leopart::forms::particle_form<T, T>(
            spaces, mesh, pax,
            reinterpret_cast<leopart::forms::integrand_fn<T, T>>(
              integrand),
            data, gradients);
        },
        nb::arg("spaces"), nb::arg("mesh"), nb::arg("particles"),
        nb::arg("integrand"), nb::arg("coefficients"),
        nb::arg("gradients") = std::array<bool, 2>{false, false},
        nb::keep_alive<0, 3>(), nb::keep_alive<0, 5>(),
        "The form of the sum over the particles of an integrand given at "
        "a point, as a DOLFINx C++ form: bilinear with two spaces (test, "
        "trial), linear with one and a functional with none. integrand "
        "is the address of a kernel with the signature of UFCx's "
        "tabulate_tensor that computes the integrand on the reference "
        "cell with every argument and coefficient constant on it, and "
        "coefficients lists, in the kernel's order, each coefficient's "
        "values at the particles, shape (number of particles, value "
        "size), of the form's dtype: an array of the values or the "
        "leading columns of a wider one, as particles.x().data()[:, :2] "
        "is of the positions. Each space is as for mass_form, or a "
        "mixed space of such spaces, whose components are the blocks of "
        "its spaces. gradients tells, for the test and for the trial "
        "function, whether the kernel is in its gradient too: its tensor "
        "then has the function's components once for the value and once "
        "more for the derivative in each direction. Assemble "
        "it with the coefficients of cell_coefficients and the constants "
        "that the kernel reads. It holds views of the particles and of "
        "the arrays as they are now. See leopart.forms.form, which "
        "generates the kernel from a UFL form.");
  m.def("evaluate_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> shape
            = f->function_space()->element()->value_shape();
          Field<T> values("", std::vector(shape.begin(), shape.end()),
                          num_particles);
          leopart::transfer::transfer_to_particles<T, T>(pax, values, f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"),
        "The function at the particles, as transfer_to_particles gives "
        "it, in a new array of shape (number of particles, value size).");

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
          Field<T> values("", shape, num_particles);
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, values,
                                                                  f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"),
        "The gradient of the function at the particles, as "
        "transfer_gradient_to_particles gives it, in a new array of "
        "shape (number of particles, value size * geometric dimension).");

  m.def("evaluate_value_and_gradient_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> value_shape
            = f->function_space()->element()->value_shape();
          std::vector<std::size_t> shape(value_shape.begin(),
                                         value_shape.end());
          Field<T> values("", shape, num_particles);
          shape.push_back(f->function_space()->mesh()->geometry().dim());
          Field<T> gradients("", shape, num_particles);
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
        nb::arg("particles"), nb::arg("f"),
        "The function and its gradient at the particles, as "
        "evaluate_at_particles and evaluate_gradient_at_particles give "
        "them, with the particles pulled back to their cells once for "
        "both.");
}
} // namespace

void leopart_wrappers::forms(nb::module_& m)
{
  declare_forms<float>(m);
  declare_forms<double>(m);
}
