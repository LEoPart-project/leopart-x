// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/transfer/interpolate.h>
#include <leopart/transfer/l2_projection.h>
#include <leopart/transfer/pde_projection.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind the transfers between functions and particles in a mesh of
/// geometry type T
template <std::floating_point T>
void declare_transfer(nb::module_& m)
{
  const std::string type_name(leopart::value_type_name<T>());

  m.def("transfer_to_particles",
        [](const Particles<T>& pax, Property<T>& property,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_to_particles<T, T>(pax, property, f);
        },
        nb::arg("particles"), nb::arg("prop"), nb::arg("f"));
  m.def("accumulate_to_particles",
        [](const Particles<T>& pax, Property<T>& property,
           const T property_scale, const T f_scale,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::accumulate_to_particles<T, T>(
            pax, property, property_scale, f_scale, f);
        },
        nb::arg("particles"), nb::arg("prop"), nb::arg("prop_scale"),
        nb::arg("f_scale"), nb::arg("f"));
  m.def("transfer_gradient_to_particles",
        [](const Particles<T>& pax, Property<T>& property,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, property,
                                                                  f);
        },
        nb::arg("particles"), nb::arg("prop"), nb::arg("f"));
  m.def("transfer_to_function",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Property<T>& property,
           std::optional<array_view<std::int32_t>> cells)
        {
          leopart::transfer::transfer_to_function<T, T>(
            f, pax, property,
            cells ? std::optional(as_span(*cells)) : std::nullopt);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("prop"),
        nb::arg("cells").noconvert().none() = nb::none());
  m.def("transfer_to_function_constrained",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Property<T>& property,
           const T lb, const T ub)
        {
          leopart::transfer::transfer_to_function_constrained<T, T>(
            f, pax, property, lb, ub);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("prop"),
        nb::arg("lb"), nb::arg("ub"));

  // Static condensation of the PDE-constrained projection
  using StaticCondensation = leopart::projection::StaticCondensation<T, T>;
  const std::string condensation_name = "StaticCondensation_" + type_name;
  nb::class_<StaticCondensation>(m, condensation_name.c_str())
    .def(nb::init<std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  const dolfinx::la::MatrixCSR<T>&,
                  const dolfinx::la::MatrixCSR<T>&>(),
         nb::arg("W"), nb::arg("T"), nb::arg("L"), nb::arg("H"))
    .def("insert_sparsity", &StaticCondensation::insert_sparsity,
         nb::arg("pattern"))
    .def(
      "assemble",
      [](StaticCondensation& self, dolfinx::la::MatrixCSR<T>& A,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> b, const Particles<T>& pax,
         const Property<T>& property, const dolfinx::la::MatrixCSR<T>& N,
         const dolfinx::la::MatrixCSR<T>& G,
         const dolfinx::la::MatrixCSR<T>& L,
         const dolfinx::la::MatrixCSR<T>& H,
         std::optional<array_view<T>> Q, array_view<T> R)
      {
        self.assemble(A.mat_add_values(), std::span<T>(b.data(), b.size()),
                      pax, property, N, G, L, H, as_span(Q), as_span(R));
      },
      nb::arg("A"), nb::arg("b").noconvert(), nb::arg("particles"),
      nb::arg("prop"), nb::arg("N"), nb::arg("G"), nb::arg("L"),
      nb::arg("H"), nb::arg("Q").noconvert().none(),
      nb::arg("R").noconvert())
    .def(
      "backsubstitute",
      [](const StaticCondensation& self, array_view<T> psibar,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> psi,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> lambda)
      {
        self.backsubstitute(as_span(psibar),
                            std::span<T>(psi.data(), psi.size()),
                            std::span<T>(lambda.data(), lambda.size()));
      },
      nb::arg("psibar").noconvert(), nb::arg("psi").noconvert(),
      nb::arg("lam").noconvert());
}
} // namespace

void leopart_wrappers::transfer(nb::module_& m)
{
  declare_transfer<float>(m);
  declare_transfer<double>(m);
}
