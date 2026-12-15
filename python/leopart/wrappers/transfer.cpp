// Copyright (c) 2026 Nathan Sime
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
        [](const Particles<T>& pax, Field<T>& field,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_to_particles<T, T>(pax, field, f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("f"));
  m.def("accumulate_to_particles",
        [](const Particles<T>& pax, Field<T>& field, const T field_scale,
           const T f_scale, std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::accumulate_to_particles<T, T>(
            pax, field, field_scale, f_scale, f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("field_scale"),
        nb::arg("f_scale"), nb::arg("f"),
        "As transfer_to_particles, setting field to field_scale * field "
        "+ f_scale * f at the particles in one pass. With field_scale "
        "zero the field is not read.");
  m.def("transfer_gradient_to_particles",
        [](const Particles<T>& pax, Field<T>& field,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, field,
                                                                  f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("f"),
        "Set field to the gradient of f at the particles. The field has "
        "the value size of f times the geometric dimension of the mesh, "
        "each component of f followed by its derivative in each "
        "direction, as ufl.grad(f) has. f is as for "
        "transfer_to_particles, except that a space whose basis is not "
        "mapped from the reference cell by the identity, such as "
        "Raviart-Thomas, is supported on affine cells only.");
  m.def("transfer_to_function",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Field<T>& field)
        {
          leopart::transfer::transfer_to_function<T, T>(f, pax, field);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("field"));
  m.def("transfer_to_function_constrained",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Field<T>& field,
           const T lb, const T ub)
        {
          leopart::transfer::transfer_to_function_constrained<T, T>(
            f, pax, field, lb, ub);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("field"),
        nb::arg("lb"), nb::arg("ub"));

  // Static condensation of the PDE-constrained projection
  using StaticCondensation = leopart::projection::StaticCondensation<T, T>;
  const std::string condensation_name = "StaticCondensation_" + type_name;
  nb::class_<StaticCondensation>(
    m, condensation_name.c_str(),
    "The static condensation of the PDE-constrained projection of a "
    "particle field onto W, with Lagrange multiplier in T, for matrices "
    "and vectors of this dtype. L and H are matrices with the sparsity "
    "patterns of the blocks that couple W and T to the flux variable. "
    "See leopart.projection.PDEStaticCondensation, which creates it.")
    .def(nb::init<std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  const dolfinx::la::MatrixCSR<T>&,
                  const dolfinx::la::MatrixCSR<T>&>(),
         nb::arg("W"), nb::arg("T"), nb::arg("L"), nb::arg("H"))
    .def("insert_sparsity", &StaticCondensation::insert_sparsity,
         nb::arg("pattern"),
         "Insert the nonzeros of the condensed matrix into a sparsity "
         "pattern on the space of the flux variable.")
    .def(
      "assemble",
      [](StaticCondensation& self, dolfinx::la::MatrixCSR<T>& A,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> b, const Particles<T>& pax,
         const Field<T>& field, const dolfinx::la::MatrixCSR<T>& N,
         const dolfinx::la::MatrixCSR<T>& G,
         const dolfinx::la::MatrixCSR<T>& L,
         const dolfinx::la::MatrixCSR<T>& H,
         std::optional<array_view<T>> Q, array_view<T> R)
      {
        self.assemble(A.mat_add_values(), std::span<T>(b.data(), b.size()),
                      pax, field, N, G, L, H, as_span(Q), as_span(R));
      },
      nb::arg("A"), nb::arg("b").noconvert(), nb::arg("particles"),
      nb::arg("field"), nb::arg("N"), nb::arg("G"), nb::arg("L"),
      nb::arg("H"), nb::arg("Q").noconvert().none(),
      nb::arg("R").noconvert(),
      "Add what eliminating the cells' unknowns contributes to the system "
      "of the flux variable, -C^T K^-1 C to the matrix A and -C^T K^-1 f "
      "to the array b, from the assembled blocks N, G, L and H, the "
      "arrays of the vectors Q (or None) and R, and the particles' mass "
      "matrix and the load vector of their scalar field. Neither A nor b "
      "is zeroed or finalised. Raises RuntimeError if a cell's system is "
      "singular.")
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
      nb::arg("lam").noconvert(),
      "Set the DoFs of the owned cells in the arrays of the projection "
      "and of the Lagrange multiplier, from the array of the flux "
      "variable that solves the system of the last assemble, with its "
      "ghosts up to date.");
}
} // namespace

void leopart_wrappers::transfer(nb::module_& m)
{
  declare_transfer<float>(m);
  declare_transfer<double>(m);
}
