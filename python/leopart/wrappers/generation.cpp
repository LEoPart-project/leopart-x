// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/balance.h>
#include <leopart/generation.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind the functions that generate particles in a mesh of geometry
/// type T and balance their numbers
template <std::floating_point T>
void declare_generation(nb::module_& m)
{
  m.def("mesh_fill",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           std::size_t np_per_cell, const std::optional<std::size_t>& seed,
           leopart::generation::CellKey key)
        {
          auto [xp_all, np_cells]
            = leopart::generation::mesh_fill(mesh, np_per_cell, seed, key);
          return points_and_cells(std::move(xp_all), std::move(np_cells),
                                  mesh.geometry().dim());
        },
        nb::arg("mesh"), nb::arg("np_per_cell"),
        nb::arg("seed").none() = nb::none(),
        nb::arg("key") = leopart::generation::CellKey::original_index);
  m.def("mesh_fill",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           array_view<std::int32_t> np_per_cell,
           array_view<std::int32_t> cells,
           const std::optional<std::size_t>& seed,
           leopart::generation::CellKey key)
        {
          auto [xp_all, np_cells] = leopart::generation::mesh_fill(
            mesh, as_span(np_per_cell), as_span(cells), seed, key);
          return points_and_cells(std::move(xp_all), std::move(np_cells),
                                  mesh.geometry().dim());
        },
        nb::arg("mesh"), nb::arg("np_per_cell").noconvert(),
        nb::arg("cells").noconvert(), nb::arg("seed").none() = nb::none(),
        nb::arg("key") = leopart::generation::CellKey::original_index);
  m.def("generate_at_dof_coords",
        [](const dolfinx::fem::FunctionSpace<T>& V)
        {
          auto [xp_all, np_cells]
            = leopart::generation::generate_at_dof_coords(V);
          return points_and_cells(std::move(xp_all), std::move(np_cells), 3);
        },
        nb::arg("V"));
  m.def("claim_from_global_points",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           const dolfinx::geometry::BoundingBoxTree<T>& tree,
           array_view<T, 2> x)
        {
          auto [indices, cells]
            = leopart::generation::claim_from_global_points(
              mesh, tree, as_span(x), x.shape(1));
          const std::size_t n = indices.size();
          return std::make_tuple(as_nbarray(std::move(indices), {n}),
                                 as_nbarray(std::move(cells), {n}));
        },
        nb::arg("mesh"), nb::arg("tree"), nb::arg("x").noconvert());

  m.def("find_deficient_cells",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax)
        {
          std::vector<std::int32_t> cells
            = leopart::balance::find_deficient_cells<T, T>(f, pax);
          const std::size_t n = cells.size();
          return as_nbarray(std::move(cells), {n});
        },
        nb::arg("f"), nb::arg("particles"));
  m.def("balance_particles_per_cell",
        [](Particles<T>& pax, const dolfinx::mesh::Mesh<T>& mesh,
           std::int32_t np_min, std::int32_t np_max,
           const std::vector<
             std::pair<std::string,
                       std::shared_ptr<dolfinx::fem::Function<T>>>>&
             functions,
           leopart::generation::CellKey key)
        {
          std::vector<leopart::balance::PropertyFunction<T>> property_functions;
          for (const auto& [name, f] : functions)
            property_functions.emplace_back(pax.property_handle(name), f);
          return leopart::balance::particles_per_cell<T>(
            pax, mesh, np_min, np_max, property_functions, key);
        },
        nb::arg("particles"), nb::arg("mesh"), nb::arg("np_min"),
        nb::arg("np_max"),
        nb::arg("functions")
          = std::vector<
            std::pair<std::string,
                      std::shared_ptr<dolfinx::fem::Function<T>>>>(),
        nb::arg("key") = leopart::generation::CellKey::original_index);
}
} // namespace

void leopart_wrappers::generation(nb::module_& m)
{
  // Before the functions that take it as a default argument
  nb::enum_<leopart::generation::CellKey>(m, "CellKey")
      .value("original_index", leopart::generation::CellKey::original_index)
      .value("global_index", leopart::generation::CellKey::global_index);

  declare_generation<float>(m);
  declare_generation<double>(m);

  // Generation functions
  m.def("disc",
        [](std::array<double, 2> centre, double radius, double spacing)
        {
          auto [x, areas]
            = leopart::generation::disc<double>(centre, radius, spacing);
          const std::size_t n = areas.size();
          return std::make_tuple(as_nbarray(std::move(x), {n, 2}),
                                 as_nbarray(std::move(areas), {n}));
        },
        nb::arg("centre"), nb::arg("radius"), nb::arg("spacing"));
  m.def("random_reference_tetrahedron",
        [](const std::size_t n, const std::size_t seed)
        {
          std::vector<double> x(n * 3);
          leopart::generation::SplitMix64 rng;
          rng.seed(seed, 0);
          leopart::generation::random_reference_tetrahedron<double>(rng, x);
          return as_nbarray(std::move(x), {n, 3});
        },
        nb::arg("n"), nb::arg("seed"));
  m.def("random_reference_triangle",
        [](const std::size_t n, const std::size_t seed)
        {
          std::vector<double> x(n * 2);
          leopart::generation::SplitMix64 rng;
          rng.seed(seed, 0);
          leopart::generation::random_reference_triangle<double>(rng, x);
          return as_nbarray(std::move(x), {n, 2});
        },
        nb::arg("n"), nb::arg("seed"));
}
