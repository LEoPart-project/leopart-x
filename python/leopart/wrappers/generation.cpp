// Copyright (c) 2026 Nathan Sime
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
        nb::arg("key") = leopart::generation::CellKey::original_index,
        "Generate np_per_cell particles at random positions in each "
        "owned cell, as mesh_fill(mesh, np_per_cell, cells, seed, key) "
        "does.");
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
        nb::arg("key") = leopart::generation::CellKey::original_index,
        "Generate np_per_cell[i] particles at random positions in each "
        "cells[i], both int32 arrays. Returns the positions, shape "
        "(num_particles, gdim), and their cells, an int32 array. A "
        "cell's particles depend only on the seed and on the cell's "
        "key, so a seed gives each cell the same particles, up to "
        "rounding, whichever other cells are filled; a cell filled "
        "twice with one seed is given the same particles twice. With "
        "CellKey.original_index the key is the cell's index in the mesh "
        "as it was created (mesh.topology.original_cell_index), and a "
        "seed gives each cell the same particles however the mesh is "
        "partitioned, unless refinement created the mesh; a topology "
        "without original indices, such as a submesh's, raises "
        "RuntimeError. With CellKey.global_index the key is the cell's "
        "global index, which every topology has and which depends on "
        "the partition. Without a seed, each call on each process draws "
        "its own.");
  m.def("generate_at_dof_coords",
        [](const dolfinx::fem::FunctionSpace<T>& V)
        {
          auto [xp_all, np_cells]
            = leopart::generation::generate_at_dof_coords(V);
          return points_and_cells(std::move(xp_all), std::move(np_cells), 3);
        },
        nb::arg("V"));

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
          std::vector<leopart::balance::FieldFunction<T>> field_functions;
          for (const auto& [name, f] : functions)
            field_functions.emplace_back(pax.field_handle(name), f);
          return leopart::balance::particles_per_cell<T>(
            pax, mesh, np_min, np_max, field_functions, key);
        },
        nb::arg("particles"), nb::arg("mesh"), nb::arg("np_min"),
        nb::arg("np_max"),
        nb::arg("functions")
          = std::vector<
            std::pair<std::string,
                      std::shared_ptr<dolfinx::fem::Function<T>>>>(),
        nb::arg("key") = leopart::generation::CellKey::original_index,
        "Bound the number of particles in each owned cell of mesh. A "
        "cell holding fewer than np_min is made up to np_min with "
        "particles at random positions, as an unseeded mesh_fill with "
        "this key gives them; a cell holding more than np_max is cut "
        "down to np_max by deleting particles evenly spaced through its "
        "range of indices. functions lists (field name, function) "
        "pairs: a new particle's datum of the field is the function at "
        "the particle, and its data of fields not listed are zero. "
        "Relocate the particles first. Returns the numbers of particles "
        "deleted and added on this process. Changes particle indices. "
        "Collective.");
}
} // namespace

void leopart_wrappers::generation(nb::module_& m)
{
  // Before the functions that take it as a default argument
  nb::enum_<leopart::generation::CellKey>(
    m, "CellKey",
    "The index of a cell that selects the cell's sequence of random "
    "points.")
      .value("original_index",
             leopart::generation::CellKey::original_index,
             "The cell's index in the mesh as it was created "
             "(mesh.topology.original_cell_index)")
      .value("global_index", leopart::generation::CellKey::global_index,
             "The cell's global index in the cell index map");

  declare_generation<float>(m);
  declare_generation<double>(m);

  // Generation functions
  m.def("random_reference_tetrahedron",
        [](const std::size_t n, const std::size_t seed)
        {
          std::vector<double> x(n * 3);
          leopart::generation::SplitMix64 rng;
          rng.seed(seed, 0);
          leopart::generation::random_reference_tetrahedron<double>(rng, x);
          return as_nbarray(std::move(x), {n, 3});
        },
        nb::arg("n"), nb::arg("seed"),
        "n points at random positions, uniformly distributed, in the "
        "reference tetrahedron, shape (n, 3).");
  m.def("random_reference_triangle",
        [](const std::size_t n, const std::size_t seed)
        {
          std::vector<double> x(n * 2);
          leopart::generation::SplitMix64 rng;
          rng.seed(seed, 0);
          leopart::generation::random_reference_triangle<double>(rng, x);
          return as_nbarray(std::move(x), {n, 2});
        },
        nb::arg("n"), nb::arg("seed"),
        "n points at random positions, uniformly distributed, in the "
        "reference triangle, shape (n, 2).");
}
