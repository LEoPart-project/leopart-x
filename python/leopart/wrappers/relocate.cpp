// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/relocate/containment.h>
#include <leopart/relocate/periodic.h>
#include <leopart/relocate/search.h>

namespace nb = nanobind;
using namespace leopart_wrappers;
using leopart::relocate::PeriodicFacetPairing;

namespace
{
/// Bind the periodic boundaries and the relocation trees of a mesh of
/// geometry type T
template <std::floating_point T>
void declare_relocate(nb::module_& m)
{
  const std::string type_name(leopart::value_type_name<T>());

  const std::string pairing_name = "PeriodicFacetPairing_" + type_name;
  nb::class_<PeriodicFacetPairing<T>>(
    m, pairing_name.c_str(),
    "Periodic boundaries for relocate and rk: exterior facets of a mesh, "
    "each with a translation. A walk leaving an owned cell through one "
    "is translated and goes on from the cell beyond the paired facet, on "
    "whichever process owns it. Create it with PeriodicFacetPairing().")
    .def(
      "__init__",
      [](PeriodicFacetPairing<T>* self, const dolfinx::mesh::Mesh<T>& mesh,
         const dolfinx::geometry::BoundingBoxTree<T>& tree,
         const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
         array_view<std::int32_t> facets, array_view<T, 2> translations)
      {
        new (self) PeriodicFacetPairing<T>(mesh, tree, global_tree,
                                           as_span(facets),
                                           as_span(translations));
      },
      nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
      nb::arg("facets").noconvert(), nb::arg("translations").noconvert())
    .def(
      "facets",
      [](const PeriodicFacetPairing<T>& self)
      {
        std::span<const std::int32_t> f = self.facets();
        return nb::ndarray<const std::int32_t, nb::numpy>(f.data(),
                                                          {f.size()});
      },
      nb::rv_policy::reference_internal,
      "Read-only int32 view of the periodic facets of owned cells, "
      "sorted: those a walk can cross.");

  m.def("containment_padding", &leopart::relocate::containment_padding<T>,
        nb::arg("mesh"),
        "The least padding of the boxes of a bounding-box tree of mesh's "
        "cells for relocate_bbox and relocate: the distance from a cell "
        "within which relocation may treat a point as inside it. "
        "create_relocation_trees uses it; use it to build trees "
        "otherwise. Not collective.");

  m.def("create_relocation_trees",
        &leopart::relocate::create_relocation_trees<T>, nb::arg("mesh"),
        "Create the bounding-box trees relocate_bbox, relocate and rk "
        "search, and return them as (tree, global_tree), DOLFINx C++ "
        "BoundingBoxTrees to pass to them as they are.\n\n"
        "Relocation finds the processes that may contain a point in "
        "global_tree, of one box per process around all its owned cells, "
        "and each of them the cells that may contain it in its tree, of "
        "a box per owned cell. It never builds the trees itself, so that "
        "building them is an explicit cost, paid once per mesh.\n\n"
        "The trees must be built in a particular way, which relocation "
        "does not check and which dolfinx.geometry.bb_tree's defaults are "
        "not: of owned cells only, since a tree that includes ghost cells "
        "lets two processes both keep a particle, duplicating it; and "
        "with each box padded by at least containment_padding(mesh), "
        "since with less, particles near the boundaries of cells may be "
        "lost. This function builds them so.\n\n"
        "The trees are of the mesh as it is now: create them again after "
        "moving the mesh's nodes or replacing the mesh. Collective over "
        "the mesh's communicator.");
}
} // namespace

void leopart_wrappers::relocate(nb::module_& m)
{
  declare_relocate<float>(m);
  declare_relocate<double>(m);

  m.def("PeriodicFacetPairing",
        [](nb::args args, nb::kwargs kwargs)
        {
          // The mesh is the first argument, or the keyword mesh. Its type
          // is the same on every process, unlike the dtype of an empty
          // array of translations may be.
          nb::handle mesh;
          if (args.size() > 0)
            mesh = args[0];
          else if (kwargs.contains("mesh"))
            mesh = kwargs["mesh"];
          const bool single
            = mesh.is_valid()
              and nb::isinstance<dolfinx::mesh::Mesh<float>>(mesh);
          nb::handle cls = single ? nb::type<PeriodicFacetPairing<float>>()
                                  : nb::type<PeriodicFacetPairing<double>>();
          return cls(*args, **kwargs);
        },
        "PeriodicFacetPairing(mesh, tree, global_tree, facets, "
        "translations): periodic boundaries for relocate and rk. facets "
        "are exterior facets of mesh (int32, local indices, e.g. from "
        "dolfinx.mesh.locate_entities_boundary), and translations, shape "
        "(len(facets), gdim) and of the mesh's dtype, how a particle "
        "leaving through each facet is moved, e.g. by (-1, 0) on x = 1 "
        "and (1, 0) on x = 0 for a unit square periodic in x. Give both "
        "sides. tree and global_tree are the mesh's relocation trees "
        "(create_relocation_trees), searched for each facet's translated "
        "midpoint. Collective. The pairing is of the mesh as it is now: "
        "create it again, after the trees, when the mesh moves or is "
        "replaced. Returns a PeriodicFacetPairing_float32 for a mesh "
        "of geometry dtype float32, and otherwise a "
        "PeriodicFacetPairing_float64.");

  // Utility functions
  m.def("create_bbox_pointcloud",
        [](array_view<double, 2> x, array_view<std::int32_t> indices)
        {
          const std::size_t n = indices.shape(0);
          if (x.shape(0) != n or x.shape(1) != 3)
            throw std::invalid_argument(
              "Points must have shape (len(indices), 3)");
          std::vector<std::pair<std::array<double, 3>, std::int32_t>> points(
            n);
          for (std::size_t i = 0; i < n; ++i)
          {
            std::copy_n(x.data() + 3 * i, 3, points[i].first.begin());
            points[i].second = indices.data()[i];
          }
          return dolfinx::geometry::BoundingBoxTree<double>(
            std::move(points));
        },
        nb::arg("x").noconvert(), nb::arg("indices").noconvert(),
        "Bounding box tree of the points x, shape (n, 3), each a leaf "
        "identified by the int32 indices[i].");
}
