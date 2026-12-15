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
  nb::class_<PeriodicFacetPairing<T>>(m, pairing_name.c_str())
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
      nb::rv_policy::reference_internal);

  m.def("containment_padding", &leopart::relocate::containment_padding<T>,
        nb::arg("mesh"));

  m.def("create_relocation_trees",
        &leopart::relocate::create_relocation_trees<T>, nb::arg("mesh"));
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
        });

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
        nb::arg("x").noconvert(), nb::arg("indices").noconvert());
}
