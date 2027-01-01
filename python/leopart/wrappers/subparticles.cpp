// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/subparticles.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind the domains of particles with positions of type T
template <std::floating_point T>
void declare_subparticles(nb::module_& m)
{
  using ParticleDomains = leopart::subparticles::ParticleDomains<T>;
  const std::string name
    = "ParticleDomains_" + std::string(leopart::value_type_name<T>());
  nb::class_<ParticleDomains>(m, name.c_str())
    .def("points", &ParticleDomains::points)
    .def(
      "place",
      [](ParticleDomains& self, array_view<T, 3> edges)
      {
        if (edges.shape(1) != edges.shape(2))
          throw std::invalid_argument("The matrices of edges must be square");
        self.place(as_span(edges), edges.shape(1));
      },
      nb::arg("current_edges").noconvert())
    .def("average", &ParticleDomains::average, nb::arg("source"),
         nb::arg("target"));
  m.def(
    "ParticleDomains",
    [](std::shared_ptr<Particles<T>> particles, int points_per_edge)
    { return ParticleDomains(particles, points_per_edge); },
    nb::arg("particles"), nb::arg("points_per_edge"));
}
} // namespace

void leopart_wrappers::subparticles(nb::module_& m)
{
  declare_subparticles<float>(m);
  declare_subparticles<double>(m);
}
