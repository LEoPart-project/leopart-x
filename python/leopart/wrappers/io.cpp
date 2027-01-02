// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/io.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind the functions writing and reading particles with positions of type T
template <std::floating_point T>
void declare_io(nb::module_& m)
{
  m.def("write_particles_hdf5",
        [](std::int64_t file, const std::string& group,
           const Particles<T>& ptcls,
           const std::vector<std::string>& properties)
        {
          const std::vector<std::int32_t> handles
            = property_handles(ptcls, properties);
          return leopart::io::write_particles<T>(file, group, ptcls, handles);
        },
        nb::arg("file"), nb::arg("group"), nb::arg("ptcls"),
        nb::arg("properties"));
  m.def("read_particles_hdf5",
        [](std::int64_t file, const std::string& group,
           const std::vector<std::string>& properties,
           const dolfinx::mesh::Mesh<T>& mesh,
           const dolfinx::geometry::BoundingBoxTree<T>& tree,
           const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
        {
          return leopart::io::read_particles<T>(file, group, properties, mesh,
                                                tree, global_tree);
        },
        nb::arg("file"), nb::arg("group"), nb::arg("properties"),
        nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"));
}
} // namespace

void leopart_wrappers::io(nb::module_& m)
{
  declare_io<float>(m);
  declare_io<double>(m);

  m.def("open_hdf5_file",
        [](dolfinx_wrappers::MPICommWrapper comm, const std::string& filename,
           const std::string& mode) -> std::int64_t
        { return leopart::io::open_file(comm.get(), filename, mode); },
        nb::arg("comm"), nb::arg("filename"), nb::arg("mode"));
  m.def("close_hdf5_file",
        [](std::int64_t file) { leopart::io::close_file(file); },
        nb::arg("file"));
}
