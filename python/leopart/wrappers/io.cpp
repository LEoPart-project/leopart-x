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
/// Bind the functions writing particles with positions of type T
template <std::floating_point T>
void declare_io(nb::module_& m)
{
  m.def("write_particles_hdf5",
        [](std::int64_t file, const std::string& group,
           const Particles<T>& ptcls, const std::vector<std::string>& fields)
        {
          const std::vector<std::int32_t> handles
            = field_handles(ptcls, fields);
          return leopart::io::write_particles<T>(file, group, ptcls, handles);
        },
        nb::arg("file"), nb::arg("group"), nb::arg("ptcls"),
        nb::arg("fields"),
        "Write the particles of every process to the named group of a "
        "file opened with open_hdf5_file, and flush the file. The group "
        "is given the datasets x, global_ids and fields/<name> for each "
        "named field, with a row per particle; an int8 field is written "
        "as int32. Returns the number of particles written over all "
        "processes. Collective over the particles' comm, whose processes "
        "are those the file was opened with.");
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
        nb::arg("comm"), nb::arg("filename"), nb::arg("mode"),
        "Open an HDF5 file for particles on comm, with mode \"w\" to "
        "create or replace it, \"a\" to add to it or \"r\" to read it. "
        "Returns its handle, to be closed with close_hdf5_file. "
        "Collective.");
  m.def("close_hdf5_file",
        [](std::int64_t file) { leopart::io::close_file(file); },
        nb::arg("file"),
        "Close a file opened with open_hdf5_file. Collective.");
}
