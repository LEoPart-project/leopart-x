# Copyright (c) 2023-2026 Jørgen Dokken and Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

import pathlib
import types
import typing
import xml.etree.ElementTree as ET

from mpi4py import MPI

import numpy as np

import leopart.cpp
from leopart.particles import Particles


def _data_item(parent: ET.Element, num_rows: int, num_cols: int,
               dtype: np.dtype, path: str) -> None:
    item = ET.SubElement(parent, "DataItem")
    item.attrib["Dimensions"] = f"{num_rows} {num_cols}"
    item.attrib["NumberType"] = "Float" if dtype.kind == "f" else "Int"
    item.attrib["Precision"] = str(dtype.itemsize)
    item.attrib["Format"] = "HDF"
    item.text = path


class XDMFParticlesFile:

    def __init__(self, comm: MPI.Intracomm, filename: str | pathlib.Path,
                 mode: str = "w") -> None:
        """
        Particles written at a sequence of times to an HDF5 file, with an
        XDMF file indexing it for visualisation.

        `filename` names the XDMF file, and the HDF5 file is beside it
        with the suffix `.h5`. Each write adds a group `/Step<n>`, n = 0,
        1, ..., to the HDF5 file, holding the datasets `x`, `global_ids`
        and `properties/<name>`, with a row per particle.

        Collective. The file must be closed with `close`, on every
        process, or used as a context manager; it is not closed when
        garbage collected.

        Args:
            comm: MPI communicator of the particles to be written
            filename: Path of the XDMF file
            mode: "w", to create or replace the files
        """
        if mode != "w":
            raise NotImplementedError
        self.comm = comm
        self.filename = pathlib.Path(filename)
        self.h5_filename = self.filename.with_suffix(".h5")
        self.step_count = 0

        self._xdmf = ET.Element("Xdmf")
        self._xdmf.attrib["Version"] = "3.0"
        domain = ET.SubElement(self._xdmf, "Domain")
        self._temporal_grid = ET.SubElement(domain, "Grid")
        self._temporal_grid.attrib["Name"] = "Particles"
        self._temporal_grid.attrib["GridType"] = "Collection"
        self._temporal_grid.attrib["CollectionType"] = "Temporal"

        self._h5 = leopart.cpp.open_hdf5_file(
            comm, str(self.h5_filename), mode)

    def close(self) -> None:
        """
        Close the file. Collective.
        """
        if self._h5 is not None:
            leopart.cpp.close_hdf5_file(self._h5)
            self._h5 = None

    def __enter__(self) -> typing.Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc_value: BaseException | None,
                 traceback: types.TracebackType | None) -> None:
        self.close()

    def _write_xml(self) -> None:
        ET.indent(self._xdmf, space="\t", level=0)
        with self.filename.open("w") as outfile:
            outfile.write(
                '<?xml version="1.0"?>\n'
                '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>\n')
            outfile.write(ET.tostring(self._xdmf, encoding="unicode"))

    def write_particles(
            self,
            particles: Particles,
            t: float,
            property_names: typing.Sequence[str] = ()) -> None:
        """
        Write the particles' positions and global IDs, and the named
        properties, as the next step. Collective.

        An int8 property is written as int32.

        Args:
            particles: Particles to write
            t: Time of the step
            property_names: Names of the properties to write
        """
        group = f"/Step{self.step_count}"
        num_global = leopart.cpp.write_particles_hdf5(
            self._h5, group, particles._cpp_object, list(property_names))
        self.step_count += 1

        if self.comm.rank != 0:
            return

        h5_group = f"{self.h5_filename.name}:{group}"
        grid = ET.SubElement(self._temporal_grid, "Grid")
        grid.attrib["Name"] = "Particles"
        grid.attrib["GridType"] = "Uniform"
        time = ET.SubElement(grid, "Time")
        time.attrib["Value"] = f"{t:.16e}"
        topology = ET.SubElement(grid, "Topology")
        topology.attrib["TopologyType"] = "PolyVertex"
        topology.attrib["NumberOfElements"] = str(num_global)
        topology.attrib["NodesPerElement"] = "1"

        x = particles.x()
        geometry = ET.SubElement(grid, "Geometry")
        geometry.attrib["GeometryType"] = "XY" if x.value_size == 2 else "XYZ"
        _data_item(geometry, num_global, x.value_size, x.array.dtype,
                   f"{h5_group}/x")

        def add_attribute(name: str, value_size: int, dtype: np.dtype,
                          path: str) -> None:
            attribute = ET.SubElement(grid, "Attribute")
            attribute.attrib["Name"] = name
            attribute.attrib["AttributeType"] = (
                "Scalar" if value_size == 1 else "Vector")
            attribute.attrib["Center"] = "Node"
            _data_item(attribute, num_global, value_size, dtype, path)

        add_attribute("global_ids", 1, np.dtype(np.int64),
                      f"{h5_group}/global_ids")
        for name in property_names:
            prop = particles.property(name)
            dtype = prop.array.dtype
            if dtype == np.int8:
                dtype = np.dtype(np.int32)
            add_attribute(name, prop.value_size, dtype,
                          f"{h5_group}/properties/{name}")

        self._write_xml()
