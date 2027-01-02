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

import dolfinx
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
        and `properties/<name>`, with a row per particle, and what else
        `read_particles` needs to create the particles again. So a
        simulation restarts from a step to which every property it
        needs was written:

            with leopart.io.XDMFParticlesFile(comm, "p.xdmf", "r") as fi:
                particles = fi.read_particles(mesh, tree, global_tree)
                t = fi.times[-1]

        The XDMF file lists a step once it is complete in the HDF5 file.
        A step whose writing was interrupted is not listed, and is
        replaced by the next step written with the mode "a".

        Collective. The file must be closed with `close`, on every
        process, or used as a context manager; it is not closed when
        garbage collected.

        Args:
            comm: MPI communicator of the particles
            filename: Path of the XDMF file
            mode: "w" to create or replace the files, "a" to add steps
                to existing files, or "r" to read them

        Attributes:
            times: The time of each step
            step_count: The number of steps
        """
        if mode not in ("r", "w", "a"):
            msg = f'Mode must be "r", "w" or "a", not "{mode}"'
            raise ValueError(msg)
        self.comm = comm
        self.filename = pathlib.Path(filename)
        self.h5_filename = self.filename.with_suffix(".h5")
        self.times: list[float] = []

        # The XDMF file's contents, kept up to date on process 0 only
        if mode == "w":
            self._xdmf = ET.Element("Xdmf")
            self._xdmf.attrib["Version"] = "3.0"
            domain = ET.SubElement(self._xdmf, "Domain")
            self._temporal_grid = ET.SubElement(domain, "Grid")
            self._temporal_grid.attrib["Name"] = "Particles"
            self._temporal_grid.attrib["GridType"] = "Collection"
            self._temporal_grid.attrib["CollectionType"] = "Temporal"
        else:
            self._read_xml()
        self.step_count = len(self.times)

        self._h5 = leopart.cpp.open_hdf5_file(
            comm, str(self.h5_filename), mode)

        # Any steps of files replaced are gone from the HDF5 file
        if mode == "w" and comm.rank == 0:
            self._write_xml()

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

    def _read_xml(self) -> None:
        error = None
        if self.comm.rank == 0:
            try:
                # Raises if there is no HDF5 file, which the mode "a"
                # would create
                self.h5_filename.stat()
                self._xdmf = ET.parse(self.filename).getroot()
                self._temporal_grid = self._xdmf.find("Domain/Grid")
                self.times = [float(time.attrib["Value"]) for time
                              in self._temporal_grid.findall("Grid/Time")]
            except (OSError, ET.ParseError, AttributeError, KeyError,
                    ValueError) as e:
                error = e
        # An error is raised on every process
        error, self.times = self.comm.bcast((error, self.times))
        if error is not None:
            raise error

    def _write_xml(self) -> None:
        ET.indent(self._xdmf, space="\t", level=0)
        # Written beside the file and moved over it, so that the file is
        # whole if this is interrupted
        new_filename = self.filename.with_name(self.filename.name + ".tmp")
        with new_filename.open("w") as outfile:
            outfile.write(
                '<?xml version="1.0"?>\n'
                '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>\n')
            outfile.write(ET.tostring(self._xdmf, encoding="unicode"))
        new_filename.replace(self.filename)

    def write_particles(
            self,
            particles: Particles,
            t: float,
            property_names: typing.Sequence[str] = ()) -> None:
        """
        Write the particles' positions and global IDs, and the named
        properties, as the next step. Collective.

        An int8 property is written as int32, and read as int8.

        Args:
            particles: Particles to write
            t: Time of the step
            property_names: Names of the properties to write, each once
        """
        if len(set(property_names)) != len(property_names):
            msg = f"Repeated property name in {list(property_names)}"
            raise ValueError(msg)
        group = f"/Step{self.step_count}"
        num_global = leopart.cpp.write_particles_hdf5(
            self._h5, group, particles._cpp_object, list(property_names))
        self.step_count += 1
        self.times.append(float(t))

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

        x = particles.x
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

    def read_particles(
            self,
            mesh: dolfinx.mesh.Mesh,
            tree: dolfinx.geometry.BoundingBoxTree,
            global_tree: dolfinx.geometry.BoundingBoxTree,
            step: int = -1) -> Particles:
        """
        Create the particles written at a step, with their global IDs
        and all the properties written, on any number of processes.
        Particles added later are numbered as they would have been.
        Collective.

        Each particle is found in the mesh as `Particles.from_points`
        finds it, and dropped if it is outside. The order of the
        particles in a cell may differ from that written.

        Args:
            mesh: The mesh, of the geometry dtype of the positions
                written
            tree: The mesh's relocation tree of its owned cells
                (`leopart.relocate.create_relocation_trees`)
            global_tree: The mesh's global relocation tree
            step: Index of the step, as of `times`; the last by default

        Returns:
            The particles
        """
        step = range(len(self.times))[step]
        group = f"/Step{step}"
        names = None
        if self.comm.rank == 0:
            grid = self._temporal_grid.findall("Grid")[step]
            paths = [item.text.partition(f":{group}/properties/")[2]
                     for item in grid.findall("Attribute/DataItem")]
            names = [name for name in paths if name]
        names = self.comm.bcast(names)

        particles = Particles.__new__(Particles)
        particles._cpp_object = leopart.cpp.read_particles_hdf5(
            self._h5, group, names, mesh._cpp_object, tree._cpp_object,
            global_tree._cpp_object)
        return particles
