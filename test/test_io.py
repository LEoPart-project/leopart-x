# Copyright (c) 2023-2026 Nathan Sime
# This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
# License: GNU Lesser GPL version 3 or any later version
# SPDX-License-Identifier:    LGPL-3.0-or-later

import pathlib
import shutil
import subprocess
import xml.etree.ElementTree as ET

from mpi4py import MPI

import numpy as np
import pytest

import dolfinx
import leopart

# The files are read back with HDF5's h5dump
pytestmark = pytest.mark.skipif(
    shutil.which("h5dump") is None, reason="h5dump not found")


def read_dataset(h5_filename, path, dtype, num_cols):
    """The dataset as stored, read on this process"""
    out = h5_filename.with_suffix(".bin")
    subprocess.run(
        ["h5dump", "-d", path, "-b", "NATIVE", "-o", str(out),
         str(h5_filename)],
        check=True, capture_output=True)
    return np.fromfile(out, dtype=dtype).reshape((-1, num_cols))


def gather(comm, data):
    """The data of every process in order of rank, on process 0"""
    data = comm.gather(np.array(data))
    return np.concatenate(data) if comm.rank == 0 else None


def read_step(filename, step):
    """On process 0, the datasets of a step named in the XDMF file, by
    attribute name, with the positions as "x", and the step's time"""
    grid = ET.parse(filename).getroot().findall("Domain/Grid/Grid")[step]
    num_global = int(grid.find("Topology").attrib["NumberOfElements"])
    items = {"x": grid.find("Geometry/DataItem")}
    for attribute in grid.findall("Attribute"):
        items[attribute.attrib["Name"]] = attribute.find("DataItem")

    data = {}
    for name, item in items.items():
        num_rows, num_cols = map(int, item.attrib["Dimensions"].split())
        assert num_rows == num_global
        kind = {"Float": "f", "Int": "i"}[item.attrib["NumberType"]]
        dtype = np.dtype(kind + item.attrib["Precision"])
        h5_name, path = item.text.split(":")
        data[name] = read_dataset(
            filename.parent / h5_name, path, dtype, num_cols)
        assert data[name].shape == (num_global, num_cols)
        assert data[name].dtype == dtype
    return data, float(grid.find("Time").attrib["Value"])


property_types = {"f64": (np.float64, 1), "f32": (np.float32, 2),
                  "i32": (np.int32, 3), "i64": (np.int64, 1),
                  "i8": (np.int8, 4)}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("gdim", [2, 3])
def test_xdmf_output(tempdir, dtype, gdim):
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_rectangle(
        comm, [[-1.0, -1.0], [1.0, 1.0]], [4, 4],
        cell_type=dolfinx.mesh.CellType.triangle, dtype=dtype)
    x, p2c = leopart.generation.mesh_fill(mesh, 5, seed=1)
    if gdim == 3:
        x = np.c_[x, np.zeros_like(x[:, 0])]
    x = np.ascontiguousarray(x[:, :gdim])
    ptcls = leopart.Particles(comm, x, p2c)
    for name, (property_dtype, value_size) in property_types.items():
        ptcls.add_property(name, [value_size], property_dtype)

    def set_properties(scale):
        # Values identifying the particle and the component
        ids = ptcls.global_ids()
        for name, (_, value_size) in property_types.items():
            ptcls.property(name).array[:] = scale * (
                (ids[:, None] % 30) + np.arange(value_size)[None, :] - 3)

    # Two steps at the same time, and one with no properties
    filename = pathlib.Path(tempdir) / "particles.xdmf"
    names = list(property_types)
    expected = []
    with leopart.io.XDMFParticlesFile(comm, filename) as fi:
        for step, (t, scale, step_names) in enumerate(
                [(0.25, 1, names), (0.25, 2, names[::2]), (1.0, 3, [])]):
            set_properties(scale)
            fi.write_particles(ptcls, t, step_names)
            assert fi.step_count == step + 1
            data = {name: gather(comm, ptcls.property(name).array)
                    for name in step_names}
            data["x"] = gather(comm, ptcls.x().array)
            data["global_ids"] = gather(comm, ptcls.global_ids())
            expected.append((data, t))

    if comm.rank != 0:
        return
    assert len(ET.parse(filename).getroot().findall(
        "Domain/Grid/Grid")) == len(expected)
    for step, (data, t) in enumerate(expected):
        written, written_t = read_step(filename, step)
        assert written_t == t
        assert set(written) == set(data)
        assert written["x"].dtype == dtype
        assert written["x"].shape[1] == gdim
        assert written["global_ids"].dtype == np.int64
        for name, values in data.items():
            if name in property_types:
                # int8 is written as int32
                property_dtype = property_types[name][0]
                assert written[name].dtype == (
                    np.int32 if property_dtype == np.int8 else property_dtype)
            assert np.array_equal(
                written[name], values.reshape(written[name].shape))


def test_xdmf_output_empty_processes(tempdir):
    # Every particle on process 0, and then none anywhere
    comm = MPI.COMM_WORLD
    n = 7 if comm.rank == 0 else 0
    x = np.arange(3.0 * n).reshape((n, 3))
    ptcls = leopart.Particles(comm, x, np.zeros(n, dtype=np.int32))
    ptcls.add_property("v", [3])
    ptcls.property("v").array[:] = -x

    filename = pathlib.Path(tempdir) / "particles.xdmf"
    fi = leopart.io.XDMFParticlesFile(comm, filename, "w")
    fi.write_particles(ptcls, 0.0, ["v"])
    ptcls.delete_particles(np.arange(n, dtype=np.int32))
    fi.write_particles(ptcls, 1.0, ["v"])
    fi.close()
    fi.close()

    if comm.rank != 0:
        return
    written, _ = read_step(filename, 0)
    assert np.array_equal(written["x"], x)
    assert np.array_equal(written["v"], -x)
    assert np.array_equal(written["global_ids"].ravel(), np.arange(n))
    written, _ = read_step(filename, 1)
    assert all(values.shape[0] == 0 for values in written.values())


def test_xdmf_modes(tempdir):
    for mode in ("r", "a"):
        with pytest.raises(NotImplementedError):
            leopart.io.XDMFParticlesFile(
                MPI.COMM_WORLD, pathlib.Path(tempdir) / "p.xdmf", mode)
