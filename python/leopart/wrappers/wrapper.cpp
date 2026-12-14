// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <leopart/Field.h>
#include <leopart/Particles.h>
#include <leopart/advect.h>
#include <leopart/forms/forms.h>
#include <leopart/balance.h>
#include <leopart/generation.h>
#include <leopart/io.h>
#include <leopart/transfer/interpolate.h>
#include <leopart/transfer/l2_projection.h>
#include <leopart/relocate/containment.h>
#include <leopart/relocate/periodic.h>
#include <leopart/transfer/pde_projection.h>
#include <leopart/relocate/search.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

#include <dolfinx.h>
#include <dolfinx_wrappers/caster_mpi.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

using leopart::Field;
using leopart::Particles;
using leopart::relocate::PeriodicFacetPairing;

namespace
{
/// Array data argument: a C-contiguous array of exactly value type T
/// and \p ndim dimensions, viewed rather than copied. Bind it with
/// nb::arg(...).noconvert(), so that anything else is rejected rather
/// than converted.
template <typename T, std::size_t ndim = 1>
using array_view = nb::ndarray<const T, nb::ndim<ndim>, nb::c_contig>;

/// The data of an array_view, flattened row-major
template <typename T, typename... Args>
std::span<const T> as_span(const nb::ndarray<const T, Args...>& a)
{
  return std::span<const T>(a.data(), a.size());
}

/// The data of an optional array_view, empty if there is none
template <typename T, typename... Args>
std::span<const T>
as_span(const std::optional<nb::ndarray<const T, Args...>>& a)
{
  return a ? as_span(*a) : std::span<const T>();
}

/// Create a numpy array which takes ownership of the data of a
/// std::vector.
template <typename V>
auto as_nbarray(V&& x, std::size_t ndim, const std::size_t* shape)
{
  using _V = std::decay_t<V>;
  _V* ptr = new _V(std::forward<V>(x));
  return nb::ndarray<typename _V::value_type, nb::numpy>(
      ptr->data(), ndim, shape,
      nb::capsule(ptr, [](void* p) noexcept { delete (_V*)p; }));
}

template <typename V>
auto as_nbarray(V&& x, std::initializer_list<std::size_t> shape)
{
  return as_nbarray(std::forward<V>(x), shape.size(), shape.begin());
}

/// Getter of a read-only property viewing the std::vector<double>
/// member \p v of a C. Bind it with nb::rv_policy::reference_internal.
template <typename C>
auto vector_view(const std::vector<double> C::* v)
{
  return [v](const C& self)
  {
    return nb::ndarray<const double, nb::numpy>((self.*v).data(),
                                                {(self.*v).size()});
  };
}

/// Return generated points as a 2D numpy array and the associated cells
/// as a 1D numpy array
template <std::floating_point T>
auto points_and_cells(std::vector<T>&& x, std::vector<std::int32_t>&& cells,
                      const std::size_t xdim)
{
  const std::size_t n = cells.size();
  return std::make_tuple(as_nbarray(std::move(x), {n, xdim}),
                         as_nbarray(std::move(cells), {n}));
}

/// Handles of the particles' fields with the given names
/// @throws std::out_of_range if there is no such field
template <std::floating_point T>
std::vector<std::int32_t> field_handles(const Particles<T>& ptcls,
                                        const std::vector<std::string>& names)
{
  std::vector<std::int32_t> handles;
  handles.reserve(names.size());
  for (const std::string& name : names)
    handles.push_back(ptcls.field_handle(name));
  return handles;
}

/// Bind Field<T> as the Python class Field_<NumPy name of T>
template <leopart::particle_value_type T>
void declare_field(nb::module_& m)
{
  const std::string pyname
    = "Field_" + std::string(leopart::value_type_name<T>());
  nb::class_<Field<T>>(m, pyname.c_str())
      .def("data",
          [](Field<T>& self, std::size_t p)
          {
            std::span<T> array = self.data(p);
            return nb::ndarray<T, nb::numpy>(array.data(), {array.size()});
          },
          nb::rv_policy::reference_internal, nb::arg("p"))
      .def("data",
          [](Field<T>& self)
          {
            const std::size_t value_size = self.value_size();
            std::span<T> array = self.data();
            return nb::ndarray<T, nb::numpy>(
              array.data(), {array.size() / value_size, value_size});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro("value_shape", &Field<T>::value_shape)
      .def_prop_ro("value_size", &Field<T>::value_size)
      .def_ro("name", &Field<T>::name);
}

/// NumPy names of particle_value_types, each after \p prefix, as
/// "a, b, ... or z"
std::string value_type_names(std::string_view prefix = "")
{
  std::vector<std::string> names;
  leopart::for_each_value_type(
    [&]<class U>()
    {
      names.push_back(std::string(prefix)
                      + std::string(leopart::value_type_name<U>()));
    });
  std::string list;
  for (std::size_t i = 0; i < names.size(); ++i)
  {
    if (i > 0)
      list += (i + 1 == names.size()) ? " or " : ", ";
    list += names[i];
  }
  return list;
}

/// Declare the rk taking a relocation callback, which is the same for
/// each kind of tableau
template <std::floating_point T, typename Tableau>
void declare_rk_callback(nb::module_& m, const char* doc)
{
  m.def("rk",
        [](Particles<T>& ptcls, const Tableau& tableau,
           std::function<std::shared_ptr<dolfinx::fem::Function<T>>(double)>
             velocity_callback,
           nb::callable relocate_callback,
           const double t, const double dt)
        {
          // Pass the particles to Python by reference rather than by copy
          auto relocate = [&relocate_callback](Particles<T>& p)
          {
            relocate_callback(nb::cast(&p, nb::rv_policy::reference));
          };
          leopart::advect::rk<T, double>(
            ptcls, tableau, velocity_callback, relocate, t, dt);
        },
        nb::arg("particles"), nb::arg("tableau"),
        nb::arg("velocity_callback"), nb::arg("relocation_callback"),
        nb::arg("t"), nb::arg("dt"), doc);
}

/// Bind Particles<T> as the Python class Particles_<NumPy name of T>,
/// and the functions taking particles, meshes or function spaces of
/// geometry type T
template <std::floating_point T>
void declare_particles(nb::module_& m)
{
  const std::string type_name(leopart::value_type_name<T>());
  const std::string pyname = "Particles_" + type_name;

  // Docstrings, which must outlive the module
  static const std::string class_doc
    = "Particles with " + type_name + " positions, located in meshes of "
      "geometry dtype " + type_name + ". Create them with Particles(), "
      "which chooses the class from the dtype of the positions.";
  static const std::string add_field_doc
    = "Add a field with the given name, value shape and dtype ("
      + value_type_names() + "; default " + type_name
      + ", the dtype of the positions). Its values are zero.";
  static const std::string field_doc
    = "The field with the given name, a " + value_type_names("Field_")
      + ". Stays valid when fields are added, but views of its data do "
        "not survive adding, deleting or relocating particles.";

  nb::class_<Particles<T>>(m, pyname.c_str(), class_doc.c_str())
      .def("__init__",
           [](Particles<T>* self, dolfinx_wrappers::MPICommWrapper comm,
              array_view<T, 2> px, array_view<std::int32_t> p_cells)
           {
             // Number of components stored per particle position
             const std::size_t xdim = px.shape(1);
             if (px.shape(0) != p_cells.shape(0))
               throw std::invalid_argument(
                 "Number of particles and particle cells should be "
                 "equivalent");
             if ((xdim != 2) and (xdim != 3))
               throw std::invalid_argument(
                 "Particle position value size expected to be 2 or 3");
             new (self) Particles<T>(comm.get(), as_span(px),
                                     as_span(p_cells), xdim);
           },
           nb::arg("comm"), nb::arg("x").noconvert(),
           nb::arg("cells").noconvert(),
           "Particles at positions x, shape (num_particles, 2 or 3), in "
           "the given cells, an int32 array. Collective over comm, over "
           "which the particles' global IDs are unique.")
      .def_prop_ro("comm",
                   [](const Particles<T>& self)
                   { return dolfinx_wrappers::MPICommWrapper(self.comm()); },
                   nb::keep_alive<0, 1>(),
                   "The communicator over which global IDs are unique")
      .def("x", nb::overload_cast<>(&Particles<T>::x),
           nb::rv_policy::reference_internal)
      .def("add_field",
           [](Particles<T>& self, std::string name,
              const std::vector<std::size_t>& shape, nb::handle dtype_like)
           {
             if (dtype_like.is_none())
             {
               self.add_field(std::move(name), shape);
               return;
             }
             const std::string dtype_name = nb::cast<std::string>(
               nb::module_::import_("numpy")
                 .attr("dtype")(dtype_like)
                 .attr("name"));
             bool added = false;
             leopart::for_each_value_type(
               [&]<class U>()
               {
                 if (!added && dtype_name == leopart::value_type_name<U>())
                 {
                   self.template add_field<U>(std::move(name), shape);
                   added = true;
                 }
               });
             if (!added)
               throw nb::type_error(("Unsupported field dtype " + dtype_name
                                     + "; expected " + value_type_names())
                                      .c_str());
           },
           nb::arg("name"), nb::arg("shape"),
           nb::arg("dtype").none() = nb::none(), add_field_doc.c_str())
      .def("add_particles",
          [](Particles<T>& self, array_view<T, 2> px,
             array_view<std::int32_t> cells, std::optional<nb::dict> values)
          {
            const std::size_t n = cells.shape(0);
            if (px.shape(0) != n or px.shape(1) != self.x().value_size())
              throw std::invalid_argument(
                "Particle positions must have shape (len(cells), "
                "x().value_size)");

            // View each field's values, a C-contiguous array of the
            // field's dtype. values keeps the arrays alive until
            // add_particles returns.
            using InitialValues = Particles<T>::InitialValues;
            std::vector<InitialValues> initial;
            if (values)
            {
              for (auto [key, value] : *values)
              {
                if (!nb::isinstance<nb::str>(key))
                  throw nb::type_error(
                    "Keys of values must be field names (str)");
                const std::string name = nb::cast<std::string>(key);
                const std::int32_t handle = self.field_handle(name);
                std::visit(
                  [&]<class U>(const Field<U>& f)
                  {
                    nb::ndarray<const U, nb::c_contig> a;
                    if (!nb::try_cast(value, a, false))
                      throw nb::type_error(
                        ("Initial values of field \"" + name
                         + "\" must be a C-contiguous array of dtype "
                         + std::string(leopart::value_type_name<U>()))
                          .c_str());
                    if (a.ndim() == 0 or a.shape(0) != n
                        or a.size() != n * f.value_size())
                      throw std::invalid_argument(
                        "Initial values of field \"" + name
                        + "\" must have shape (len(cells), *value_shape)");
                    initial.emplace_back(
                      handle, std::span<const U>(a.data(), a.size()));
                  },
                  self.any_field(handle));
              }
            }

            std::vector<std::int32_t> pidxs
              = self.add_particles(as_span(px), as_span(cells), initial);
            return as_nbarray(std::move(pidxs), {n});
          },
          nb::arg("x").noconvert(), nb::arg("cells").noconvert(),
          nb::arg("values").none() = nb::none(),
          "Add particles in the given cells, an int32 array, and return "
          "their indices. values optionally maps field names to the new "
          "particles' values, C-contiguous arrays of the field's dtype "
          "and shape (len(cells), *value_shape); fields not named are "
          "zero. Changes the indices of existing particles. Collective: "
          "every process calls it, possibly with no particles.")
      .def("delete_particles",
           [](Particles<T>& self, array_view<std::int32_t> pidxs)
           {
             self.delete_particles(as_span(pidxs));
           },
           nb::arg("pidxs").noconvert(),
           "Delete particles. Changes the indices of the remaining "
           "particles.")
      .def("field",
           [](nb::pointer_and_handle<Particles<T>> self,
              const std::string& name)
           {
             return std::visit(
               [&self](auto& f)
               {
                 return nb::cast(&f, nb::rv_policy::reference_internal,
                                 self.h);
               },
               self.p->any_field(self.p->field_handle(name)));
           },
           nb::arg("name"), field_doc.c_str())
      .def("num_particles", &Particles<T>::num_particles)
      .def("num_cells", &Particles<T>::num_cells)
      .def("cell_offsets",
           [](const Particles<T>& self)
           {
             std::span<const std::int32_t> offsets = self.cell_offsets();
             return nb::ndarray<const std::int32_t, nb::numpy>(
               offsets.data(), {offsets.size()});
           },
           nb::rv_policy::reference_internal,
           "Read-only int32 view: the particles of cell c are "
           "offsets[c]:offsets[c + 1]. Invalidated when particles are "
           "added, deleted or relocated.")
      .def("particle_to_cell",
           [](const Particles<T>& self)
           {
             std::span<const std::int32_t> p2c = self.particle_to_cell();
             return nb::ndarray<const std::int32_t, nb::numpy>(
               p2c.data(), {p2c.size()});
           },
           nb::rv_policy::reference_internal,
           "Read-only view of the cell of each particle. Invalidated when "
           "particles are added, deleted or relocated.")
      .def("global_ids",
           [](const Particles<T>& self)
           {
             std::span<const std::int64_t> ids = self.global_ids();
             return nb::ndarray<const std::int64_t, nb::numpy>(
               ids.data(), {ids.size()});
           },
           nb::rv_policy::reference_internal,
           "Read-only int64 view of the global ID of each particle, unique "
           "over comm and kept by the particle when it is sorted or sent "
           "to another process. Invalidated when particles are added, "
           "deleted or relocated.")
      .def("relocate_bbox",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
           {
             self.relocate_bbox(mesh, tree, global_tree);
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           "Relocate every particle by searching bounding-box trees: "
           "tree is a bounding-box tree of the owned cells of mesh, and no "
           "others, as it is now, its boxes padded by at least "
           "containment_padding(mesh), and global_tree is "
           "tree.create_global_tree(comm), as create_relocation_trees(mesh) "
           "creates them. Relocation does not build or check them. "
           "Collective.")
      .def("relocate_bbox",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              array_view<std::int32_t> pidxs)
           {
             self.relocate_bbox(mesh, tree, global_tree, as_span(pidxs));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           nb::arg("pidxs").noconvert(),
           "As relocate_bbox(mesh, tree, global_tree), for the given "
           "particles only.")
      .def("drop_search_neighbourhood",
           &Particles<T>::drop_search_neighbourhood,
           "Drop the communicator relocate_bbox keeps over the processes "
           "particles were sent between, which only gains processes "
           "otherwise; the next call builds one over the processes it "
           "sends between alone. For use after sending particles further "
           "than they will usually go, e.g. after relocating particles "
           "created on one process, and required before relocating on a "
           "mesh with another communicator. Communicates nothing. A process "
           "keeps the processes that did not call this and still reach it, "
           "so call it on every process to drop them all.")
      .def("relocate",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              const PeriodicFacetPairing<T>* periodic,
              const std::vector<std::string>& translated_fields,
              std::optional<array_view<std::int32_t>> stop_facets)
           {
             std::vector<std::int32_t> pidxs(self.num_particles());
             std::iota(pidxs.begin(), pidxs.end(), 0);
             return periodic
                      ? self.relocate(mesh, tree, global_tree, *periodic,
                                      field_handles(self, translated_fields),
                                      pidxs, as_span(stop_facets))
                      : self.relocate(mesh, tree, global_tree, pidxs,
                                      as_span(stop_facets));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           nb::kw_only(), nb::arg("periodic").none() = nb::none(),
           nb::arg("translated_fields") = std::vector<std::string>{},
           nb::arg("stop_facets").noconvert().none() = nb::none(),
           "Relocate every particle after its position changed, walking "
           "from its current cell through neighbouring cells, handing "
           "particles whose walk ends in a ghost cell over to the "
           "process owning it, and falling back to relocate_bbox, with "
           "tree and global_tree, for particles whose walk fails. "
           "Returns the number of particles that fell back on this "
           "process. Collective. Raises ValueError on a mesh the walk "
           "does not support: with gdim above tdim, where relocate_bbox "
           "is used instead, or with more than one cell type.\n\n"
           "With periodic, a PeriodicFacetPairing of mesh, a walk leaving "
           "the mesh through a periodic facet is translated and goes on "
           "from the cell beyond the paired facet, on whichever process "
           "owns it, and the fields named in translated_fields (dtype and "
           "value shape of the positions) are translated with the "
           "positions. Only walks cross periodic facets: a "
           "particle falling back to relocate_bbox is deleted if it is "
           "outside the mesh. Without periodic, translated_fields is "
           "ignored.\n\n"
           "With stop_facets, a sorted int32 array of exterior facets of "
           "owned cells (local indices; others have no effect), a "
           "particle whose walk leaves the mesh through one of them is "
           "not deleted: it stops in the facet's cell, at the point of "
           "the cell nearest to it in the cell's reference coordinates, "
           "keeping its data. That point is on the cell's boundary, but "
           "on a skewed cell is not the nearest in space, nor where the "
           "particle's path crossed the facet. The global search comes "
           "first, so a particle it finds in the mesh goes there, and "
           "every particle reaching a stop facet counts as fallen back. "
           "Only walks stop: a particle outside the mesh whose walk "
           "failed otherwise is deleted, e.g. by moving more than a walk "
           "allows, or where a non-affine pull-back did not converge, as "
           "is one whose walk left this process's cells through the "
           "process boundary of a mesh without ghost cells. A stopped "
           "particle does not slide along the boundary: while each move "
           "takes it further beyond the stop facet than beyond its "
           "cell's other facets, it gets no further than that cell's "
           "corner. A facet of periodic is periodic even if also in "
           "stop_facets. Nothing checks that stop_facets is sorted. "
           "Raises ValueError on a mesh of pyramids.")
      .def("relocate",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              array_view<std::int32_t> pidxs,
              const PeriodicFacetPairing<T>* periodic,
              const std::vector<std::string>& translated_fields,
              std::optional<array_view<std::int32_t>> stop_facets)
           {
             return periodic
                      ? self.relocate(mesh, tree, global_tree, *periodic,
                                      field_handles(self, translated_fields),
                                      as_span(pidxs), as_span(stop_facets))
                      : self.relocate(mesh, tree, global_tree,
                                      as_span(pidxs), as_span(stop_facets));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           nb::arg("pidxs").noconvert(), nb::kw_only(),
           nb::arg("periodic").none() = nb::none(),
           nb::arg("translated_fields") = std::vector<std::string>{},
           nb::arg("stop_facets").noconvert().none() = nb::none(),
           "As relocate(mesh, tree, global_tree), for the given particles "
           "only.")
      .def("relocate_bbox_on_proc",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              array_view<std::int32_t> pidxs)
           {
             self.relocate_bbox_on_proc(mesh, tree, as_span(pidxs));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("pidxs").noconvert(),
           "As relocate_bbox, on this process alone, searching tree only. "
           "Not collective.")
      .def("relocate_refined",
           [](Particles<T>& self, const dolfinx::mesh::Mesh<T>& mesh,
              array_view<std::int32_t> parent_cell)
           { self.relocate_refined(mesh, as_span(parent_cell)); },
           nb::arg("mesh"), nb::arg("parent_cell").noconvert(),
           "Relocate every particle into the cells of mesh, refined from "
           "the mesh the particles are in, testing each particle only "
           "against the children of its cell. mesh and parent_cell are as "
           "dolfinx.mesh.refine returns them, with its default "
           "partitioner, and the particles in their owned cells of the "
           "coarse mesh; neither is checked. A particle in no child is "
           "assigned to the child it is least far outside, in the "
           "child's reference coordinates, so none is deleted or sent "
           "to another process. The tolerance is relative to cell size, "
           "so a particle kept just outside the domain may be deleted by "
           "the next relocation on mesh. Create the relocation trees of "
           "mesh before relocating on it. Collective.")
      .def("field_exists",
           [](const Particles<T>& self, const std::string& name)
           { return self.field_exists(name); },
           nb::arg("name"));

  // Output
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

  // Generation functions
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

  // Transfer functions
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
  m.def("transfer_to_particles",
        [](const Particles<T>& pax, Field<T>& field,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_to_particles<T, T>(pax, field, f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("f"));
  m.def("accumulate_to_particles",
        [](const Particles<T>& pax, Field<T>& field, const T field_scale,
           const T f_scale, std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::accumulate_to_particles<T, T>(
            pax, field, field_scale, f_scale, f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("field_scale"),
        nb::arg("f_scale"), nb::arg("f"),
        "As transfer_to_particles, setting field to field_scale * field "
        "+ f_scale * f at the particles in one pass. With field_scale "
        "zero the field is not read.");
  m.def("transfer_gradient_to_particles",
        [](const Particles<T>& pax, Field<T>& field,
           std::shared_ptr<dolfinx::fem::Function<T>> f)
        {
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, field,
                                                                  f);
        },
        nb::arg("particles"), nb::arg("field"), nb::arg("f"),
        "Set field to the gradient of f at the particles. The field has "
        "the value size of f times the geometric dimension of the mesh, "
        "each component of f followed by its derivative in each "
        "direction, as ufl.grad(f) has. f is as for "
        "transfer_to_particles, except that a space whose basis is not "
        "mapped from the reference cell by the identity, such as "
        "Raviart-Thomas, is supported on affine cells only.");
  m.def("transfer_to_function",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Field<T>& field)
        {
          leopart::transfer::transfer_to_function<T, T>(f, pax, field);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("field"));
  m.def("transfer_to_function_constrained",
        [](std::shared_ptr<dolfinx::fem::Function<T>> f,
           const Particles<T>& pax,
           const Field<T>& field,
           const T lb, const T ub)
        {
          leopart::transfer::transfer_to_function_constrained<T, T>(
            f, pax, field, lb, ub);
        },
        nb::arg("f"), nb::arg("particles"), nb::arg("field"),
        nb::arg("lb"), nb::arg("ub"));

  // Particle forms
  m.def("mass_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax)
        { return leopart::forms::mass_form<T, T>(V, pax); },
        nb::arg("V"), nb::arg("particles"), nb::keep_alive<0, 2>(),
        "The bilinear form of the particles' mass matrix on V, M_ij = "
        "sum_p phi_i(x_p) phi_j(x_p), as a DOLFINx C++ form of one cell "
        "integral over the owned cells. On a blocked space each block "
        "has this matrix. V may be continuous; its basis must be "
        "scalar-valued, possibly blocked, and mapped by the identity. "
        "Assemble it with the coefficients of cell_coefficients, and "
        "not with those that DOLFINx packs for a form. It holds views "
        "of the particles' positions and cells as they are now: create "
        "it again once particles have been relocated, added or deleted.");
  m.def("load_form",
        [](std::shared_ptr<const dolfinx::fem::FunctionSpace<T>> V,
           const Particles<T>& pax, const Field<T>& field)
        { return leopart::forms::load_form<T, T>(V, pax, field); },
        nb::arg("V"), nb::arg("particles"), nb::arg("field"),
        nb::keep_alive<0, 2>(), nb::keep_alive<0, 3>(),
        "The linear form of the load vector of a field of the particles "
        "on V, b_i = sum_p phi_i(x_p) u_p, as a DOLFINx C++ form. On a "
        "blocked space, block k is the load of the field's kth "
        "component, and the field's value size is the block size. The "
        "space and the form's use are as for mass_form; it also holds a "
        "view of the field's data.");
  m.def("cell_coefficients",
        [](const dolfinx::fem::FunctionSpace<T>& V)
        {
          std::shared_ptr<const dolfinx::mesh::Topology> topology
            = V.mesh()->topology();
          std::vector<T> cells = leopart::forms::cell_coefficients<T>(
            topology->index_map(topology->dim())->size_local());
          const std::size_t n = cells.size();
          return as_nbarray(std::move(cells), {n, 1});
        },
        nb::arg("V"),
        "The coefficients that a particle form on V is assembled with: "
        "the index of each owned cell of V's mesh, in the form's scalar "
        "type, shape (number of cells, 1). Raises RuntimeError if the "
        "scalar type does not hold every index exactly (float32 past "
        "2^24 cells).");
  m.def("cell_coefficients",
        [](const dolfinx::mesh::Mesh<T>& mesh)
        {
          std::shared_ptr<const dolfinx::mesh::Topology> topology
            = mesh.topology();
          std::vector<T> cells = leopart::forms::cell_coefficients<T>(
            topology->index_map(topology->dim())->size_local());
          const std::size_t n = cells.size();
          return as_nbarray(std::move(cells), {n, 1});
        },
        nb::arg("mesh"),
        "As cell_coefficients of a function space, for a particle form "
        "on the mesh.");
  m.def("particle_form",
        [](const std::vector<
             std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>>& spaces,
           std::shared_ptr<const dolfinx::mesh::Mesh<T>> mesh,
           const Particles<T>& pax, std::uintptr_t integrand,
           nb::list coefficients, std::array<bool, 2> gradients)
        {
          // Views of the arrays, which a conversion would not give.
          // The rows of an array may be the leading columns of a wider
          // one's.
          std::vector<leopart::forms::ParticleValues<T>> data;
          for (nb::handle array : coefficients)
          {
            const auto values
              = nb::cast<nb::ndarray<const T, nb::ndim<2>>>(array, false);
            const std::size_t rows = values.shape(0);
            const std::size_t value_size = values.shape(1);
            // NumPy's strides mean nothing along an axis of one entry
            // or in an array of none
            const std::int64_t stride
              = rows > 1 ? values.stride(0)
                         : static_cast<std::int64_t>(value_size);
            if ((rows > 0 and value_size > 1 and values.stride(1) != 1)
                or stride < static_cast<std::int64_t>(value_size))
            {
              throw nb::type_error(
                "A coefficient's values at the particles are an array "
                "with contiguous rows, in the order of the particles.");
            }
            data.push_back(
              {std::span<const T>(
                 values.data(),
                 rows > 0 ? (rows - 1) * stride + value_size : 0),
               value_size, static_cast<std::size_t>(stride)});
          }
          return leopart::forms::particle_form<T, T>(
            spaces, mesh, pax,
            reinterpret_cast<leopart::forms::integrand_fn<T, T>>(
              integrand),
            data, gradients);
        },
        nb::arg("spaces"), nb::arg("mesh"), nb::arg("particles"),
        nb::arg("integrand"), nb::arg("coefficients"),
        nb::arg("gradients") = std::array<bool, 2>{false, false},
        nb::keep_alive<0, 3>(), nb::keep_alive<0, 5>(),
        "The form of the sum over the particles of an integrand given at "
        "a point, as a DOLFINx C++ form: bilinear with two spaces (test, "
        "trial), linear with one and a functional with none. integrand "
        "is the address of a kernel with the signature of UFCx's "
        "tabulate_tensor that computes the integrand on the reference "
        "cell with every argument and coefficient constant on it, and "
        "coefficients lists, in the kernel's order, each coefficient's "
        "values at the particles, shape (number of particles, value "
        "size), of the form's dtype: an array of the values or the "
        "leading columns of a wider one, as particles.x().data()[:, :2] "
        "is of the positions. Each space is as for mass_form, or a "
        "mixed space of such spaces, whose components are the blocks of "
        "its spaces. gradients tells, for the test and for the trial "
        "function, whether the kernel is in its gradient too: its tensor "
        "then has the function's components once for the value and once "
        "more for the derivative in each direction. Assemble "
        "it with the coefficients of cell_coefficients and the constants "
        "that the kernel reads. It holds views of the particles and of "
        "the arrays as they are now. See leopart.forms.form, which "
        "generates the kernel from a UFL form.");
  m.def("evaluate_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> shape
            = f->function_space()->element()->value_shape();
          Field<T> values("", std::vector(shape.begin(), shape.end()),
                          num_particles);
          leopart::transfer::transfer_to_particles<T, T>(pax, values, f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"),
        "The function at the particles, as transfer_to_particles gives "
        "it, in a new array of shape (number of particles, value size).");

  m.def("evaluate_gradient_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> value_shape
            = f->function_space()->element()->value_shape();
          std::vector<std::size_t> shape(value_shape.begin(),
                                         value_shape.end());
          shape.push_back(f->function_space()->mesh()->geometry().dim());
          Field<T> values("", shape, num_particles);
          leopart::transfer::transfer_gradient_to_particles<T, T>(pax, values,
                                                                  f);
          const std::size_t value_size = values.value_size();
          std::span<const T> data = values.data();
          return as_nbarray(std::vector<T>(data.begin(), data.end()),
                            {num_particles, value_size});
        },
        nb::arg("particles"), nb::arg("f"),
        "The gradient of the function at the particles, as "
        "transfer_gradient_to_particles gives it, in a new array of "
        "shape (number of particles, value size * geometric dimension).");

  m.def("evaluate_value_and_gradient_at_particles",
        [](const Particles<T>& pax,
           std::shared_ptr<const dolfinx::fem::Function<T>> f)
        {
          const std::size_t num_particles = pax.num_particles();
          std::span<const std::size_t> value_shape
            = f->function_space()->element()->value_shape();
          std::vector<std::size_t> shape(value_shape.begin(),
                                         value_shape.end());
          Field<T> values("", shape, num_particles);
          shape.push_back(f->function_space()->mesh()->geometry().dim());
          Field<T> gradients("", shape, num_particles);
          leopart::transfer::transfer_value_and_gradient_to_particles<T, T>(
            pax, values, gradients, f);
          std::span<const T> u = values.data();
          std::span<const T> g = gradients.data();
          return std::pair(
            as_nbarray(std::vector<T>(u.begin(), u.end()),
                       {num_particles, values.value_size()}),
            as_nbarray(std::vector<T>(g.begin(), g.end()),
                       {num_particles, gradients.value_size()}));
        },
        nb::arg("particles"), nb::arg("f"),
        "The function and its gradient at the particles, as "
        "evaluate_at_particles and evaluate_gradient_at_particles give "
        "them, with the particles pulled back to their cells once for "
        "both.");

  // Static condensation of the PDE-constrained projection
  using StaticCondensation = leopart::projection::StaticCondensation<T, T>;
  const std::string condensation_name = "StaticCondensation_" + type_name;
  nb::class_<StaticCondensation>(
    m, condensation_name.c_str(),
    "The static condensation of the PDE-constrained projection of a "
    "particle field onto W, with Lagrange multiplier in T, for matrices "
    "and vectors of this dtype. L and H are matrices with the sparsity "
    "patterns of the blocks that couple W and T to the flux variable. "
    "See leopart.projection.PDEStaticCondensation, which creates it.")
    .def(nb::init<std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  std::shared_ptr<const dolfinx::fem::FunctionSpace<T>>,
                  const dolfinx::la::MatrixCSR<T>&,
                  const dolfinx::la::MatrixCSR<T>&>(),
         nb::arg("W"), nb::arg("T"), nb::arg("L"), nb::arg("H"))
    .def("insert_sparsity", &StaticCondensation::insert_sparsity,
         nb::arg("pattern"),
         "Insert the nonzeros of the condensed matrix into a sparsity "
         "pattern on the space of the flux variable.")
    .def(
      "assemble",
      [](StaticCondensation& self, dolfinx::la::MatrixCSR<T>& A,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> b, const Particles<T>& pax,
         const Field<T>& field, const dolfinx::la::MatrixCSR<T>& N,
         const dolfinx::la::MatrixCSR<T>& G,
         const dolfinx::la::MatrixCSR<T>& L,
         const dolfinx::la::MatrixCSR<T>& H,
         std::optional<array_view<T>> Q, array_view<T> R)
      {
        self.assemble(A.mat_add_values(), std::span<T>(b.data(), b.size()),
                      pax, field, N, G, L, H, as_span(Q), as_span(R));
      },
      nb::arg("A"), nb::arg("b").noconvert(), nb::arg("particles"),
      nb::arg("field"), nb::arg("N"), nb::arg("G"), nb::arg("L"),
      nb::arg("H"), nb::arg("Q").noconvert().none(),
      nb::arg("R").noconvert(),
      "Add what eliminating the cells' unknowns contributes to the system "
      "of the flux variable, -C^T K^-1 C to the matrix A and -C^T K^-1 f "
      "to the array b, from the assembled blocks N, G, L and H, the "
      "arrays of the vectors Q (or None) and R, and the particles' mass "
      "matrix and the load vector of their scalar field. Neither A nor b "
      "is zeroed or finalised. Raises RuntimeError if a cell's system is "
      "singular.")
    .def(
      "backsubstitute",
      [](const StaticCondensation& self, array_view<T> psibar,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> psi,
         nb::ndarray<T, nb::ndim<1>, nb::c_contig> lambda)
      {
        self.backsubstitute(as_span(psibar),
                            std::span<T>(psi.data(), psi.size()),
                            std::span<T>(lambda.data(), lambda.size()));
      },
      nb::arg("psibar").noconvert(), nb::arg("psi").noconvert(),
      nb::arg("lam").noconvert(),
      "Set the DoFs of the owned cells in the arrays of the projection "
      "and of the Lagrange multiplier, from the array of the flux "
      "variable that solves the system of the last assemble, with its "
      "ghosts up to date.");

  // Advection functions
  declare_rk_callback<T, leopart::advect::Tableau<double>>(
    m, "Advance the particles one step by a ButcherTableau's method, "
       "calling relocation_callback(particles) each time their positions "
       "change.");
  declare_rk_callback<T, leopart::advect::LowStorageTableau<double>>(
    m, "Advance the particles one step by a low-storage method, calling "
       "relocation_callback(particles) each time their positions change. "
       "The callback must not stop particles at facets (relocate's "
       "stop_facets): to stop particles, use a ButcherTableau.");
  m.def("rk",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           const dolfinx::geometry::BoundingBoxTree<T>& tree,
           const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
           Particles<T>& ptcls,
           const leopart::advect::Tableau<double>& tableau,
           std::function<std::shared_ptr<dolfinx::fem::Function<T>>(double)>
             velocity_callback,
           const double t, const double dt,
           const PeriodicFacetPairing<T>* periodic,
           std::optional<array_view<std::int32_t>> stop_facets)
        {
          if (periodic)
          {
            leopart::advect::rk<T, double>(mesh, tree, global_tree, ptcls,
                                           tableau, velocity_callback, t, dt,
                                           *periodic, as_span(stop_facets));
          }
          else
          {
            leopart::advect::rk<T, double>(mesh, tree, global_tree, ptcls,
                                           tableau, velocity_callback, t, dt,
                                           as_span(stop_facets));
          }
        },
        nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
        nb::arg("particles"), nb::arg("tableau"),
        nb::arg("velocity_callback"), nb::arg("t"), nb::arg("dt"),
        nb::kw_only(), nb::arg("periodic").none() = nb::none(),
        nb::arg("stop_facets").noconvert().none() = nb::none(),
        "Advance the particles one step, relocating them in mesh with "
        "relocate(mesh, tree, global_tree), with periodic=periodic if "
        "given, which also translates the step's stored start position, "
        "and with stop_facets=stop_facets if given, which stops "
        "particles leaving the mesh through those facets, at a stage or "
        "at the end of the step, instead of deleting them. "
        "On a mesh with gdim above tdim, which relocate does not "
        "support, use rk with a relocation_callback calling "
        "relocate_bbox.");
  m.def("rk",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           const dolfinx::geometry::BoundingBoxTree<T>& tree,
           const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
           Particles<T>& ptcls,
           const leopart::advect::LowStorageTableau<double>& tableau,
           std::function<std::shared_ptr<dolfinx::fem::Function<T>>(double)>
             velocity_callback,
           const double t, const double dt,
           const PeriodicFacetPairing<T>* periodic)
        {
          if (periodic)
          {
            leopart::advect::rk<T, double>(mesh, tree, global_tree, ptcls,
                                           tableau, velocity_callback, t, dt,
                                           *periodic);
          }
          else
          {
            leopart::advect::rk<T, double>(mesh, tree, global_tree, ptcls,
                                           tableau, velocity_callback, t, dt);
          }
        },
        nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
        nb::arg("particles"), nb::arg("tableau"),
        nb::arg("velocity_callback"), nb::arg("t"), nb::arg("dt"),
        nb::kw_only(), nb::arg("periodic").none() = nb::none(),
        "Advance the particles one step by a low-storage method, "
        "relocating them in mesh with relocate(mesh, tree, global_tree), "
        "with periodic=periodic if given. Particles are not stopped at "
        "facets: to stop particles, use a ButcherTableau. "
        "On a mesh with gdim above tdim, which relocate does not "
        "support, use rk with a relocation_callback calling "
        "relocate_bbox.");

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

NB_MODULE(cpp, m)
{
  m.doc() = "LEoPart-x C++ interface";

  // Field classes, one per value type
  leopart::for_each_value_type([&m]<class U>() { declare_field<U>(m); });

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

  // Particles classes, one per position dtype, and the functions taking
  // them
  declare_particles<float>(m);
  declare_particles<double>(m);

  m.def("Particles",
        [](nb::args args, nb::kwargs kwargs)
        {
          // The positions are the second argument, or the keyword x
          nb::handle x;
          if (args.size() > 1)
            x = args[1];
          else if (kwargs.contains("x"))
            x = kwargs["x"];
          bool single = false;
          if (x.is_valid())
          {
            nb::object dtype = nb::getattr(x, "dtype", nb::none());
            single = !dtype.is_none()
                     and nb::cast<std::string>(dtype.attr("name"))
                           == "float32";
          }
          nb::handle cls = single ? nb::type<Particles<float>>()
                                  : nb::type<Particles<double>>();
          return cls(*args, **kwargs);
        },
        "Particles(comm, x, cells): particles at positions x, shape "
        "(num_particles, 2 or 3), in the given cells. Collective over "
        "comm, over which the particles' global IDs are unique. Returns a "
        "Particles_float32 if x has dtype float32, to be located in "
        "meshes of geometry dtype float32, and otherwise a "
        "Particles_float64.");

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
  // Advection Butcher Tableau
  using Tableau = leopart::advect::Tableau<double>;
  nb::class_<Tableau>(m, "ButcherTableau")
      .def(nb::init<std::size_t, std::vector<double>, std::vector<double>,
                    std::vector<double>>(),
           nb::arg("order"), nb::arg("a"), nb::arg("b"), nb::arg("c"))
      .def("__init__",
           [](Tableau* self,
              array_view<double, 2> a, const std::vector<double>& b,
              const std::vector<double>& c)
           {
             const auto arg_shape_check = [](
               const std::size_t i, const std::string iname,
               const std::size_t j, const std::string jname) {
                 if (i != j)
                   throw std::runtime_error(iname + " shape does not match "
                                            + jname + " shape");
               };
             arg_shape_check(a.shape(0), "a rows", a.shape(1), "a columns");
             arg_shape_check(a.shape(0), "a rows", b.size(), "b length");
             arg_shape_check(a.shape(0), "a rows", c.size(), "c length");

             std::vector<double> a_vec(a.data(), a.data() + a.size());
             const std::size_t order = b.size();
             new (self) Tableau(order, a_vec, b, c);
           },
           nb::arg("a").noconvert(), nb::arg("b"), nb::arg("c"))
      .def_prop_ro("a",
          [](const Tableau& self)
          {
            return nb::ndarray<const double, nb::numpy>(
              self.a.data(), {self.order, self.order});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro("b", vector_view(&Tableau::b),
                   nb::rv_policy::reference_internal)
      .def_prop_ro("c", vector_view(&Tableau::c),
                   nb::rv_policy::reference_internal)
      .def_ro("order", &Tableau::order)
      .def("field_name_xn", &Tableau::field_name_xn)
      .def("field_name_substep", &Tableau::field_name_substep,
           nb::arg("substep_n"))
      .def("check_and_create_fields",
           &Tableau::check_and_create_fields<float>, nb::arg("particles"))
      .def("check_and_create_fields",
           &Tableau::check_and_create_fields<double>, nb::arg("particles"));

  // Low-storage Runge-Kutta tableau
  using LowStorageTableau = leopart::advect::LowStorageTableau<double>;
  nb::class_<LowStorageTableau>(m, "LowStorageTableau")
      .def("__init__",
           [](LowStorageTableau* self, const std::size_t order,
              array_view<double> A, array_view<double> B,
              array_view<double> c)
           {
             const auto to_vector = [](array_view<double> a)
             { return std::vector<double>(a.data(), a.data() + a.size()); };
             new (self) LowStorageTableau(order, to_vector(A), to_vector(B),
                                          to_vector(c));
           },
           nb::arg("order"), nb::arg("A").noconvert(),
           nb::arg("B").noconvert(), nb::arg("c").noconvert(),
           "A Runge-Kutta method of the given order of accuracy in "
           "low-storage (2N) form: each stage s sets dx = A[s] dx + dt u "
           "and x = x + B[s] dx, with u the velocity at time t + c[s] dt, "
           "so the particles carry the one field dx whatever the number "
           "of stages. A[0] is stored as zero. Raises RuntimeError if A, B "
           "and c differ in size or are empty.")
      .def_prop_ro("A", vector_view(&LowStorageTableau::A),
                   nb::rv_policy::reference_internal)
      .def_prop_ro("B", vector_view(&LowStorageTableau::B),
                   nb::rv_policy::reference_internal)
      .def_prop_ro("c", vector_view(&LowStorageTableau::c),
                   nb::rv_policy::reference_internal)
      .def_ro("order", &LowStorageTableau::order)
      .def_prop_ro("num_stages", &LowStorageTableau::num_stages)
      .def("field_name_dx", &LowStorageTableau::field_name_dx)
      .def("check_and_create_fields",
           &LowStorageTableau::check_and_create_fields<float>,
           nb::arg("particles"))
      .def("check_and_create_fields",
           &LowStorageTableau::check_and_create_fields<double>,
           nb::arg("particles"));

  // Predefined tableaus
  namespace tableaus = leopart::advect::tableaus;
  nb::module_ tableaus_module = m.def_submodule("tableaus");
  tableaus_module.def_submodule("order1")
      .def("forward_euler", &tableaus::order1::forward_euler<double>);
  tableaus_module.def_submodule("order2")
      .def("generic_alpha", &tableaus::order2::generic_alpha<double>,
           nb::arg("alpha"))
      .def("explicit_midpoint", &tableaus::order2::explicit_midpoint<double>)
      .def("heun", &tableaus::order2::heun<double>)
      .def("ralston", &tableaus::order2::ralston<double>);
  tableaus_module.def_submodule("order3")
      .def("generic_alpha", &tableaus::order3::generic_alpha<double>,
           nb::arg("alpha"))
      .def("heun", &tableaus::order3::heun<double>)
      .def("wray", &tableaus::order3::wray<double>)
      .def("ralston", &tableaus::order3::ralston<double>)
      .def("ssp", &tableaus::order3::ssp<double>);
  tableaus_module.def_submodule("order4")
      .def("classic", &tableaus::order4::classic<double>)
      .def("kutta1901", &tableaus::order4::kutta1901<double>)
      .def("ralston", &tableaus::order4::ralston<double>);
  nb::module_ low_storage_module
    = tableaus_module.def_submodule("low_storage");
  low_storage_module.def_submodule("order1")
      .def("forward_euler",
           &tableaus::low_storage::order1::forward_euler<double>);
  low_storage_module.def_submodule("order2")
      .def("heun", &tableaus::low_storage::order2::heun<double>);
  low_storage_module.def_submodule("order3")
      .def("williamson", &tableaus::low_storage::order3::williamson<double>);
  low_storage_module.def_submodule("order4")
      .def("carpenter_kennedy",
           &tableaus::low_storage::order4::carpenter_kennedy<double>);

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
