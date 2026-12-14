// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/relocate/periodic.h>

namespace nb = nanobind;
using namespace leopart_wrappers;
using leopart::relocate::PeriodicFacetPairing;

namespace
{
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

/// Bind Particles<T> as the Python class Particles_<NumPy name of T>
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
}
} // namespace

void leopart_wrappers::particles(nb::module_& m)
{
  // Field classes, one per value type
  leopart::for_each_value_type([&m]<class U>() { declare_field<U>(m); });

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
}
