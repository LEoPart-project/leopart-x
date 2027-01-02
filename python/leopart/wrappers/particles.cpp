// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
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
/// Bind Property<T> as the Python class Property_<NumPy name of T>
template <leopart::particle_value_type T>
void declare_property(nb::module_& m)
{
  const std::string pyname
    = "Property_" + std::string(leopart::value_type_name<T>());
  nb::class_<Property<T>>(m, pyname.c_str())
      .def("data",
          [](Property<T>& self)
          {
            const std::size_t value_size = self.value_size();
            std::span<T> array = self.data();
            return nb::ndarray<T, nb::numpy>(
              array.data(), {array.size() / value_size, value_size});
          },
          nb::rv_policy::reference_internal)
      .def_prop_ro("value_shape", &Property<T>::value_shape)
      .def_prop_ro("value_size", &Property<T>::value_size)
      .def_ro("name", &Property<T>::name);
}

/// Bind Particles<T> as the Python class Particles_<NumPy name of T>
template <std::floating_point T>
void declare_particles(nb::module_& m)
{
  const std::string type_name(leopart::value_type_name<T>());
  const std::string pyname = "Particles_" + type_name;

  nb::class_<Particles<T>>(m, pyname.c_str())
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
           nb::arg("cells").noconvert())
      .def_static(
        "from_points",
        [](const dolfinx::mesh::Mesh<T>& mesh,
           const dolfinx::geometry::BoundingBoxTree<T>& tree,
           const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
           array_view<T, 2> px, std::optional<nb::dict> properties,
           std::optional<array_view<std::int64_t>> global_ids)
        {
          const std::size_t n = px.shape(0);
          const std::size_t xdim = px.shape(1);
          if ((xdim != 2) and (xdim != 3))
            throw std::invalid_argument(
              "Particle position value size expected to be 2 or 3");

          // View each property's values, a C-contiguous array of one
          // of the properties' dtypes, which sets the property's.
          // properties keeps the arrays alive until from_points
          // returns.
          using NewPointProperty = Particles<T>::NewPointProperty;
          std::vector<NewPointProperty> new_properties;
          if (properties)
          {
            for (auto [key, value] : *properties)
            {
              if (!nb::isinstance<nb::str>(key))
                throw nb::type_error(
                  "Keys of properties must be property names (str)");
              const std::string name = nb::cast<std::string>(key);
              bool viewed = false;
              leopart::for_each_value_type(
                [&]<class U>()
                {
                  nb::ndarray<const U, nb::c_contig> a;
                  if (viewed or !nb::try_cast(value, a, false))
                    return;
                  if (a.ndim() == 0 or a.shape(0) != n)
                    throw std::invalid_argument(
                      "Values of property \"" + name
                      + "\" must have shape (len(x), *value_shape)");
                  std::vector<std::size_t> shape;
                  for (std::size_t d = 1; d < a.ndim(); ++d)
                    shape.push_back(a.shape(d));
                  new_properties.push_back(
                    {name, std::move(shape),
                     std::span<const U>(a.data(), a.size())});
                  viewed = true;
                });
              if (!viewed)
                throw nb::type_error(
                  ("Values of property \"" + name
                   + "\" must be a C-contiguous array of dtype "
                   + value_type_names())
                    .c_str());
            }
          }
          std::optional<std::span<const std::int64_t>> ids;
          if (global_ids)
            ids = as_span(*global_ids);
          return Particles<T>::from_points(mesh, tree, global_tree,
                                           as_span(px), xdim, new_properties,
                                           ids);
        },
        nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
        nb::arg("x").noconvert(), nb::arg("properties").none() = nb::none(),
        nb::arg("global_ids").noconvert().none() = nb::none())
      .def_prop_ro("comm",
                   [](const Particles<T>& self)
                   { return dolfinx_wrappers::MPICommWrapper(self.comm()); },
                   nb::keep_alive<0, 1>())
      .def("x", nb::overload_cast<>(&Particles<T>::x),
           nb::rv_policy::reference_internal)
      .def("add_property",
           [](Particles<T>& self, std::string name,
              const std::vector<std::size_t>& shape, nb::handle dtype_like)
           {
             if (dtype_like.is_none())
             {
               self.add_property(std::move(name), shape);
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
                   self.template add_property<U>(std::move(name), shape);
                   added = true;
                 }
               });
             if (!added)
               throw nb::type_error(("Unsupported property dtype " + dtype_name
                                     + "; expected " + value_type_names())
                                      .c_str());
           },
           nb::arg("name"), nb::arg("shape"),
           nb::arg("dtype").none() = nb::none())
      .def("add_particles",
          [](Particles<T>& self, array_view<T, 2> px,
             array_view<std::int32_t> cells, std::optional<nb::dict> values)
          {
            const std::size_t n = cells.shape(0);
            if (px.shape(0) != n or px.shape(1) != self.x().value_size())
              throw std::invalid_argument(
                "Particle positions must have shape (len(cells), "
                "x().value_size)");

            // View each property's values, a C-contiguous array of the
            // property's dtype. values keeps the arrays alive until
            // add_particles returns.
            using InitialValues = Particles<T>::InitialValues;
            std::vector<InitialValues> initial;
            if (values)
            {
              for (auto [key, value] : *values)
              {
                if (!nb::isinstance<nb::str>(key))
                  throw nb::type_error(
                    "Keys of values must be property names (str)");
                const std::string name = nb::cast<std::string>(key);
                const std::int32_t handle = self.property_handle(name);
                std::visit(
                  [&]<class U>(const Property<U>& f)
                  {
                    nb::ndarray<const U, nb::c_contig> a;
                    if (!nb::try_cast(value, a, false))
                      throw nb::type_error(
                        ("Initial values of property \"" + name
                         + "\" must be a C-contiguous array of dtype "
                         + std::string(leopart::value_type_name<U>()))
                          .c_str());
                    if (a.ndim() == 0 or a.shape(0) != n
                        or a.size() != n * f.value_size())
                      throw std::invalid_argument(
                        "Initial values of property \"" + name
                        + "\" must have shape (len(cells), *value_shape)");
                    initial.emplace_back(
                      handle, std::span<const U>(a.data(), a.size()));
                  },
                  self.any_property(handle));
              }
            }

            std::vector<std::int32_t> pidxs
              = self.add_particles(as_span(px), as_span(cells), initial);
            return as_nbarray(std::move(pidxs), {n});
          },
          nb::arg("x").noconvert(), nb::arg("cells").noconvert(),
          nb::arg("values").none() = nb::none())
      .def("delete_particles",
           [](Particles<T>& self, array_view<std::int32_t> pidxs)
           {
             self.delete_particles(as_span(pidxs));
           },
           nb::arg("pidxs").noconvert())
      .def("property",
           [](nb::pointer_and_handle<Particles<T>> self,
              const std::string& name)
           {
             return std::visit(
               [&self](auto& f)
               {
                 return nb::cast(&f, nb::rv_policy::reference_internal,
                                 self.h);
               },
               self.p->any_property(self.p->property_handle(name)));
           },
           nb::arg("name"))
      .def("num_particles", &Particles<T>::num_particles)
      .def("num_cells", &Particles<T>::num_cells)
      .def("cell_offsets",
           [](const Particles<T>& self)
           {
             std::span<const std::int32_t> offsets = self.cell_offsets();
             return nb::ndarray<const std::int32_t, nb::numpy>(
               offsets.data(), {offsets.size()});
           },
           nb::rv_policy::reference_internal)
      .def("particle_to_cell",
           [](const Particles<T>& self)
           {
             std::span<const std::int32_t> p2c = self.particle_to_cell();
             return nb::ndarray<const std::int32_t, nb::numpy>(
               p2c.data(), {p2c.size()});
           },
           nb::rv_policy::reference_internal)
      .def("global_ids",
           [](const Particles<T>& self)
           {
             std::span<const std::int64_t> ids = self.global_ids();
             return nb::ndarray<const std::int64_t, nb::numpy>(
               ids.data(), {ids.size()});
           },
           nb::rv_policy::reference_internal)
      .def("relocate_bbox",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
           {
             self.relocate_bbox(mesh, tree, global_tree);
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"))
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
           nb::arg("pidxs").noconvert())
      .def("drop_search_neighbourhood",
           &Particles<T>::drop_search_neighbourhood)
      .def("relocate",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              const PeriodicFacetPairing<T>* periodic,
              const std::vector<std::string>& translated_properties,
              std::optional<array_view<std::int32_t>> stop_facets)
           {
             std::vector<std::int32_t> pidxs(self.num_particles());
             std::iota(pidxs.begin(), pidxs.end(), 0);
             return periodic
                      ? self.relocate(mesh, tree, global_tree, *periodic,
                                      property_handles(
                                        self, translated_properties),
                                      pidxs, as_span(stop_facets))
                      : self.relocate(mesh, tree, global_tree, pidxs,
                                      as_span(stop_facets));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           nb::kw_only(), nb::arg("periodic").none() = nb::none(),
           nb::arg("translated_properties") = std::vector<std::string>{},
           nb::arg("stop_facets").noconvert().none() = nb::none())
      .def("relocate",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
              array_view<std::int32_t> pidxs,
              const PeriodicFacetPairing<T>* periodic,
              const std::vector<std::string>& translated_properties,
              std::optional<array_view<std::int32_t>> stop_facets)
           {
             return periodic
                      ? self.relocate(mesh, tree, global_tree, *periodic,
                                      property_handles(
                                        self, translated_properties),
                                      as_span(pidxs), as_span(stop_facets))
                      : self.relocate(mesh, tree, global_tree,
                                      as_span(pidxs), as_span(stop_facets));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("global_tree"),
           nb::arg("pidxs").noconvert(), nb::kw_only(),
           nb::arg("periodic").none() = nb::none(),
           nb::arg("translated_properties") = std::vector<std::string>{},
           nb::arg("stop_facets").noconvert().none() = nb::none())
      .def("relocate_bbox_on_proc",
           [](Particles<T>& self,
              const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              array_view<std::int32_t> pidxs)
           {
             self.relocate_bbox_on_proc(mesh, tree, as_span(pidxs));
           },
           nb::arg("mesh"), nb::arg("tree"), nb::arg("pidxs").noconvert())
      .def("relocate_refined",
           [](Particles<T>& self, const dolfinx::mesh::Mesh<T>& mesh,
              array_view<std::int32_t> parent_cell)
           { self.relocate_refined(mesh, as_span(parent_cell)); },
           nb::arg("mesh"), nb::arg("parent_cell").noconvert())
      .def("property_exists",
           [](const Particles<T>& self, const std::string& name)
           { return self.property_exists(name); },
           nb::arg("name"));
}
} // namespace

void leopart_wrappers::particles(nb::module_& m)
{
  // Property classes, one per value type
  leopart::for_each_value_type([&m]<class U>() { declare_property<U>(m); });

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
        });
}
