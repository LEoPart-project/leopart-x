// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/advect.h>
#include <leopart/relocate/periodic.h>

namespace nb = nanobind;
using namespace leopart_wrappers;
using leopart::relocate::PeriodicFacetPairing;

namespace
{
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

/// Bind rk for particles in a mesh of geometry type T
template <std::floating_point T>
void declare_advect(nb::module_& m)
{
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
}
} // namespace

void leopart_wrappers::advect(nb::module_& m)
{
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

  declare_advect<float>(m);
  declare_advect<double>(m);
}
