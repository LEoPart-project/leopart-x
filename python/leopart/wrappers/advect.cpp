// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include "common.h"

#include <leopart/advect.h>

#include <nanobind/stl/variant.h>

namespace nb = nanobind;
using namespace leopart_wrappers;

namespace
{
/// Bind rk for particles in a mesh of geometry type T and a kind of
/// tableau
template <std::floating_point T, typename Tableau>
void declare_rk(nb::module_& m)
{
  using Function = std::shared_ptr<const dolfinx::fem::Function<T>>;
  m.def("rk",
        [](Particles<T>& ptcls, const Tableau& tableau,
           const std::vector<std::pair<
             std::string, std::variant<Function, nb::callable>>>& rates,
           const std::function<void(std::size_t, double)>& stage_callback,
           const std::function<void()>& relocate,
           const double t, const double dt)
        {
          std::vector<std::pair<std::string, leopart::advect::Rate<T>>>
            cpp_rates;
          for (const auto& [name, rate] : rates)
          {
            if (const auto* u = std::get_if<Function>(&rate))
              cpp_rates.emplace_back(name, *u);
            else
            {
              // Pass the property to Python by reference rather than by
              // copy
              cpp_rates.emplace_back(
                name, [f = std::get<nb::callable>(rate)](Property<T>& k)
                { f(nb::cast(&k, nb::rv_policy::reference)); });
            }
          }
          leopart::advect::rk<T, double>(
            ptcls, tableau, cpp_rates, stage_callback,
            [&relocate](Particles<T>&) { relocate(); }, t, dt);
        },
        nb::arg("particles"), nb::arg("tableau"), nb::arg("rates"),
        nb::arg("stage_callback").none(), nb::arg("relocate"),
        nb::arg("t"), nb::arg("dt"));
}
} // namespace

void leopart_wrappers::advect(nb::module_& m)
{
  // Butcher tableau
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
      .def("property_name_start", &Tableau::property_name_start,
           nb::arg("name"))
      .def("property_name_substep", &Tableau::property_name_substep,
           nb::arg("substep_n"), nb::arg("name"))
      .def("check_and_create_properties",
           &Tableau::check_and_create_properties<float>,
           nb::arg("particles"), nb::arg("names"))
      .def("check_and_create_properties",
           &Tableau::check_and_create_properties<double>,
           nb::arg("particles"), nb::arg("names"));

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
           nb::arg("B").noconvert(), nb::arg("c").noconvert())
      .def_prop_ro("A", vector_view(&LowStorageTableau::A),
                   nb::rv_policy::reference_internal)
      .def_prop_ro("B", vector_view(&LowStorageTableau::B),
                   nb::rv_policy::reference_internal)
      .def_prop_ro("c", vector_view(&LowStorageTableau::c),
                   nb::rv_policy::reference_internal)
      .def_ro("order", &LowStorageTableau::order)
      .def_prop_ro("num_stages", &LowStorageTableau::num_stages)
      .def("property_name_increment",
           &LowStorageTableau::property_name_increment, nb::arg("name"))
      .def("property_name_rate", &LowStorageTableau::property_name_rate,
           nb::arg("name"))
      .def("check_and_create_properties",
           &LowStorageTableau::check_and_create_properties<float>,
           nb::arg("particles"), nb::arg("names"), nb::arg("rate_names"))
      .def("check_and_create_properties",
           &LowStorageTableau::check_and_create_properties<double>,
           nb::arg("particles"), nb::arg("names"), nb::arg("rate_names"));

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

  // Runge-Kutta steps
  declare_rk<float, Tableau>(m);
  declare_rk<float, LowStorageTableau>(m);
  declare_rk<double, Tableau>(m);
  declare_rk<double, LowStorageTableau>(m);
}
