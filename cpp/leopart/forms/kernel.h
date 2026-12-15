// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once
#include <leopart/Field.h>
#include <leopart/Particles.h>
#include <leopart/common/utils.h>
#include <leopart/transfer/pull_back.h>

#include <algorithm>
#include <array>
#include <basix/cell.h>
#include <concepts>
#include <cstdint>
#include <dolfinx.h>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace leopart::forms
{
using leopart::utils::mdspan_t;


/// The integrand of a particle form at one point, as a kernel with the
/// signature of UFCx's tabulate_tensor. With the arguments and the
/// coefficients of the form constant on a cell, each with its value's
/// components as its degrees of freedom, and the cell being the
/// reference cell, it adds the integrand to a tensor with an index over
/// the components of each argument. It is passed the coefficients'
/// values at the point, the constants of the form and the vertices of
/// the reference cell, and nothing else.
///
/// FFCx generates such a kernel from a form on a space of piecewise
/// constants with a rule of one point of weight one.
template <std::floating_point T, std::floating_point U>
using integrand_fn = void (*)(T*, const T*, const T*, const U*, const int*,
                              const std::uint8_t*, void*);

/// The values at the particles of a coefficient of a particle form
template <std::floating_point T>
struct ParticleValues
{
  /// The values: those of particle p are the value_size entries from
  /// p * stride
  std::span<const T> data;

  /// The number of components of a value
  std::size_t value_size;

  /// The number of entries from one particle's value to the next's, no
  /// less than value_size. It is value_size for an array of the values
  /// alone, and greater for the leading columns of a wider array, as
  /// the positions on a mesh in two dimensions are of
  /// Particles::x().
  std::size_t stride;
};

namespace impl
{
/// What the kernel of a particle form holds: the basis at the particles
/// of the batch of cells that the assembler is in, and work memory for
/// one cell.
///
/// The kernel is called for one cell at a time, and seek() loads the
/// batch that starts at the cell when the cell is outside the batch
/// that is loaded. The assembler visits the cells in increasing order,
/// possibly skipping some, so each batch is loaded once in an assembly.
/// A cell that is not after the last is the start of another assembly,
/// which loads its batches again, the positions being read as they are
/// then.
template <std::floating_point U>
struct KernelState
{
  /// @param V The function space of the form
  /// @param pax The particles
  /// @param timer_name As for transfer::TabulatedBatch
  /// @param work_size The size of the work memory
  KernelState(const dolfinx::fem::FunctionSpace<U>& V, const Particles<U>& pax,
              const std::string& timer_name, std::size_t work_size)
      : KernelState(*V.mesh(), {std::cref(*V.element())}, pax, timer_name,
                    work_size)
  {
  }

  /// @param mesh The mesh of the form
  /// @param elements The elements whose bases the kernel reads, none of
  /// them mixed, which must outlive this object
  /// @param pax The particles
  /// @param timer_name As for transfer::TabulatedBatch
  /// @param work_size The size of the work memory
  /// @param derivatives As for transfer::TabulatedBatch
  KernelState(
      const dolfinx::mesh::Mesh<U>& mesh,
      const std::vector<
          std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>&
          elements,
      const Particles<U>& pax, const std::string& timer_name,
      std::size_t work_size,
      const std::vector<transfer::Derivatives>& derivatives = {})
      : batch(mesh, elements, pax.cell_offsets(), pax.x(), timer_name,
              derivatives),
        cells_end(
            mesh.topology()->index_map(mesh.topology()->dim())->size_local()),
        work(work_size), phi(elements.size())
  {
    // The entries of each element's basis at one particle: with its
    // gradient, the basis and its derivative in each direction
    const std::size_t gdim = mesh.geometry().dim();
    for (std::size_t e = 0; e < elements.size(); ++e)
    {
      const dolfinx::fem::FiniteElement<U>& element = elements[e];
      const bool gradient
          = e < derivatives.size()
            and derivatives[e] == transfer::Derivatives::physical;
      gradients.push_back(gradient);
      width.push_back((gradient ? 1 + gdim : 1) * element.space_dimension()
                      / element.block_size());
    }
  }

  /// Point phi at the bases at the particles of a cell of the loaded
  /// batch
  void set_cell(std::int32_t c)
  {
    for (std::size_t e = 0; e < phi.size(); ++e)
    {
      phi[e] = gradients[e] ? batch.basis_and_gradient(c, e).data()
                            : batch.basis(c, e).data();
    }
  }

  /// Load the batch that starts at a cell, unless the loaded batch
  /// holds the cell and was loaded in this assembly
  void seek(std::int32_t c)
  {
    if (c <= last or c >= c1)
      c1 = batch.load(c, cells_end);
    last = c;
  }

  /// The basis at the particles of the loaded batch
  transfer::TabulatedBatch<U> batch;

  /// The end of the owned cells, which no batch passes
  std::int32_t cells_end;

  /// The end of the cells of the loaded batch
  std::int32_t c1 = 0;

  /// The cell that seek() was last called for
  std::int32_t last = -1;

  /// One cell's tensor, accumulated in double precision
  std::vector<double> work;

  /// Each element's basis at the particles of the cell of set_cell():
  /// that of particle p of the cell is the width[e] entries from p *
  /// width[e], the basis first, and for an element tabulated with its
  /// gradient its derivative in each direction after it
  std::vector<const U*> phi;

  /// The number of entries of each element's basis at one particle
  std::vector<std::size_t> width;

  /// Whether each element is tabulated with its gradient
  std::vector<std::int8_t> gradients;
};

/// A form of one integral over the owned cells of a mesh
template <std::floating_point T, std::floating_point U, typename Kernel>
dolfinx::fem::Form<T, U> cell_form(
    std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh,
    const std::vector<std::shared_ptr<const dolfinx::fem::FunctionSpace<U>>>&
        spaces,
    Kernel&& kernel)
{
  const int tdim = mesh->topology()->dim();
  std::vector<std::int32_t> cells(
      mesh->topology()->index_map(tdim)->size_local());
  std::iota(cells.begin(), cells.end(), 0);

  std::map<std::tuple<dolfinx::fem::IntegralType, int, int>,
           dolfinx::fem::integral_data<T, U>>
      integrals;
  integrals.insert({{dolfinx::fem::IntegralType::cell, 0, 0},
                    dolfinx::fem::integral_data<T, U>(
                        std::forward<Kernel>(kernel), std::move(cells),
                        std::vector<int>())});
  return dolfinx::fem::Form<T, U>(spaces, std::move(integrals), mesh, {}, {},
                                  false, {});
}

/// The integrand of a particle form at one particle: integrand_fn with
/// the particle's data of the coefficients, on the reference cell.
template <std::floating_point T, std::floating_point U>
struct Integrand
{
  /// @param mesh The mesh of the form
  /// @param pax The particles
  /// @param fn The integrand at a point
  /// @param coefficients The values at the particles of each
  /// coefficient that \p fn reads, in its order
  /// @param size The size of the tensor that \p fn computes
  /// @throws std::runtime_error if a coefficient does not have a value
  /// for each particle
  Integrand(const dolfinx::mesh::Mesh<U>& mesh, const Particles<U>& pax,
            integrand_fn<T, U> fn,
            const std::vector<ParticleValues<T>>& coefficients,
            std::size_t size)
      : coefficients(coefficients), offsets(pax.cell_offsets()),
        num_indexed_cells(pax.num_cells()), G(size), _fn(fn)
  {
    const std::size_t num_particles = pax.num_particles();
    std::size_t w_size = 0;
    for (auto [data, value_size, stride] : coefficients)
    {
      // The last particle's value ends the data
      const std::size_t extent
          = num_particles > 0 ? (num_particles - 1) * stride + value_size : 0;
      if (stride < value_size or data.size() != extent)
      {
        throw std::runtime_error(
            "The data of a coefficient of a particle form has an extent of "
            + std::to_string(data.size()) + " and not of "
            + std::to_string(extent) + ", which is "
            + std::to_string(value_size) + " values for each of "
            + std::to_string(num_particles) + " particles, "
            + std::to_string(stride) + " apart.");
      }
      w_size += value_size;
    }
    _w.resize(w_size);

    // The reference cell's vertices, which are the nodes of the affine
    // cell that the integrand is compiled for
    const auto [x, shape] = basix::cell::geometry<U>(
        dolfinx::mesh::cell_type_to_basix_type(mesh.topology()->cell_type()));
    _x.assign(shape[0] * 3, 0);
    for (std::size_t i = 0; i < shape[0]; ++i)
      std::copy_n(x.data() + i * shape[1], shape[1], _x.data() + i * 3);
  }

  /// The first particle of a cell. The cell's particles are [begin(c),
  /// begin(c + 1)).
  std::int32_t begin(std::int32_t c) const
  {
    return offsets[std::min(c, num_indexed_cells)];
  }

  /// Set G to the integrand at a particle
  /// @param p The particle
  /// @param c The constants of the form
  void evaluate(std::size_t p, const T* c)
  {
    T* w = _w.data();
    for (auto [data, value_size, stride] : coefficients)
      w = std::copy_n(data.data() + p * stride, value_size, w);
    std::ranges::fill(G, 0);
    _fn(G.data(), _w.data(), c, _x.data(), nullptr, nullptr, nullptr);
  }

  /// The values at the particles of the coefficients
  std::vector<ParticleValues<T>> coefficients;

  /// The particles of cell c are [offsets[c], offsets[c + 1])
  std::span<const std::int32_t> offsets;

  /// The number of cells that the offsets cover
  std::int32_t num_indexed_cells;

  /// The integrand at the particle last evaluated
  std::vector<T> G;

private:
  integrand_fn<T, U> _fn;
  std::vector<T> _w;
  std::vector<U> _x;
};

/// A part of the function space of an argument of a particle form: the
/// space itself, or each of the spaces that a mixed space is made of.
/// Its basis is scalar-valued, possibly blocked, and its DoFs in a cell
/// follow one another, ordered (basis function, block).
struct Part
{
  /// The scalar basis, by its place among the bases that the form's
  /// kernel tabulates
  std::size_t basis;

  /// The number of functions of the scalar basis
  std::size_t n;

  /// The number of blocks
  std::size_t bs;

  /// The first of the part's DoFs among those of the space in a cell
  std::size_t dof0;

  /// The first of the part's blocks among those of the space, which is
  /// where the integrand's tensor holds the part's components
  std::size_t block0;
};

/// Add the parts of an element to those of a function space (see
/// Part): of a mixed element those of each of its elements, in a cell
/// one after another, and of any other element one part.
/// @param element The element
/// @param parts The parts of the space so far
/// @param bases The scalar bases that the parts so far refer to, to
/// which the element's are added unless they are among them
/// @throws std::runtime_error if the basis of an element does not
/// qualify (see transfer::check_scalar_basis)
template <std::floating_point U>
void add_parts(
    const dolfinx::fem::FiniteElement<U>& element, std::vector<Part>& parts,
    std::vector<std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>&
        bases)
{
  if (element.is_mixed())
  {
    for (auto& sub_element : element.sub_elements())
      add_parts(*sub_element, parts, bases);
    return;
  }

  transfer::check_scalar_basis(element, "Assembly of a particle form");
  const auto it = std::ranges::find_if(
      bases, [&element](const dolfinx::fem::FiniteElement<U>& e)
      { return e.basix_element() == element.basix_element(); });
  const auto basis
      = static_cast<std::size_t>(std::distance(bases.begin(), it));
  if (it == bases.end())
    bases.push_back(std::cref(element));
  const std::size_t bs = element.block_size();
  const std::size_t dof0
      = parts.empty() ? 0
                      : parts.back().dof0 + parts.back().n * parts.back().bs;
  const std::size_t block0
      = parts.empty() ? 0 : parts.back().block0 + parts.back().bs;
  parts.push_back({basis, element.space_dimension() / bs, bs, dof0, block0});
}
} // namespace impl
} // namespace leopart::forms
