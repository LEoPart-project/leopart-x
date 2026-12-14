// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Field.h>
#include <leopart/Particles.h>
#include <leopart/transfer/transfer.h>
#include <leopart/common/utils.h>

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

/// Sums over particles as forms that DOLFINx assembles: the mass matrix
/// of the particles
///
/// \f[
///    M_{ij} = \sum_p \phi_i(x_p) \phi_j(x_p)
/// \f]
///
/// and the load vector of a particle field
///
/// \f[
///    b_i = \sum_p \phi_i(x_p) u_p,
/// \f]
///
/// where \f(\phi_i\f) is the basis of a function space, \f(x_p\f) the
/// \f(p\f)th particle's position and \f(u_p\f) its datum. They are the
/// matrix and the right-hand side of the l_2 projection of the field
/// onto the space, which transfer::transfer_to_function solves cell by
/// cell on a discontinuous space. Assembled globally they serve a
/// continuous space too, and can be added to the matrices and vectors
/// of other forms.
///
/// particle_form() is the form of a sum over particles of any integrand
/// that is given at a point, which these two are cases of.
///
/// Each is a dolfinx::fem::Form of one cell integral over the owned
/// cells, whose kernel holds the particles. DOLFINx's assembler passes
/// a kernel nothing that tells it which cell it is called for, so the
/// kernel reads the cell from its coefficients: these forms are
/// assembled with the coefficients of cell_coefficients(), and not with
/// those that DOLFINx packs for a form. assemble_matrix() and
/// assemble_vector() do so.
namespace leopart::assemble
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

/// The coefficients that a particle form is assembled with: each owned
/// cell's index, which is how the form's kernel learns its cell. Shape
/// (number of cells, 1).
///
/// @tparam T The scalar type of the form
/// @param num_cells The number of owned cells of the form's mesh
/// @throws std::runtime_error if T does not hold every cell's index
/// exactly: a float32 holds integers up to 2^24
template <std::floating_point T>
std::vector<T> cell_coefficients(std::int32_t num_cells)
{
  if constexpr ((std::numeric_limits<T>::digits) < 31)
  {
    const std::int32_t max_cells = std::int32_t(1)
                                   << std::numeric_limits<T>::digits;
    if (num_cells > max_cells)
    {
      throw std::runtime_error(
          "A particle form in this scalar type supports at most "
          + std::to_string(max_cells) + " cells on a process.");
    }
  }
  std::vector<T> cells(num_cells);
  std::iota(cells.begin(), cells.end(), T(0));
  return cells;
}

/// The bilinear form of the particles' mass matrix on a function space,
///
/// \f[
///    M_{ij} = \sum_p \phi_i(x_p) \phi_j(x_p).
/// \f]
///
/// On a blocked space each block has this matrix, and blocks are not
/// coupled.
///
/// The space may be continuous. Its basis must be scalar-valued,
/// possibly blocked, and mapped from the reference cell by the identity
/// (see transfer::check_scalar_basis).
///
/// The form is assembled with cell_coefficients() (see
/// leopart::assemble). It holds views of the particles' positions and
/// of their cells as they are now: create it again once particles have
/// been relocated, added or deleted.
///
/// @tparam T The scalar type of the form
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param V The function space of the test and trial functions
/// @param pax The particles, sorted by cell, which must outlive the
/// form
/// @param timer_name The time spent pulling particles back and
/// tabulating the basis as the form is assembled is registered under
/// this name followed by " pull back" and " tabulate"
/// @throws std::runtime_error if the space's basis does not qualify
template <std::floating_point T, std::floating_point U = T>
dolfinx::fem::Form<T, U>
mass_form(std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
          const Particles<U>& pax,
          const std::string& timer_name = "leopart::assemble::mass_form")
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  transfer::check_scalar_basis(*element, "Assembly of a particle form");
  const std::size_t bs = element->block_size();
  const std::size_t n = element->space_dimension() / bs;

  auto state
      = std::make_shared<impl::KernelState<U>>(*V, pax, timer_name, n * n);
  auto kernel = [state, n, bs](T* Ae, const T* w, const T*, const U*,
                               const int*, const std::uint8_t*, void*)
  {
    const std::int32_t c = static_cast<std::int32_t>(w[0]);
    state->seek(c);
    const transfer::TabulatedBatch<U>& batch = state->batch;
    const std::size_t cell_np = batch.begin(c + 1) - batch.begin(c);
    if (cell_np == 0)
      return;

    // The scalar basis's matrix, without a right-hand side
    const mdspan_t<double, 2> A(state->work.data(), n, n);
    transfer::assemble_l2_cell<U, T>(
        mdspan_t<const U, 2>(batch.basis(c).data(), cell_np, n),
        mdspan_t<const T, 2>(nullptr, cell_np, 0), A,
        mdspan_t<double, 2>(nullptr, n, 0));

    // A cell's DoFs are ordered (basis function, block)
    const std::size_t ndim = n * bs;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        for (std::size_t k = 0; k < bs; ++k)
          Ae[(i * bs + k) * ndim + j * bs + k] = static_cast<T>(A(i, j));
  };
  return impl::cell_form<T, U>(V->mesh(), {V, V}, std::move(kernel));
}

/// The linear form of the load vector of a particle field on a function
/// space,
///
/// \f[
///    b_i = \sum_p \phi_i(x_p) u_p.
/// \f]
///
/// On a blocked space, block k is the load of the field's kth
/// component.
///
/// The space and the form's use are as for mass_form(). The form also
/// holds a view of the field's data.
///
/// @tparam T The scalar type of the form, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param V The function space of the test function
/// @param pax The particles, sorted by cell, which must outlive the
/// form
/// @param field The field of \p pax, which must outlive the form
/// @param timer_name As for mass_form()
/// @throws std::runtime_error if the space's basis does not qualify, or
/// the field's value size is not the space's block size
template <std::floating_point T, std::floating_point U = T>
dolfinx::fem::Form<T, U>
load_form(std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
          const Particles<U>& pax, const Field<T>& field,
          const std::string& timer_name = "leopart::assemble::load_form")
{
  std::shared_ptr<const dolfinx::fem::FiniteElement<U>> element
      = V->element();
  assert(element);
  transfer::check_scalar_basis(*element, "Assembly of a particle form");
  transfer::check_field_value_size(*element, field);
  const std::size_t bs = element->block_size();
  const std::size_t n = element->space_dimension() / bs;

  auto state
      = std::make_shared<impl::KernelState<U>>(*V, pax, timer_name, n * bs);
  const std::span<const T> values = field.data();
  auto kernel = [state, values, n, bs](T* be, const T* w, const T*, const U*,
                                       const int*, const std::uint8_t*, void*)
  {
    const std::int32_t c = static_cast<std::int32_t>(w[0]);
    state->seek(c);
    const transfer::TabulatedBatch<U>& batch = state->batch;
    const std::int32_t q0 = batch.begin(c);
    const std::size_t cell_np = batch.begin(c + 1) - q0;
    if (cell_np == 0)
      return;

    const mdspan_t<const U, 2> phi(batch.basis(c).data(), cell_np, n);
    const mdspan_t<const T, 2> u(values.data() + q0 * bs, cell_np, bs);
    const mdspan_t<double, 2> b(state->work.data(), n, bs);
    std::ranges::fill(state->work, 0.0);
    for (std::size_t p = 0; p < cell_np; ++p)
    {
      for (std::size_t i = 0; i < n; ++i)
      {
        const double phi_i = phi(p, i);
        for (std::size_t k = 0; k < bs; ++k)
          b(i, k) += phi_i * u(p, k);
      }
    }
    for (std::size_t i = 0; i < n * bs; ++i)
      be[i] = static_cast<T>(state->work[i]);
  };
  return impl::cell_form<T, U>(V->mesh(), {V}, std::move(kernel));
}

/// The form of a sum over particles of an integrand that is given at a
/// point (see integrand_fn): with \f(G\f) the integrand's tensor at a
/// particle, test functions \f(\phi_i e_a\f) and trial functions
/// \f(\psi_j e_b\f), where \f(e_a\f) is the \f(a\f)th unit vector of
/// the components of a blocked space, the form's tensor is
///
/// \f[
///    A_{(i, a), (j, b)} = \sum_p \phi_i(x_p) G_{ab}(p) \psi_j(x_p),
/// \f]
///
/// for a bilinear form, without the trial function for a linear form,
/// and \f(\sum_p G(p)\f) for a functional. So mass_form() has
/// \f(G_{ab} = \delta_{ab}\f), and load_form() has the field's
/// \f(a\f)th component for \f(G_a\f).
///
/// An integrand in the gradient of an argument has, for that argument,
/// its components once for the value and once more for the derivative
/// in each direction of the mesh's geometry, the value's first: with
/// \f(D_0 \phi = \phi\f) and \f(D_m \phi = \partial \phi / \partial
/// x_m\f) for \f(m = 1, \ldots, d\f),
///
/// \f[
///    A_{(i, a), (j, b)} = \sum_p \sum_{m, n} D_m \phi_i(x_p)
///    G_{(m, a), (n, b)}(p) D_n \psi_j(x_p),
/// \f]
///
/// where the tensor's index of an argument is \f(m\f) times the number
/// of the argument's components plus \f(a\f), and \f(m\f) is zero
/// only for an argument without its gradient. The stiffness matrix of
/// the particles has \f(G_{(m, a), (n, b)} = \delta_{ab} \delta_{mn}\f)
/// for \f(m, n \geq 1\f), and zero otherwise.
///
/// Each space is as for mass_form(), or a mixed space of such spaces,
/// and the test and trial spaces need not have the same basis. On a
/// mixed space the components are the blocks of its spaces, one space
/// after another, each with its own basis: \f(\phi_i\f) above is then
/// the \f(i\f)th function of the basis of the space that component
/// \f(a\f) is of. The integrand's tensor has the components in this
/// order, as the kernel of a form on the mixed space of the piecewise
/// constants with the blocks of each space has.
///
/// The form is assembled with cell_coefficients() (see
/// leopart::assemble) and with the constants that the integrand reads.
/// It holds views of the particles' cells, of their positions unless it
/// is a functional, and of the coefficients' data, as they are now:
/// create it again once particles have been relocated, added or
/// deleted.
///
/// @tparam T The scalar type of the form
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param spaces The function spaces of the test and trial functions,
/// in that order: two for a bilinear form, one for a linear form and
/// none for a functional
/// @param mesh The mesh of the form
/// @param pax The particles, sorted by cell, which must outlive the
/// form
/// @param integrand The integrand at a point
/// @param coefficients The values at the particles of each coefficient
/// that the integrand reads, in its order, which must outlive the form.
/// The particles' positions are the values of a coefficient too, for an
/// integrand that depends on where the particle is: a view of them
/// where \p T is \p U, and a copy of them as \p T otherwise.
/// @param gradients Whether the integrand is in the gradient of the
/// test and of the trial function, as well as in its value
/// @param timer_name As for mass_form()
/// @throws std::runtime_error if there are more than two spaces, a
/// space's basis does not qualify, the spaces are not on the same mesh,
/// or a coefficient does not have a value for each particle
template <std::floating_point T, std::floating_point U = T>
dolfinx::fem::Form<T, U> particle_form(
    const std::vector<std::shared_ptr<const dolfinx::fem::FunctionSpace<U>>>&
        spaces,
    std::shared_ptr<const dolfinx::mesh::Mesh<U>> mesh,
    const Particles<U>& pax, integrand_fn<T, U> integrand,
    const std::vector<ParticleValues<T>>& coefficients,
    std::array<bool, 2> gradients = {false, false},
    const std::string& timer_name = "leopart::assemble::particle_form")
{
  if (spaces.size() > 2)
  {
    throw std::runtime_error(
        "A particle form has at most a test and a trial function.");
  }

  // The parts of each space, the bases that they share, the number of
  // blocks of each space, and how many times the integrand has them:
  // once for the value and once for each derivative
  std::array<std::vector<impl::Part>, 2> parts;
  std::vector<std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>
      bases;
  std::array<std::size_t, 2> num_blocks = {1, 1};
  std::array<std::size_t, 2> num_copies = {1, 1};
  for (std::size_t i = 0; i < spaces.size(); ++i)
  {
    impl::add_parts(*spaces[i]->element(), parts[i], bases);
    num_blocks[i] = parts[i].back().block0 + parts[i].back().bs;
    if (gradients[i])
      num_copies[i] = 1 + mesh->geometry().dim();
  }

  // A basis is tabulated with its gradient if an argument that it is
  // of has its gradient in the integrand
  std::vector<transfer::Derivatives> derivatives(
      bases.size(), transfer::Derivatives::none);
  for (std::size_t i = 0; i < spaces.size(); ++i)
  {
    if (gradients[i])
    {
      for (const impl::Part& part : parts[i])
        derivatives[part.basis] = transfer::Derivatives::physical;
    }
  }
  if (spaces.size() == 2 and spaces[0]->mesh() != spaces[1]->mesh())
  {
    throw std::runtime_error(
        "The test and trial spaces of a particle form must be on the same "
        "mesh.");
  }

  auto point = std::make_shared<impl::Integrand<T, U>>(
      *mesh, pax, integrand, coefficients,
      num_copies[0] * num_blocks[0] * num_copies[1] * num_blocks[1]);

  if (spaces.empty())
  {
    auto kernel = [point](T* M, const T* w, const T* c, const U*, const int*,
                          const std::uint8_t*, void*)
    {
      const std::int32_t cell = static_cast<std::int32_t>(w[0]);
      double sum = 0;
      for (std::int32_t p = point->begin(cell); p < point->begin(cell + 1);
           ++p)
      {
        point->evaluate(p, c);
        sum += point->G[0];
      }
      M[0] += static_cast<T>(sum);
    };
    return impl::cell_form<T, U>(mesh, spaces, std::move(kernel));
  }

  // An integrand in the gradient of an argument has a kernel of its
  // own, and the others keep theirs, whose loops are over the basis
  // alone
  const std::size_t ndim0 = spaces[0]->element()->space_dimension();
  if (spaces.size() == 1)
  {
    auto state = std::make_shared<impl::KernelState<U>>(
        *mesh, bases, pax, timer_name, ndim0, derivatives);
    if (gradients[0])
    {
      auto kernel
          = [state, point, parts0 = parts[0], num_blocks0 = num_blocks[0],
             num_copies0 = num_copies[0], ndim0](
                T* be, const T* w, const T* c, const U*, const int*,
                const std::uint8_t*, void*)
      {
        const std::int32_t cell = static_cast<std::int32_t>(w[0]);
        state->seek(cell);
        const transfer::TabulatedBatch<U>& batch = state->batch;
        const std::int32_t q0 = batch.begin(cell);
        const std::size_t cell_np = batch.begin(cell + 1) - q0;
        if (cell_np == 0)
          return;
        state->set_cell(cell);

        // A part's DoFs are ordered (basis function, block), and m is
        // zero for the basis and one more than the direction of its
        // derivative
        double* b = state->work.data();
        std::ranges::fill(state->work, 0.0);
        for (std::size_t p = 0; p < cell_np; ++p)
        {
          point->evaluate(q0 + p, c);
          for (const impl::Part& s : parts0)
          {
            const U* phi = state->phi[s.basis] + p * state->width[s.basis];
            double* b_s = b + s.dof0;
            for (std::size_t m = 0; m < num_copies0; ++m)
            {
              const U* phi_m = phi + m * s.n;
              const T* G = point->G.data() + m * num_blocks0 + s.block0;
              for (std::size_t i = 0; i < s.n; ++i)
              {
                const double phi_i = phi_m[i];
                for (std::size_t k = 0; k < s.bs; ++k)
                  b_s[i * s.bs + k] += phi_i * G[k];
              }
            }
          }
        }
        for (std::size_t i = 0; i < ndim0; ++i)
          be[i] = static_cast<T>(b[i]);
      };
      return impl::cell_form<T, U>(mesh, spaces, std::move(kernel));
    }

    auto kernel
        = [state, point, parts0 = parts[0], ndim0](
              T* be, const T* w, const T* c, const U*, const int*,
              const std::uint8_t*, void*)
    {
      const std::int32_t cell = static_cast<std::int32_t>(w[0]);
      state->seek(cell);
      const transfer::TabulatedBatch<U>& batch = state->batch;
      const std::int32_t q0 = batch.begin(cell);
      const std::size_t cell_np = batch.begin(cell + 1) - q0;
      if (cell_np == 0)
        return;

      for (std::size_t e = 0; e < state->phi.size(); ++e)
        state->phi[e] = batch.basis(cell, e).data();

      // A part's DoFs are ordered (basis function, block)
      double* b = state->work.data();
      std::ranges::fill(state->work, 0.0);
      for (std::size_t p = 0; p < cell_np; ++p)
      {
        point->evaluate(q0 + p, c);
        for (const impl::Part& s : parts0)
        {
          const U* phi = state->phi[s.basis] + p * s.n;
          const T* G = point->G.data() + s.block0;
          double* b_s = b + s.dof0;
          for (std::size_t i = 0; i < s.n; ++i)
          {
            const double phi_i = phi[i];
            for (std::size_t k = 0; k < s.bs; ++k)
              b_s[i * s.bs + k] += phi_i * G[k];
          }
        }
      }
      for (std::size_t i = 0; i < ndim0; ++i)
        be[i] = static_cast<T>(b[i]);
    };
    return impl::cell_form<T, U>(mesh, spaces, std::move(kernel));
  }

  const std::size_t ndim1 = spaces[1]->element()->space_dimension();
  auto state = std::make_shared<impl::KernelState<U>>(
      *mesh, bases, pax, timer_name, ndim0 * ndim1, derivatives);
  if (gradients[0] or gradients[1])
  {
    auto kernel = [state, point, parts0 = parts[0], parts1 = parts[1],
                   num_blocks, num_copies, ndim0,
                   ndim1](T* Ae, const T* w, const T* c, const U*, const int*,
                          const std::uint8_t*, void*)
    {
      const std::int32_t cell = static_cast<std::int32_t>(w[0]);
      state->seek(cell);
      const transfer::TabulatedBatch<U>& batch = state->batch;
      const std::int32_t q0 = batch.begin(cell);
      const std::size_t cell_np = batch.begin(cell + 1) - q0;
      if (cell_np == 0)
        return;
      state->set_cell(cell);

      // A part's DoFs are ordered (basis function, block), and m and n
      // are zero for a basis and one more than the direction of its
      // derivative
      const std::size_t size1 = num_copies[1] * num_blocks[1];
      const mdspan_t<double, 2> A(state->work.data(), ndim0, ndim1);
      std::ranges::fill(state->work, 0.0);
      for (std::size_t p = 0; p < cell_np; ++p)
      {
        point->evaluate(q0 + p, c);
        for (const impl::Part& s : parts0)
        {
          const U* phi = state->phi[s.basis] + p * state->width[s.basis];
          for (const impl::Part& t : parts1)
          {
            const U* psi = state->phi[t.basis] + p * state->width[t.basis];
            for (std::size_t m = 0; m < num_copies[0]; ++m)
            {
              const U* phi_m = phi + m * s.n;
              for (std::size_t n = 0; n < num_copies[1]; ++n)
              {
                const U* psi_n = psi + n * t.n;
                const T* G = point->G.data()
                             + (m * num_blocks[0] + s.block0) * size1
                             + n * num_blocks[1] + t.block0;
                for (std::size_t a = 0; a < s.bs; ++a)
                {
                  for (std::size_t b = 0; b < t.bs; ++b)
                  {
                    const double G_ab = G[a * size1 + b];
                    if (G_ab == 0)
                      continue;
                    for (std::size_t i = 0; i < s.n; ++i)
                    {
                      const double G_phi_i = G_ab * phi_m[i];
                      double* A_i = &A(s.dof0 + i * s.bs + a, t.dof0 + b);
                      for (std::size_t j = 0; j < t.n; ++j)
                        A_i[j * t.bs] += G_phi_i * psi_n[j];
                    }
                  }
                }
              }
            }
          }
        }
      }
      for (std::size_t i = 0; i < ndim0 * ndim1; ++i)
        Ae[i] = static_cast<T>(state->work[i]);
    };
    return impl::cell_form<T, U>(mesh, spaces, std::move(kernel));
  }

  auto kernel = [state, point, parts0 = parts[0], parts1 = parts[1],
                 num_blocks1 = num_blocks[1], ndim0,
                 ndim1](T* Ae, const T* w, const T* c, const U*, const int*,
                        const std::uint8_t*, void*)
  {
    const std::int32_t cell = static_cast<std::int32_t>(w[0]);
    state->seek(cell);
    const transfer::TabulatedBatch<U>& batch = state->batch;
    const std::int32_t q0 = batch.begin(cell);
    const std::size_t cell_np = batch.begin(cell + 1) - q0;
    if (cell_np == 0)
      return;

    for (std::size_t e = 0; e < state->phi.size(); ++e)
      state->phi[e] = batch.basis(cell, e).data();

    // A part's DoFs are ordered (basis function, block)
    const mdspan_t<double, 2> A(state->work.data(), ndim0, ndim1);
    std::ranges::fill(state->work, 0.0);
    for (std::size_t p = 0; p < cell_np; ++p)
    {
      point->evaluate(q0 + p, c);
      for (const impl::Part& s : parts0)
      {
        const U* phi = state->phi[s.basis] + p * s.n;
        for (const impl::Part& t : parts1)
        {
          const U* psi = state->phi[t.basis] + p * t.n;
          for (std::size_t a = 0; a < s.bs; ++a)
          {
            for (std::size_t b = 0; b < t.bs; ++b)
            {
              const double G_ab
                  = point->G[(s.block0 + a) * num_blocks1 + t.block0 + b];
              if (G_ab == 0)
                continue;
              for (std::size_t i = 0; i < s.n; ++i)
              {
                const double G_phi_i = G_ab * phi[i];
                double* A_i = &A(s.dof0 + i * s.bs + a, t.dof0 + b);
                for (std::size_t j = 0; j < t.n; ++j)
                  A_i[j * t.bs] += G_phi_i * psi[j];
              }
            }
          }
        }
      }
    }
    for (std::size_t i = 0; i < ndim0 * ndim1; ++i)
      Ae[i] = static_cast<T>(state->work[i]);
  };
  return impl::cell_form<T, U>(mesh, spaces, std::move(kernel));
}

/// Add the particles' mass matrix on a function space (see mass_form())
/// to a matrix.
///
/// As for DOLFINx's assembly of a form, the matrix is neither zeroed
/// nor finalised, rows and columns of DoFs with a boundary condition
/// are left out, and their diagonal is not set.
///
/// @tparam T The scalar type of the matrix
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param mat_add The function that adds a cell's values to the matrix
/// (see dolfinx::fem::assemble_matrix)
/// @param V The function space of the test and trial functions
/// @param pax The particles, sorted by cell
/// @param bcs The boundary conditions
/// @throws std::runtime_error As mass_form() and cell_coefficients(),
/// or if the pull-back of a particle does not converge
template <std::floating_point T, std::floating_point U = T>
void assemble_matrix(
    auto mat_add, std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
    const Particles<U>& pax,
    const std::vector<
        std::reference_wrapper<const dolfinx::fem::DirichletBC<T, U>>>& bcs
    = {})
{
  const std::string timer_name = "leopart::assemble::assemble_matrix";
  dolfinx::common::Timer timer(timer_name);
  const dolfinx::fem::Form<T, U> a = mass_form<T, U>(V, pax, timer_name);
  const std::vector<T> cells = cell_coefficients<T>(
      a.domain(dolfinx::fem::IntegralType::cell, 0, 0).size());
  dolfinx::fem::assemble_matrix(
      mat_add, a, std::span<const T>(),
      {{{dolfinx::fem::IntegralType::cell, 0},
        {std::span<const T>(cells), 1}}},
      bcs);
}

/// Add the load vector of a particle field on a function space (see
/// load_form()) to a vector.
///
/// As for DOLFINx's assembly of a form, the vector is not zeroed, and
/// the values added to ghost DoFs are left for the caller to send to
/// their owners.
///
/// @tparam T The scalar type of the vector, and the field's value type
/// @tparam U The geometry type of the mesh and of the particles'
/// positions
/// @param b The vector's array, including its ghosts
/// @param V The function space of the test function
/// @param pax The particles, sorted by cell
/// @param field The field of \p pax
/// @throws std::runtime_error As load_form() and cell_coefficients(),
/// or if the pull-back of a particle does not converge
template <std::floating_point T, std::floating_point U = T>
void assemble_vector(std::span<T> b,
                     std::shared_ptr<const dolfinx::fem::FunctionSpace<U>> V,
                     const Particles<U>& pax, const Field<T>& field)
{
  const std::string timer_name = "leopart::assemble::assemble_vector";
  dolfinx::common::Timer timer(timer_name);
  const dolfinx::fem::Form<T, U> L = load_form<T, U>(V, pax, field, timer_name);
  const std::vector<T> cells = cell_coefficients<T>(
      L.domain(dolfinx::fem::IntegralType::cell, 0, 0).size());
  dolfinx::fem::assemble_vector(
      b, L, std::span<const T>(),
      {{{dolfinx::fem::IntegralType::cell, 0},
        {std::span<const T>(cells), 1}}});
}
} // namespace leopart::assemble
