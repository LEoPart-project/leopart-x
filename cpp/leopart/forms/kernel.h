// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once
#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/common/timing.h>
#include <leopart/common/utils.h>
#include <leopart/transfer/evaluate.h>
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
#include <variant>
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

/// A function of the mesh, or its gradient, as a coefficient of a
/// particle form. It is evaluated at the particles as the form is
/// assembled, in the pass over the particles that tabulates the basis of
/// the form's arguments.
template <std::floating_point T, std::floating_point U>
struct FunctionValues
{
  /// The function, not of a mixed space
  std::shared_ptr<const dolfinx::fem::Function<T, U>> function;

  /// Whether the coefficient is the function's gradient, each component
  /// of the value followed by its derivative in each direction, and not
  /// its value
  bool gradient;
};

/// A coefficient of a particle form
template <std::floating_point T, std::floating_point U>
using Coefficient = std::variant<ParticleValues<T>, FunctionValues<T, U>>;

namespace impl
{
/// The bases that a form's kernel tabulates at the same particles, those
/// of its arguments and of its functions, each once, and what is
/// tabulated of each besides the basis
template <std::floating_point U>
struct Bases
{
  /// The elements, none of them mixed
  std::vector<std::reference_wrapper<const dolfinx::fem::FiniteElement<U>>>
      elements;

  /// As for transfer::TabulatedBatch, for each element
  std::vector<transfer::Derivatives> derivatives;

  /// Add the basis of an element, unless it is there already
  /// @param element The element, which must outlive this object
  /// @param d What to tabulate of it besides the basis, as well as what
  /// is asked for already
  /// @return The place of the basis among the bases
  std::size_t add(const dolfinx::fem::FiniteElement<U>& element,
                  transfer::Derivatives d)
  {
    const auto it = std::ranges::find_if(
        elements, [&element](const dolfinx::fem::FiniteElement<U>& e)
        { return e.basix_element() == element.basix_element(); });
    const auto i
        = static_cast<std::size_t>(std::distance(elements.begin(), it));
    if (it == elements.end())
    {
      elements.push_back(std::cref(element));
      derivatives.push_back(d);
    }
    else
      derivatives[i] = std::max(derivatives[i], d);
    return i;
  }
};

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
  /// @return Whether a batch was loaded, whose cells are [c, c1)
  bool seek(std::int32_t c)
  {
    const bool load = c <= last or c >= c1;
    if (load)
      c1 = batch.load(c, cells_end);
    last = c;
    return load;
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
///
/// The coefficients that are functions are evaluated at the particles of
/// a batch at a time, by load() or seek(), before evaluate() is called
/// for a particle of the batch.
template <std::floating_point T, std::floating_point U>
struct Integrand
{
  /// @param mesh The mesh of the form
  /// @param pax The particles
  /// @param fn The integrand at a point
  /// @param coefficients The coefficients that \p fn reads, in its
  /// order
  /// @param size The size of the tensor that \p fn computes
  /// @param bases The bases that the batches of load() tabulate, to
  /// which those of the functions are added
  /// @param timer_name The time spent evaluating functions is
  /// registered under this name followed by " evaluate"
  /// @throws std::runtime_error if a coefficient does not have a value
  /// for each particle, a function is on another mesh or does not
  /// qualify (see transfer::FunctionEvaluator)
  Integrand(const dolfinx::mesh::Mesh<U>& mesh, const Particles<U>& pax,
            integrand_fn<T, U> fn,
            const std::vector<Coefficient<T, U>>& coefficients,
            std::size_t size, Bases<U>& bases, const std::string& timer_name)
      : offsets(pax.cell_offsets()), num_indexed_cells(pax.num_cells()),
        G(size), _fn(fn), _timer_evaluate(timer_name + " evaluate")
  {
    const std::size_t num_particles = pax.num_particles();
    std::size_t w_size = 0;
    for (const Coefficient<T, U>& coefficient : coefficients)
    {
      if (const auto* f = std::get_if<FunctionValues<T, U>>(&coefficient))
      {
        add_function(mesh, *f, bases);
        w_size += _sources.back().value_size;
        continue;
      }

      const auto& [data, value_size, stride]
          = std::get<ParticleValues<T>>(coefficient);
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
      _sources.push_back({data.data(), value_size, stride});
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

  /// Whether a coefficient is a function, so that load() or seek() is
  /// needed
  bool has_functions() const { return !_functions.empty(); }

  /// Evaluate the functions at the particles of a loaded batch
  /// @param batch The batch, which tabulates the bases that were passed
  /// to the constructor
  /// @param c0 The first cell of the batch
  /// @param c1 The end of the cells of the batch
  void load(transfer::TabulatedBatch<U>& batch, std::int32_t c0,
            std::int32_t c1)
  {
    if (_functions.empty())
      return;

    _timer_evaluate.resume();
    const std::size_t p0 = begin(c0);
    const std::size_t batch_np = begin(c1) - p0;
    for (Evaluated& f : _functions)
    {
      for (const auto& [source, values] :
           {std::pair(f.value, &f.value_b), std::pair(f.gradient,
                                                      &f.gradient_b)})
      {
        if (source < 0)
          continue;
        values->resize(batch_np * _sources[source].value_size);
        _sources[source].data = values->data();
        _sources[source].first = p0;
      }
    }

    // Every function at a particle before the next particle, so that
    // they share its Jacobian
    const transfer::CellPullBack<U>& pull = batch.pull_back();
    for (std::int32_t c = c0; c < c1; ++c)
    {
      if (begin(c) == begin(c + 1))
        continue;
      for (Evaluated& f : _functions)
        f.evaluator.set_cell(batch, c, f.basis);
      const std::size_t q0 = begin(c) - p0;
      transfer::for_each_particle(
          batch, c, _needs_jacobian,
          [&](std::size_t p)
          {
            for (Evaluated& f : _functions)
            {
              const std::size_t value_size = f.evaluator.value_size();
              if (f.value >= 0)
              {
                f.evaluator.value(p, pull,
                                  f.value_b.data() + (q0 + p) * value_size);
              }
              if (f.gradient >= 0)
              {
                f.evaluator.gradient(p, pull,
                                     f.gradient_b.data()
                                         + (q0 + p) * value_size * _gdim);
              }
            }
          });
    }
    _timer_evaluate.stop();
  }

  /// Load the batch of a kernel's state that holds a cell (see
  /// KernelState::seek()), and evaluate the functions at its particles
  void seek(KernelState<U>& state, std::int32_t c)
  {
    if (state.seek(c))
      load(state.batch, c, state.c1);
  }

  /// Set G to the integrand at a particle, of the loaded batch if
  /// has_functions()
  /// @param p The particle
  /// @param c The constants of the form
  void evaluate(std::size_t p, const T* c)
  {
    T* w = _w.data();
    for (const auto& [data, value_size, stride, first] : _sources)
      w = std::copy_n(data + (p - first) * stride, value_size, w);
    std::ranges::fill(G, 0);
    _fn(G.data(), _w.data(), c, _x.data(), nullptr, nullptr, nullptr);
  }

  /// The particles of cell c are [offsets[c], offsets[c + 1])
  std::span<const std::int32_t> offsets;

  /// The number of cells that the offsets cover
  std::int32_t num_indexed_cells;

  /// The integrand at the particle last evaluated
  std::vector<T> G;

private:
  // Where a coefficient's values are read from: those of particle p are
  // the value_size entries from (p - first) * stride
  struct Source
  {
    const T* data;
    std::size_t value_size, stride, first = 0;
  };

  // A function, with the place of its basis among those of the batch,
  // the sources that its value and its gradient at the particles of the
  // loaded batch are, or -1 where it is not asked for, and the memory for
  // them
  struct Evaluated
  {
    const dolfinx::fem::Function<T, U>* function;
    transfer::FunctionEvaluator<T, U> evaluator;
    std::size_t basis;
    int value = -1, gradient = -1;
    std::vector<T> value_b = {}, gradient_b = {};
  };

  // Add a source that is a function, evaluated once for its value and
  // its gradient if both are coefficients
  void add_function(const dolfinx::mesh::Mesh<U>& mesh,
                    const FunctionValues<T, U>& f, Bases<U>& bases)
  {
    auto V = f.function->function_space();
    if (V->mesh().get() != &mesh)
    {
      throw std::runtime_error(
          "A function in a particle form must be on the form's mesh.");
    }
    _gdim = mesh.geometry().dim();
    const int source = static_cast<int>(_sources.size());
    auto it = std::ranges::find_if(
        _functions, [&f](const Evaluated& g)
        {
          return g.function == f.function.get()
                 and (f.gradient ? g.gradient : g.value) < 0;
        });
    const bool gradient
        = f.gradient or (it != _functions.end() and it->gradient >= 0);

    // The evaluator refuses a space that does not qualify, before its
    // basis is added
    transfer::FunctionEvaluator<T, U> evaluator(f.function, gradient);
    const std::size_t basis = bases.add(
        *V->element(), gradient ? transfer::Derivatives::reference
                                : transfer::Derivatives::none);
    _needs_jacobian = _needs_jacobian or evaluator.needs_jacobian();

    const std::size_t value_size
        = evaluator.value_size() * (f.gradient ? _gdim : 1);
    _sources.push_back({nullptr, value_size, value_size});
    if (it == _functions.end())
    {
      _functions.push_back({f.function.get(), std::move(evaluator), basis});
      it = std::prev(_functions.end());
    }
    else
      it->evaluator = std::move(evaluator);
    (f.gradient ? it->gradient : it->value) = source;
  }

  std::vector<Source> _sources;
  std::vector<Evaluated> _functions;
  bool _needs_jacobian = false;
  std::size_t _gdim = 0;
  integrand_fn<T, U> _fn;
  utils::SectionTimer _timer_evaluate;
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
/// @param derivatives What to tabulate of the element's bases besides
/// the basis
/// @throws std::runtime_error if the basis of an element does not
/// qualify (see transfer::check_scalar_basis)
template <std::floating_point U>
void add_parts(
    const dolfinx::fem::FiniteElement<U>& element, std::vector<Part>& parts,
    Bases<U>& bases, transfer::Derivatives derivatives)
{
  if (element.is_mixed())
  {
    for (auto& sub_element : element.sub_elements())
      add_parts(*sub_element, parts, bases, derivatives);
    return;
  }

  transfer::check_scalar_basis(element, "Assembly of a particle form");
  const std::size_t basis = bases.add(element, derivatives);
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
