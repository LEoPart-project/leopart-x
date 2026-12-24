// Copyright (c) 2020-2026 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <dolfinx.h>

#include <leopart/Particles.h>
#include <leopart/common/utils.h>
#include <leopart/relocate/search.h>


namespace leopart
{
namespace generation
{

/// A batch of mesh_fill is as many consecutive cells as are given at
/// most this many points between them, and at least one cell: the
/// geometry basis is tabulated at a batch's points in one call. The
/// transfers' batch size (transfer::batch_size), not measured again
/// here.
constexpr std::size_t batch_size = 512;

/// The finaliser of SplitMix64 (Steele, Lea and Flood, 2014), a
/// bijection of the 64-bit integers that mixes every bit of its
/// argument into every bit of its result
constexpr std::uint64_t mix64(std::uint64_t z)
{
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
  return z ^ (z >> 31);
}

/// The SplitMix64 random number generator, with a sequence for each
/// pair of a seed and a stream.
///
/// Its state is one integer, so starting a sequence costs two calls of
/// mix64, where seeding a `std::mt19937` fills 624 words: mesh_fill
/// starts one for each cell. The numbers are defined here and not by
/// the standard library, whose distributions differ between
/// implementations, so that a seed gives the same points everywhere.
class SplitMix64
{
public:
  /// Start the sequence of a seed and a stream
  void seed(std::uint64_t seed, std::uint64_t stream)
  {
    _state = mix64(mix64(seed + increment) + stream);
  }

  /// The next 64 random bits
  std::uint64_t operator()() { return mix64(_state += increment); }

  /// The next number, uniformly distributed in [0, 1): the leading bits
  /// of the next 64 as a fraction, as many as the type's mantissa
  /// holds. The `float` of a sequence is therefore its `double`
  /// rounded down.
  template <std::floating_point T>
  T uniform()
  {
    constexpr int digits = std::numeric_limits<T>::digits;
    constexpr T scale = T(1) / static_cast<T>(std::uint64_t(1) << digits);
    return static_cast<T>((*this)() >> (64 - digits)) * scale;
  }

private:
  static constexpr std::uint64_t increment = 0x9E3779B97F4A7C15u;
  std::uint64_t _state = 0;
};

/// Fill an array with points at random positions, uniformly
/// distributed, in the reference triangle
///
/// @param[in,out] rng The generator, which is advanced
/// @param[out] X The points, shape (number of points, 2), row major
template <std::floating_point T>
void random_reference_triangle(SplitMix64& rng, std::span<T> X)
{
  for (std::size_t i = 0; i + 1 < X.size(); i += 2)
  {
    T x = rng.uniform<T>();
    T y = rng.uniform<T>();

    // Fold the unit square into the triangle. 1 - y is exact, where
    // x + y may round down to 1
    if (x > 1 - y)
    {
      x = 1 - x;
      y = 1 - y;
    }
    X[i] = x;
    X[i + 1] = y;
  }
}

/// Fill an array with points at random positions, uniformly
/// distributed, in the reference tetrahedron
///
/// @param[in,out] rng The generator, which is advanced
/// @param[out] X The points, shape (number of points, 3), row major
template <std::floating_point T>
void random_reference_tetrahedron(SplitMix64& rng, std::span<T> X)
{
  for (std::size_t i = 0; i + 2 < X.size(); i += 3)
  {
    T x = 2 * rng.uniform<T>() - 1;
    T y = 2 * rng.uniform<T>() - 1;
    T z = 2 * rng.uniform<T>() - 1;

    // Fold the cube (-1, 1)^3 into the tetrahedron
    if ((x + z) > 0)
    {
      x = -x;
      z = -z;
    }

    if ((y + z) > 0)
    {
      z = -z - x - 1;
      y = -y;
    }
    else if ((x + y + z) > -1)
    {
      x = -x - z - 1;
      y = -y - z - 1;
    }

    X[i] = (1 + x) / 2;
    X[i + 1] = (1 + y) / 2;
    X[i + 2] = (1 + z) / 2;
  }
}

/// Fill an array with points at random positions, uniformly
/// distributed, in the reference quadrilateral or hexahedron,
/// \f( [0, 1)^d \f)
///
/// @param[in,out] rng The generator, which is advanced
/// @param[out] X The points, shape (number of points, d), row major
template <std::floating_point T>
void random_reference_cube(SplitMix64& rng, std::span<T> X)
{
  for (T& Xi : X)
    Xi = rng.uniform<T>();
}

/// Fill an array with points at random positions, uniformly
/// distributed, in the reference cell
///
/// @param[in] celltype The cell type: a triangle, a quadrilateral, a
/// tetrahedron or a hexahedron
/// @param[in,out] rng The generator, which is advanced
/// @param[out] X The points, shape (number of points, tdim), row major
/// @throws std::runtime_error for any other cell type
template <std::floating_point T>
void random_reference(
  dolfinx::mesh::CellType celltype, SplitMix64& rng, std::span<T> X)
{
  switch (celltype)
  {
  case dolfinx::mesh::CellType::triangle:
    return random_reference_triangle(rng, X);
  case dolfinx::mesh::CellType::tetrahedron:
    return random_reference_tetrahedron(rng, X);
  case dolfinx::mesh::CellType::quadrilateral:
  case dolfinx::mesh::CellType::hexahedron:
    return random_reference_cube(rng, X);
  default:
    throw std::runtime_error("Unsupported cell type");
  }
}

/// Create points at random positions in cells of the mesh, uniformly
/// distributed in each cell's reference coordinates.
///
/// A cell's points depend only on the seed and on the cell's key, the
/// index of the cell that \p key selects: they are a sequence of the
/// cell's own, of which the cell is given the first `np_per_cell[i]`.
/// So a seed gives each cell the same points whichever other cells are
/// filled and in whatever order, up to rounding in the tabulated
/// geometry basis, and a cell given more points keeps those it had. It
/// follows that filling a cell twice with one seed gives the same
/// points twice.
///
/// With CellKey::original_index a seed also gives each cell the same
/// points however the mesh is partitioned, unless the mesh was created
/// by refinement, whose new cells are numbered process by process.
/// With CellKey::global_index it gives them for one partition only.
///
/// @note Particles are generated in the cells given, which need not be
/// owned
///
/// @tparam T Position data type
/// @param mesh Finite element mesh
/// @param[in] np_per_cell Number of particles per cell
/// @param[in] cells The cells in which to generate particles
/// @param[in] seed The seed. Without one, each call on each process
/// draws its own from `std::random_device`.
/// @param[in] key The index of a cell that selects its sequence
///
/// @return tuple with point coordinates, shape (number of points,
/// gdim), row major, and cell indices, in the order of `cells`
/// @throws std::runtime_error if the mesh has more than one cell type,
/// or one that random_reference does not take, whether or not any cell
/// is given; or if \p key is CellKey::original_index and the topology
/// does not hold its cells' original indices
template<std::floating_point T>
std::tuple<std::vector<T>, std::vector<std::int32_t>>
mesh_fill(
  const dolfinx::mesh::Mesh<T>& mesh,
  std::span<const std::int32_t> np_per_cell,
  std::span<const std::int32_t> cells,
  const std::optional<std::size_t>& seed = std::nullopt,
  CellKey key = CellKey::original_index)
{
  if (np_per_cell.size() != cells.size())
    throw std::runtime_error(
      "Length of cells (" + std::to_string(cells.size()) + ") "
      "and particles per cell (" + std::to_string(np_per_cell.size()) + ") "
      "must be same");

  dolfinx::common::Timer timer("leopart::generation::mesh_fill");

  // Geometric and topological dimensions
  const std::size_t gdim = mesh.geometry().dim();
  const std::size_t tdim = mesh.topology()->dim();

  // Get coordinate map
  if (mesh.geometry().cmaps().size() > 1)
    throw std::runtime_error("Mixed topology not supported");
  const dolfinx::fem::CoordinateElement<T>& cmap
    = mesh.geometry().cmaps().front();
  const dolfinx::mesh::CellType celltype
    = mesh.topology()->cell_types().front();

  // Throws for a cell type that is not supported, on every process
  // alike: with no points, nothing is generated
  SplitMix64 rng;
  random_reference(celltype, rng, std::span<T>());

  // Prepare cell geometry
  auto x_dofmap = mesh.geometry().dofmaps().front();
  const std::size_t num_dofs_g = cmap.dim();
  std::span<const T> x_g = mesh.geometry().x();

  // The key of each cell given
  std::vector<std::int64_t> cell_key(cells.size());
  switch (key)
  {
  case CellKey::original_index:
  {
    const std::vector<std::vector<std::int64_t>>& original
      = mesh.topology()->original_cell_index;
    // A process may hold no cells, and so no indices: the indices are
    // missing only if there are fewer than cells
    const auto cell_map = mesh.topology()->index_map(tdim);
    if (original.empty()
        or original.front().size()
             < std::size_t(cell_map->size_local() + cell_map->num_ghosts()))
      throw std::runtime_error(
        "The mesh topology does not hold its cells' original indices: "
        "fill it with CellKey::global_index");
    std::ranges::transform(
      cells, cell_key.begin(),
      [original_cell = std::span<const std::int64_t>(original.front())](
        std::int32_t c) { return original_cell[c]; });
    break;
  }
  case CellKey::global_index:
    mesh.topology()->index_map(tdim)->local_to_global(cells, cell_key);
    break;
  }

  // Without a seed, 64 random bits: a seed drawn again would give a
  // cell the points it was given before
  std::uint64_t seed_value;
  if (seed.has_value())
    seed_value = *seed;
  else
  {
    std::random_device device;
    seed_value = (std::uint64_t(device()) << 32) | std::uint64_t(device());
  }

  // Data to be returned
  const std::size_t num_points = std::accumulate(
    np_per_cell.begin(), np_per_cell.end(), std::size_t(0));
  std::vector<T> xp_all(num_points * gdim);
  std::vector<std::int32_t> p_cells(num_points);

  // Work arrays of a batch: its points' reference coordinates, shape
  // (points, tdim), and the geometry basis at them, shape (points,
  // num_dofs_g), which grow to the largest batch; and a cell's nodes
  // relative to its first, shape (num_dofs_g, gdim)
  std::vector<T> X_b;
  std::vector<T> phi_b;
  std::vector<T> coordinate_dofs_b(num_dofs_g * gdim);

  // The first point of the batch among all points
  std::size_t p0 = 0;
  for (std::size_t i0 = 0; i0 < cells.size();)
  {
    // The batch is the cells [i0, i1)
    std::size_t i1 = i0;
    std::size_t batch_np = 0;
    do
    {
      batch_np += np_per_cell[i1];
      ++i1;
    } while (i1 < cells.size()
             and batch_np + np_per_cell[i1] <= batch_size);

    // Each cell's points on the reference cell, from the cell's own
    // sequence
    X_b.resize(batch_np * tdim);
    for (std::size_t i = i0, q = 0; i < i1; ++i)
    {
      const std::size_t np = np_per_cell[i];
      rng.seed(seed_value, cell_key[i]);
      random_reference(
        celltype, rng, std::span<T>(X_b.data() + q * tdim, np * tdim));
      q += np;
    }

    // The geometry basis at every point of the batch
    phi_b.resize(batch_np * num_dofs_g);
    if (batch_np > 0)
      cmap.tabulate(0, X_b, {batch_np, tdim}, phi_b);

    // Push forward relative to each cell's first node, so that float32
    // points are not rounded outside their cell (see
    // utils::cell_nodes_relative_to_first)
    const T* phi = phi_b.data();
    T* x = xp_all.data() + p0 * gdim;
    for (std::size_t i = i0; i < i1; ++i)
    {
      const std::int32_t c = cells[i];
      const std::size_t np = np_per_cell[i];
      const std::array<T, 3> origin
        = leopart::utils::cell_nodes_relative_to_first<T>(
          x_g, x_dofmap, c, gdim, coordinate_dofs_b);
      for (std::size_t p = 0; p < np; ++p, phi += num_dofs_g, x += gdim)
      {
        for (std::size_t j = 0; j < gdim; ++j)
        {
          // The first node, relative to itself, is zero
          T xj = 0;
          for (std::size_t k = 1; k < num_dofs_g; ++k)
            xj += phi[k] * coordinate_dofs_b[k * gdim + j];
          x[j] = origin[j] + xj;
        }
      }
      std::fill_n(p_cells.begin() + p0, np, c);
      p0 += np;
    }

    i0 = i1;
  }

  return {std::move(xp_all), std::move(p_cells)};
}

/// As `mesh_fill` for all cells in the mesh
template<std::floating_point T>
std::tuple<std::vector<T>, std::vector<std::int32_t>>
mesh_fill(
  const dolfinx::mesh::Mesh<T>& mesh,
  const std::size_t np_per_cell,
  const std::optional<std::size_t>& seed = std::nullopt,
  CellKey key = CellKey::original_index)
{
  const int tdim = mesh.topology()->dim();
  auto map = mesh.topology()->index_map(tdim);
  assert(map);
  const int num_cells = map->size_local();
  std::vector<std::int32_t> cells(num_cells, 0);
  std::iota(cells.begin(), cells.end(), 0);
  const std::vector<std::int32_t> np_per_cell_vec(
    num_cells, static_cast<std::int32_t>(np_per_cell));
  return mesh_fill(mesh, np_per_cell_vec, cells, seed, key);
}

/// Create a set of points located at the DoF coordinates of a
/// function space in every cell.
///
/// @note Coordinates may overlap.
///
/// @tparam T Function space geometry data type
/// @param V Function space DoF coordinates to generate
///
/// @return Array of \f(\mathbb{R}^d\f)-coordinates
template<std::floating_point T>
std::tuple<std::vector<T>, std::vector<std::int32_t>>
generate_at_dof_coords(const dolfinx::fem::FunctionSpace<T>& V)
{
  const std::vector<T> dof_coords = V.tabulate_dof_coordinates(false);
  const std::size_t tdim = V.mesh()->topology()->dim();
  const std::size_t n_cells = V.mesh()->topology()->index_map(tdim)->size_local();
  const std::size_t gdim = 3;

  // Assumed single cell type
  const std::size_t ndof_per_cell = V.dofmap()->cell_dofs(0).size();
  std::vector<T> px(n_cells * ndof_per_cell * gdim, 0.0);
  std::vector<std::int32_t> p_to_cells(n_cells * ndof_per_cell, 0);

  for (std::size_t c = 0; c < n_cells; ++c)
  {
    std::size_t dof_offset = 0;
    for (const auto& dof : V.dofmap()->cell_dofs(c))
    {
      const std::span<const T> dof_x(dof_coords.begin() + dof * gdim, gdim);
      std::copy(dof_x.begin(), dof_x.end(),
       px.begin() + c * ndof_per_cell * gdim + dof_offset * gdim);
      ++dof_offset;
    }

    std::fill_n(p_to_cells.begin() + c * ndof_per_cell, ndof_per_cell, c);
  }

  return {std::move(px), std::move(p_to_cells)};
}

/// Points that fill a disc, on rings about its centre, and the area
/// that each stands for: its share of the area between the two edges
/// of its ring. The areas sum to that of the disc.
///
/// The rings are of equal width, the nearest to \p spacing that
/// divides the radius, and the points of each ring are as far apart
/// around it, as nearly as a whole number of them allows. Ring i,
/// counted outwards from 0, starts at the angle of i radians, so that
/// the points of neighbouring rings do not line up.
///
/// @tparam T Position data type
/// @param centre The centre of the disc
/// @param radius The radius of the disc
/// @param spacing The distance between neighbouring points, about
/// @return The points, shape (number of points, 2), row major, and the
/// area of each
template <std::floating_point T>
std::tuple<std::vector<T>, std::vector<T>>
disc(std::array<T, 2> centre, T radius, T spacing)
{
  const std::size_t num_rings = std::max<std::size_t>(
    1, static_cast<std::size_t>(std::llround(radius / spacing)));
  const double width = static_cast<double>(radius) / num_rings;

  std::vector<T> x, areas;
  for (std::size_t i = 0; i < num_rings; ++i)
  {
    const double r = (i + 0.5) * width;
    const double circumference = 2.0 * std::numbers::pi * r;
    const std::size_t num_points = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::llround(circumference / width)));
    const T area = static_cast<T>(circumference * width / num_points);
    for (std::size_t j = 0; j < num_points; ++j)
    {
      const double angle = i + 2.0 * std::numbers::pi * j / num_points;
      x.push_back(static_cast<T>(centre[0] + r * std::cos(angle)));
      x.push_back(static_cast<T>(centre[1] + r * std::sin(angle)));
      areas.push_back(area);
    }
  }
  return {std::move(x), std::move(areas)};
}

/// Of a global set of points, which every process holds whole, those
/// in the owned cells of this process, and their cells: what a process
/// creates its Particles from, each with the points it is given here.
///
/// Every process is given the same points, in the same order. A point
/// is in a cell by relocation's containment test (see
/// Particles::relocate_bbox), which accepts points just outside a cell,
/// so a point at a boundary between processes may be in cells of
/// several: it is given to the process of lowest rank among them, and
/// so to one process only. A point in no cell of the mesh is given to
/// none.
///
/// Collective over the communicator of \p mesh: the processes agree
/// on the owner of each point, in one reduction over the points.
///
/// @tparam T Position data type
/// @param mesh The mesh
/// @param tree Tree of the owned cells of \p mesh, and of no others,
/// as relocate::create_relocation_trees(mesh) creates it
/// @param x The points, shape (number of points, xdim), row major,
/// the same on every process
/// @param xdim The number of components of each point, at most 3
/// @return The indices in \p x of the points in this process's owned
/// cells, in increasing order, and the cell of each
template <std::floating_point T>
std::tuple<std::vector<std::int32_t>, std::vector<std::int32_t>>
claim_from_global_points(const dolfinx::mesh::Mesh<T>& mesh,
              const dolfinx::geometry::BoundingBoxTree<T>& tree,
              std::span<const T> x, std::size_t xdim)
{
  dolfinx::common::Timer timer(
    "leopart::generation::claim_from_global_points");
  assert(xdim > 0 and xdim <= 3);
  const std::size_t num_points = x.size() / xdim;

  // DOLFINx's geometry routines take points of three components
  std::vector<T> padded(3 * num_points, 0.0);
  for (std::size_t i = 0; i < num_points; ++i)
    std::copy_n(x.begin() + i * xdim, xdim, padded.begin() + 3 * i);
  const std::vector<std::int32_t> found
    = relocate::locate_in_tree(mesh, tree, std::span<const T>(padded));

  // The owner of each point is the process of lowest rank that found
  // it
  const int rank = dolfinx::MPI::rank(mesh.comm());
  const int no_rank = std::numeric_limits<int>::max();
  std::vector<int> candidate(num_points), owner(num_points);
  std::ranges::transform(found, candidate.begin(), [rank, no_rank](auto c)
                         { return relocate::exists(c) ? rank : no_rank; });
  candidate.reserve(1);
  owner.reserve(1);
  MPI_Allreduce(candidate.data(), owner.data(), static_cast<int>(num_points),
                MPI_INT, MPI_MIN, mesh.comm());

  std::vector<std::int32_t> indices, cells;
  for (std::size_t i = 0; i < num_points; ++i)
  {
    if (owner[i] == rank)
    {
      indices.push_back(static_cast<std::int32_t>(i));
      cells.push_back(found[i]);
    }
  }
  return {std::move(indices), std::move(cells)};
}

} // namespace generation
}; // namespace leopart