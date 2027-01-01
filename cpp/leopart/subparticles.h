// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Particles.h>
#include <leopart/Property.h>
#include <leopart/relocate/records.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dolfinx.h>
#include <iterator>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace leopart::subparticles
{
/// The domains of particles: the piece of material that each particle
/// stands for, a parallelogram or parallelepiped centred on it, with
/// points spread over it.
///
/// The points are themselves particles, points(), so that sums over them
/// are assembled, and functions evaluated at them, as for any particles.
/// place() puts them over the domains, and average() takes a property of
/// the points back to the particles. What is done in between, such as
/// giving the points their properties and relocating them, is done with
/// points() itself.
///
/// @tparam T Value type of the positions
template <std::floating_point T>
class ParticleDomains
{
public:
  /// Create the domains' points, of which there are none until place().
  /// Collective over particles->comm().
  /// @param particles The particles
  /// @param points_per_edge The number n of points along each edge of a
  /// domain, which has n^d points for d edges
  /// @throws std::invalid_argument if \p points_per_edge is not positive
  ParticleDomains(std::shared_ptr<const Particles<T>> particles,
                  int points_per_edge)
    : _particles(particles), _points_per_edge(points_per_edge),
      _points(std::make_shared<Particles<T>>(
        particles->comm(), std::span<const T>(),
        std::span<const std::int32_t>(), particles->x().value_size()))
  {
    if (points_per_edge < 1)
      throw std::invalid_argument("A domain needs a point along each edge");
    _parent_rank
      = _points->template add_property<std::int32_t>("parent_rank", {});
    _parent_index
      = _points->template add_property<std::int32_t>("parent_index", {});
  }

  /// The points, the same object for the lifetime of the domains. The
  /// properties "parent_rank" and "parent_index" are the process and the
  /// local index that the particle of each point had at the last
  /// place().
  std::shared_ptr<Particles<T>> points() const { return _points; }

  /// Replace the points by new ones, at the centres of n equal parts of
  /// each edge of the domains of this process' particles,
  ///
  ///     x_pq = x_p + E_p xi_q,
  ///
  /// where the columns of E_p are the edges and the components of xi_q
  /// are of (2 i + 1) / (2 n) - 1 / 2, i = 0, ..., n - 1. Components of
  /// the positions past the edges' are the particle's.
  ///
  /// Each point is put in the cell of its particle, whether or not that
  /// contains it: relocate the points next. Their properties other than
  /// those of points() are zero. Collective, to assign global IDs.
  ///
  /// The points are in the order of the particles, and a particle's are
  /// consecutive, until they are relocated.
  ///
  /// @param edges The matrices E_p, shape `(number of particles, dim,
  /// dim)`, row-major
  /// @param dim The number of edges, and of components of each
  /// @throws std::invalid_argument if \p edges is not of that size, or
  /// \p dim exceeds the number of components of the positions
  void place(std::span<const T> edges, std::size_t dim)
  {
    dolfinx::common::Timer timer("leopart::ParticleDomains::place");

    const std::size_t num_particles = _particles->num_particles();
    const std::size_t xdim = _particles->x().value_size();
    if (dim > xdim or edges.size() != num_particles * dim * dim)
      throw std::invalid_argument(
        "Edges must be a square matrix for each particle, no larger than "
        "the number of components of its position");

    std::size_t num_points = 1;
    for (std::size_t j = 0; j < dim; ++j)
      num_points *= _points_per_edge;
    _points_per_particle = num_points;

    // xi_q, shape (num_points, dim)
    std::vector<T> xi(num_points * dim);
    for (std::size_t q = 0; q < num_points; ++q)
    {
      std::size_t i = q;
      for (std::size_t j = dim; j-- > 0; i /= _points_per_edge)
      {
        xi[q * dim + j] = T(2 * (i % _points_per_edge) + 1)
                            / T(2 * _points_per_edge)
                          - T(0.5);
      }
    }

    const std::size_t num_new = num_particles * num_points;
    std::vector<T> x(num_new * xdim);
    std::vector<std::int32_t> cells(num_new), parent(num_new);
    std::span<const std::int32_t> particle_to_cell
      = _particles->particle_to_cell();
    for (std::size_t p = 0; p < num_particles; ++p)
    {
      std::span<const T> x_p = _particles->x().data(p);
      std::span<const T> E = edges.subspan(p * dim * dim, dim * dim);
      for (std::size_t q = 0; q < num_points; ++q)
      {
        const std::size_t r = p * num_points + q;
        cells[r] = particle_to_cell[p];
        parent[r] = static_cast<std::int32_t>(p);
        std::span<T> x_pq = std::span(x).subspan(r * xdim, xdim);
        std::ranges::copy(x_p, x_pq.begin());
        for (std::size_t i = 0; i < dim; ++i)
          for (std::size_t j = 0; j < dim; ++j)
            x_pq[i] += E[i * dim + j] * xi[q * dim + j];
      }
    }

    const std::vector<std::int32_t> rank(
      num_new, dolfinx::MPI::rank(_points->comm()));
    std::vector<std::int32_t> old(_points->num_particles());
    std::iota(old.begin(), old.end(), 0);
    const std::array<typename Particles<T>::InitialValues, 2> values
      = {{{_parent_rank, std::span<const std::int32_t>(rank)},
          {_parent_index, std::span<const std::int32_t>(parent)}}};
    _points->delete_and_add_particles(old, x, cells, values);
  }

  /// Set a property of the particles to the mean of one of the points
  /// over the points of each particle, whichever processes those are on
  /// now. Collective.
  ///
  /// The sum over a particle's points is divided by the number placed,
  /// so a point deleted since counts as zero.
  ///
  /// @note The particles must have the indices that they had at the last
  /// place(): they must not have been relocated, added or deleted since.
  ///
  /// @param source The property of the points
  /// @param target The property of the particles
  /// @throws std::invalid_argument if the properties differ in value
  /// size, or are not of the points and of the particles
  void average(const Property<T>& source, Property<T>& target)
  {
    dolfinx::common::Timer timer("leopart::ParticleDomains::average");

    const std::size_t value_size = source.value_size();
    if (target.value_size() != value_size)
      throw std::invalid_argument(
        "The properties to average from and to differ in value size");
    if (source.data().size() != _points->num_particles() * value_size
        or target.data().size() != _particles->num_particles() * value_size)
      throw std::invalid_argument(
        "Average a property of the points to one of the particles");

    MPI_Comm comm = _points->comm();
    const int rank = dolfinx::MPI::rank(comm);
    std::span<const std::int32_t> parent_rank
      = _points->template property<std::int32_t>(_parent_rank).data();
    std::span<const std::int32_t> parent_index
      = _points->template property<std::int32_t>(_parent_index).data();

    // Sum over the points whose particles are on this process, and list
    // the others in order of particle
    std::ranges::fill(target.data(), T(0));
    std::vector<std::int32_t> remote;
    for (std::int32_t r = 0; r < _points->num_particles(); ++r)
    {
      if (parent_rank[r] == rank)
        add(target.data(parent_index[r]), source.data(r));
      else
        remote.push_back(r);
    }
    const auto parent = [&](std::int32_t r)
    { return std::pair(parent_rank[r], parent_index[r]); };
    std::ranges::stable_sort(remote, {}, parent);

    // The processes to send to, in increasing order
    std::vector<int> out_ranks;
    for (const std::int32_t r : remote)
      if (out_ranks.empty() or out_ranks.back() != parent_rank[r])
        out_ranks.push_back(parent_rank[r]);
    update_comm(out_ranks);

    // A record for each particle elsewhere: its index, then the sum over
    // its points here
    const std::size_t value_bytes = value_size * sizeof(T);
    const std::size_t record_size = sizeof(std::int32_t) + value_bytes;
    std::vector<std::byte> records;
    std::vector<int> dest;
    std::vector<T> sum(value_size);
    for (auto it = remote.begin(); it != remote.end();)
    {
      const auto p = parent(*it);
      std::ranges::fill(sum, T(0));
      for (; it != remote.end() and parent(*it) == p; ++it)
        add(sum, source.data(*it));

      const std::size_t offset = records.size();
      records.resize(offset + record_size);
      std::memcpy(records.data() + offset, &p.second, sizeof(std::int32_t));
      std::memcpy(records.data() + offset + sizeof(std::int32_t), sum.data(),
                  value_bytes);
      dest.push_back(static_cast<int>(
        std::ranges::lower_bound(_dest_ranks, p.first)
        - _dest_ranks.begin()));
    }

    const std::vector<std::byte> received
      = relocate::impl::exchange_records(_average_comm->comm(), records, dest,
                                         record_size);
    for (std::size_t offset = 0; offset < received.size();
         offset += record_size)
    {
      std::int32_t p;
      std::memcpy(&p, received.data() + offset, sizeof(std::int32_t));
      std::memcpy(sum.data(), received.data() + offset + sizeof(std::int32_t),
                  value_bytes);
      add(target.data(p), sum);
    }

    for (T& v : target.data())
      v /= T(_points_per_particle);
  }

private:
  /// Add values to a sum
  static void add(std::span<T> sum, std::span<const T> values)
  {
    for (std::size_t i = 0; i < sum.size(); ++i)
      sum[i] += values[i];
  }

  /// Create the communicator of average(), unless on every process the
  /// one of earlier calls reaches all of \p out_ranks, which are sorted.
  /// Collective.
  void update_comm(const std::vector<int>& out_ranks)
  {
    MPI_Comm comm = _points->comm();
    int keep = _average_comm.has_value()
               and std::ranges::includes(_dest_ranks, out_ranks);
    MPI_Allreduce(MPI_IN_PLACE, &keep, 1, MPI_INT, MPI_MIN, comm);
    if (keep)
      return;

    // Keep the destinations of earlier calls, so as not to alternate
    // between two sets
    std::vector<int> dest;
    std::ranges::set_union(out_ranks, _dest_ranks, std::back_inserter(dest));
    const std::vector<int> src
      = dolfinx::MPI::compute_graph_edges_nbx(comm, dest);
    _average_comm.reset();
    MPI_Comm neighbourhood;
    MPI_Dist_graph_create_adjacent(
      comm, src.size(), src.data(), MPI_UNWEIGHTED, dest.size(), dest.data(),
      MPI_UNWEIGHTED, MPI_INFO_NULL, false, &neighbourhood);
    _average_comm.emplace(neighbourhood, false);
    _dest_ranks = std::move(dest);
  }

  std::shared_ptr<const Particles<T>> _particles;
  std::size_t _points_per_edge;
  std::shared_ptr<Particles<T>> _points;

  // Handles of the properties of the points that say whose each is
  std::int32_t _parent_rank, _parent_index;

  // The number of points of each particle at the last place()
  std::size_t _points_per_particle = 1;

  // The neighbourhood communicator of average(), and the processes it
  // sends to, sorted
  std::optional<dolfinx::MPI::Comm> _average_comm;
  std::vector<int> _dest_ranks;
};
} // namespace leopart::subparticles
