// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <cassert>
#include <cstring>
#include <dolfinx.h>
#include <limits>
#include <numeric>
#include <ranges>
#include <spdlog/spdlog.h>

#include "generation.h"
#include "Particles.h"
#include "walk.h"

using namespace leopart;

namespace
{
/// Throw unless n particles can be indexed by std::int32_t
void check_num_particles(std::size_t n)
{
  if (n > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::overflow_error(
      "Number of particles on a process would exceed the largest "
      "std::int32_t");
}

/// The start of the record of a particle that Particles::relocate hands
/// over to another process. The particle's position, global ID and
/// fields follow in the same record.
struct Handover
{
  /// Global index of the cell containing the particle, if found, or
  /// else the cell to continue its walk from
  std::int64_t cell;

  /// Number of cells the particle's walk may still visit
  std::int32_t steps;

  /// Whether the particle is in cell (1) or not (0)
  std::int32_t found;
};
} // namespace

template <std::floating_point T>
Particles<T>::Particles(MPI_Comm comm, std::span<const T> x,
                        std::span<const std::int32_t> cells,
                        const std::size_t gdim) :
                        _particle_to_cell(cells.begin(), cells.end()),
                        _x("x", {gdim}, cells.size()),
                        _global_ids("global_id", {}, cells.size()),
                        _comm(comm)
{
  if (x.size() != cells.size() * gdim)
    throw std::invalid_argument(
      "Number of particle positions and cells differ");
  check_num_particles(cells.size());
  std::ranges::copy(x, _x.data().begin());

  // Negative cells, conventionally -1, mark particles to drop. The rest
  // are given global IDs in the order given.
  std::vector<std::int64_t> ids;
  for (std::int32_t& c : _particle_to_cell)
    c = std::max(c, INVALID_CELL);
  ids.resize(std::ranges::count_if(
    _particle_to_cell, [](std::int32_t c) { return c != INVALID_CELL; }));
  assign_new_global_ids(ids);
  std::span<std::int64_t> gids = _global_ids.data();
  for (std::size_t p = 0, i = 0; p < _particle_to_cell.size(); ++p)
  {
    if (_particle_to_cell[p] != INVALID_CELL)
      gids[p] = ids[i++];
  }

  sort_by_cell(0);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::assign_new_global_ids(std::span<std::int64_t> ids)
{
  // Processes number their new particles consecutively, in rank order
  const std::int64_t num_local = ids.size();
  std::int64_t offset = 0;
  MPI_Exscan(&num_local, &offset, 1, MPI_INT64_T, MPI_SUM, _comm.comm());
  if (dolfinx::MPI::rank(_comm.comm()) == 0)
    offset = 0; // MPI_Exscan leaves rank 0's result undefined
  std::int64_t num_global = 0;
  MPI_Allreduce(&num_local, &num_global, 1, MPI_INT64_T, MPI_SUM,
                _comm.comm());

  std::iota(ids.begin(), ids.end(), _next_global_id + offset);
  _next_global_id += num_global;
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::check_comm(MPI_Comm comm) const
{
  int result = MPI_UNEQUAL;
  MPI_Comm_compare(_comm.comm(), comm, &result);
  if (result != MPI_IDENT and result != MPI_CONGRUENT)
    throw std::invalid_argument(
      "Communicator differs from the particles' communicator");
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::check_indices(std::span<const std::int32_t> pidxs) const
{
  if (std::ranges::any_of(pidxs, [n = num_particles()](std::int32_t p)
                          { return p < 0 or p >= n; }))
    throw std::out_of_range("Particle index out of range");
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::vector<std::int32_t> Particles<T>::add_particles(
  std::span<const T> x, std::span<const std::int32_t> cells,
  std::span<const InitialValues> values)
{
  const std::size_t xdim = _x.value_size();
  if (x.size() != cells.size() * xdim)
    throw std::invalid_argument(
      "Number of particle positions and cells differ");
  if (std::ranges::any_of(cells, [](std::int32_t c) { return c < 0; }))
    throw std::invalid_argument("Particle cells must be non-negative");

  // Initial values indexed by field handle. A default AnyValues is empty,
  // so fields without values are zero.
  std::vector<AnyValues> field_values(_fields.size());
  std::vector<bool> given(_fields.size(), false);
  for (const auto& [handle, v] : values)
  {
    const AnyField& f = any_field(handle);
    if (given[handle])
      throw std::invalid_argument(
        "Initial values of field \"" + leopart::name(f) + "\" given twice");
    given[handle] = true;
    std::visit(
      [&]<class U>(const Field<U>& g)
      {
        const auto* s = std::get_if<std::span<const U>>(&v);
        if (!s)
          throw std::invalid_argument(
            "Initial values of field \"" + g.name + "\" must have value "
            "type " + std::string(value_type_name<U>()));
        if (s->size() != cells.size() * g.value_size())
          throw std::invalid_argument(
            "Initial values of field \"" + g.name + "\" must have "
            + std::to_string(g.value_size()) + " values per new particle");
      },
      f);
    field_values[handle] = v;
  }

  std::vector<std::int64_t> ids(cells.size());
  assign_new_global_ids(ids);
  sort_by_cell(num_cells(), {.cells = cells,
                             .x = x,
                             .x_stride = xdim,
                             .global_ids = ids,
                             .fields = field_values});

  // The sort is stable and places rows after the existing particles, so
  // in each cell the new particles are the last, in the order given
  std::vector<std::int32_t> next(num_cells(), 0);
  for (const std::int32_t c : cells)
    ++next[c];
  for (std::int32_t c = 0; c < num_cells(); ++c)
    next[c] = _cell_offsets[c + 1] - next[c];
  std::vector<std::int32_t> pidxs(cells.size());
  for (std::size_t i = 0; i < cells.size(); ++i)
    pidxs[i] = next[cells[i]]++;
  return pidxs;
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::delete_particles(std::span<const std::int32_t> pidxs)
{
  check_indices(pidxs);
  for (const std::int32_t p : pidxs)
    _particle_to_cell[p] = INVALID_CELL;
  sort_by_cell(num_cells());
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::sort_by_cell(std::int32_t num_cells, const NewRows& rows)
{
  dolfinx::common::Timer timer("leopart::Particles::sort_by_cell");

  // Particles, including those marked INVALID_CELL, then rows: source s
  // is particle s if s < num_slots, and otherwise row s - num_slots
  const std::int32_t num_slots = this->num_particles();
  check_num_particles(num_slots + rows.cells.size());
  auto cell_of = [&](std::int32_t s)
  {
    return s < num_slots ? _particle_to_cell[s] : rows.cells[s - num_slots];
  };
  const std::int32_t num_sources
    = num_slots + static_cast<std::int32_t>(rows.cells.size());

  for (std::int32_t s = 0; s < num_sources; ++s)
    num_cells = std::max(num_cells, cell_of(s) + 1);

  // Count the particles in each cell, then offsets[c] is the new index
  // of the first particle in cell c
  std::vector<std::int32_t> offsets(num_cells + 1, 0);
  for (std::int32_t s = 0; s < num_sources; ++s)
  {
    if (const std::int32_t c = cell_of(s); c != INVALID_CELL)
      ++offsets[c + 1];
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  const std::int32_t num_particles = offsets.back();

  // src[i] is the source of the particle that moves to index i.
  // Visiting sources in order makes the sort stable.
  std::vector<std::int32_t> src(num_particles);
  {
    std::vector<std::int32_t> next(offsets.begin(), offsets.end() - 1);
    for (std::int32_t s = 0; s < num_sources; ++s)
    {
      if (const std::int32_t c = cell_of(s); c != INVALID_CELL)
        src[next[c]++] = s;
    }
  }

  // Move the particle data, unless it is already in place. Sources
  // beyond num_slots are rows, which every Field::gather reads from the
  // given arrays.
  const bool identity = num_particles == num_slots
    and std::ranges::equal(src, std::views::iota(std::int32_t(0), num_slots));
  if (!identity)
  {
    _x.gather(src, rows.x, rows.x_stride);
    for (std::size_t h = 0; h < _fields.size(); ++h)
    {
      std::visit(
        [&]<class U>(Field<U>& f)
        {
          std::span<const U> values;
          if (h < rows.fields.size())
          {
            if (auto* v = std::get_if<std::span<const U>>(&rows.fields[h]))
              values = *v;
          }
          f.gather(src, values);
        },
        _fields[h]);
    }
    _global_ids.gather(src, rows.global_ids);
  }

  _particle_to_cell.resize(num_particles);
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    std::fill(_particle_to_cell.begin() + offsets[c],
              _particle_to_cell.begin() + offsets[c + 1], c);
  }
  _cell_offsets = std::move(offsets);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox_on_proc(
  const dolfinx::mesh::Mesh<T>& mesh, std::span<const std::int32_t> pidxs)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate_bbox_on_proc");
  check_indices(pidxs);

  // TODO: Handle ghosts
  const int tdim = mesh.topology()->dim();
  std::shared_ptr<const dolfinx::common::IndexMap> map =
    mesh.topology()->index_map(tdim);
  const std::int32_t total_cells = map->size_local();

  // Create bbox tree for mesh
  std::vector<std::int32_t> cells(total_cells);
  std::iota(cells.begin(), cells.end(), 0);
  dolfinx::geometry::BoundingBoxTree<T> tree(
    mesh, tdim, 0.0, std::span<const std::int32_t>(cells));

  // Get positions of required pidxs, padded to 3 components
  const std::vector<T> xp = positions_padded(pidxs);

  dolfinx::common::Timer timer1("leopart::Particles::relocate_bbox_on_proc collisions");
  dolfinx::graph::AdjacencyList<std::int32_t> cell_candidates =
    dolfinx::geometry::compute_collisions<T>(tree, std::span<const T>(xp));
  dolfinx::graph::AdjacencyList<std::int32_t> cells_collided =
    dolfinx::geometry::compute_colliding_cells<T>(
      mesh, cell_candidates, std::span<const T>(xp));
  timer1.stop();
  timer1.flush();

  // Assign each particle its new cell. Particles outside the mesh are
  // dropped by the sort.
  dolfinx::common::Timer timer2("leopart::Particles::relocate_bbox_on_proc post process");
  for (std::int32_t l = 0; l < cells_collided.num_nodes(); ++l)
  {
    std::span<const std::int32_t> collided = cells_collided.links(l);
    _particle_to_cell[pidxs[l]] = collided.empty() ? INVALID_CELL : collided[0];
  }
  timer2.stop();
  timer2.flush();

  sort_by_cell(total_cells);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox(const dolfinx::mesh::Mesh<T>& mesh)
{
  std::vector<std::int32_t> pidxs(num_particles());
  std::iota(pidxs.begin(), pidxs.end(), 0);
  relocate_bbox(mesh, pidxs);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox(
  const dolfinx::mesh::Mesh<T>& mesh, std::span<const std::int32_t> pidxs)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate_bbox");
  check_indices(pidxs);
  check_comm(mesh.comm());

  if (dolfinx::MPI::size(mesh.comm()) == 1)
  {
    relocate_bbox_on_proc(mesh, pidxs);
    return;
  }
  const std::int32_t rank = dolfinx::MPI::rank(mesh.comm());

  // TODO: Handle ghosts
  std::shared_ptr<const dolfinx::common::IndexMap> map =
    mesh.topology()->index_map(mesh.topology()->dim());
  const std::int32_t total_cells = map->size_local();

  // Find ownership of the geometry points
  const PointOwnership own = determine_point_ownership(mesh, pidxs);

  // Particles leaving this process, to another process or out of the
  // mesh, are dropped by the sort
  std::vector<std::int32_t> pidxs_on_proc;
  for (std::size_t i = 0; i < own.src_owner.size(); ++i)
  {
    if (own.src_owner[i] == rank)
      pidxs_on_proc.push_back(pidxs[i]);
    else
      _particle_to_cell[pidxs[i]] = INVALID_CELL;
  }

  // Assign particles staying on this process their new cell. The
  // received entries are added as rows, except those this process sent
  // to itself, which are already in storage.
  std::vector<std::int32_t> row_cells(own.dest_owner.size());
  {
    std::size_t on_proc_offset = 0;
    for (std::size_t i = 0; i < own.dest_owner.size(); ++i)
    {
      if (own.dest_owner[i] == rank)
      {
        _particle_to_cell[pidxs_on_proc[on_proc_offset++]] = own.dest_cells[i];
        row_cells[i] = INVALID_CELL;
      }
      else
        row_cells[i] = own.dest_cells[i];
    }
  }

  std::vector<AnyValues> row_fields;
  row_fields.reserve(own.dest_fields.size());
  for (const AnyField& f : own.dest_fields)
  {
    row_fields.push_back(std::visit(
      []<class U>(const Field<U>& g) -> AnyValues { return g.data(); }, f));
  }

  // Communicated points are padded to 3 components
  sort_by_cell(total_cells, {.cells = row_cells,
                             .x = own.dest_points,
                             .x_stride = 3,
                             .global_ids = own.dest_global_ids.data(),
                             .fields = row_fields});
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(const dolfinx::mesh::Mesh<T>& mesh)
{
  std::vector<std::int32_t> pidxs(num_particles());
  std::iota(pidxs.begin(), pidxs.end(), 0);
  return relocate(mesh, pidxs);
}
//------------------------------------------------------------------------
template <std::floating_point T>
MPI_Comm Particles<T>::handover_comm(
  const std::shared_ptr<const dolfinx::common::IndexMap>& cell_map)
{
  // Every process is given the same mesh, so all agree whether to
  // create the communicator
  if (!_handover_comm or _handover_cell_map.lock() != cell_map)
  {
    std::span<const int> dest = cell_map->src();
    std::span<const int> src = cell_map->dest();
    MPI_Comm comm;
    MPI_Dist_graph_create_adjacent(
      cell_map->comm(), src.size(), src.data(), MPI_UNWEIGHTED, dest.size(),
      dest.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &comm);
    _handover_comm.emplace(comm, false);
    _handover_cell_map = cell_map;
  }
  return _handover_comm->comm();
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(
  const dolfinx::mesh::Mesh<T>& mesh, std::span<const std::int32_t> pidxs)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate");
  check_indices(pidxs);
  check_comm(mesh.comm());

  // The same on every process, so all take the same branch
  if (!walk::CellWalker<T>::supported(mesh))
  {
    relocate_bbox(mesh, pidxs);
    return static_cast<std::int32_t>(pidxs.size());
  }

  const int tdim = mesh.topology()->dim();
  {
    // Creating facets is collective
    std::shared_ptr<dolfinx::mesh::Topology> topology
      = mesh.topology_mutable();
    topology->create_entities(tdim - 1);
    topology->create_connectivity(tdim - 1, tdim);
    topology->create_connectivity(tdim, tdim - 1);
  }

  const std::shared_ptr<const dolfinx::common::IndexMap> cell_map
    = mesh.topology()->index_map(tdim);
  const std::int32_t num_owned_cells = cell_map->size_local();
  const std::int64_t first_cell = cell_map->local_range()[0];
  std::span<const std::int64_t> ghosts = cell_map->ghosts();
  std::span<const int> ghost_owners = cell_map->owners();
  const bool parallel = dolfinx::MPI::size(mesh.comm()) > 1;
  MPI_Comm comm = parallel ? handover_comm(cell_map) : MPI_COMM_NULL;

  // Processes particles are handed over to, and received from (see
  // handover_comm). Sorted.
  std::span<const int> dest_ranks = cell_map->src();
  std::span<const int> src_ranks = cell_map->dest();

  // A particle handed over is one record: a Handover, then its position
  // (all of its xdim components), global ID and the values of each
  // field, in order of handle. Values are copied with std::memcpy, so
  // need no alignment.
  const std::size_t gdim = mesh.geometry().dim();
  const std::size_t xdim = _x.value_size();
  const std::size_t ncopy = std::min(xdim, gdim);
  const std::size_t x_offset = sizeof(Handover);
  const std::size_t id_offset = x_offset + xdim * sizeof(T);
  std::size_t record_size = id_offset + sizeof(std::int64_t);
  std::vector<std::size_t> field_offsets(_fields.size());
  std::vector<std::size_t> field_bytes(_fields.size());
  for (std::size_t h = 0; h < _fields.size(); ++h)
  {
    field_bytes[h] = std::visit([]<class U>(const Field<U>& f)
                                { return f.value_size() * sizeof(U); },
                                _fields[h]);
    field_offsets[h] = record_size;
    record_size += field_bytes[h];
  }

  // Records to hand over, and the index in dest_ranks of each one's
  // destination
  std::vector<std::byte> outgoing;
  std::vector<int> outgoing_dest;

  // Queue a record for the owner of ghost cell `cell`, with its Handover
  // written, and return it for the caller to write the rest
  auto queue = [&](std::int32_t cell, bool found, std::int32_t steps)
  {
    const std::int32_t g = cell - num_owned_cells;
    const Handover h{.cell = ghosts[g], .steps = steps, .found = found};
    outgoing_dest.push_back(static_cast<int>(std::distance(
      dest_ranks.begin(), std::ranges::lower_bound(dest_ranks,
                                                   ghost_owners[g]))));
    const std::size_t pos = outgoing.size();
    outgoing.resize(pos + record_size);
    std::memcpy(outgoing.data() + pos, &h, sizeof(Handover));
    return outgoing.data() + pos;
  };

  // Whether a walk that ended as w, with `steps` cells left to visit,
  // ends in a ghost cell from which its owner can go on
  auto hand_over = [num_owned_cells](const walk::Walk& w, std::int32_t steps)
  { return w.cell >= num_owned_cells and (w.found or steps > 0); };

  // Walk each particle to its new cell. Positions may store more
  // components than the mesh's gdim, e.g. 2D points padded to 3; a
  // particle with a non-zero extra component is outside a mesh of lower
  // dimension, which relocate_bbox decides. Missing components are zero.
  dolfinx::common::Timer timer_walk("leopart::Particles::relocate walk");
  std::span<const T> x = _x.data();
  std::span<const std::int64_t> ids = _global_ids.data();
  walk::CellWalker<T> walker(mesh);
  std::vector<std::int32_t> lost;
  std::int32_t num_sent = 0;
  std::array<T, 3> xp{};
  for (const std::int32_t p : pidxs)
  {
    std::span<const T> xp_all = x.subspan(p * xdim, xdim);
    std::copy_n(xp_all.begin(), ncopy, xp.begin());
    const bool in_gdim = std::all_of(xp_all.begin() + ncopy, xp_all.end(),
                                     [](T v) { return v == T(0); });
    const walk::Walk w
      = in_gdim ? walker.locate(std::span<const T>(xp.data(), gdim),
                                _particle_to_cell[p])
                : walk::Walk{};
    const std::int32_t steps = walk::max_walk_steps - w.steps;
    if (w.found and w.cell < num_owned_cells)
      _particle_to_cell[p] = w.cell;
    else if (hand_over(w, steps))
    {
      std::byte* record = queue(w.cell, w.found, steps);
      std::memcpy(record + x_offset, xp_all.data(), xdim * sizeof(T));
      std::memcpy(record + id_offset, &ids[p], sizeof(std::int64_t));
      for (std::size_t h = 0; h < _fields.size(); ++h)
      {
        std::visit([&](const auto& f)
                   {
                     std::memcpy(record + field_offsets[h], f.data(p).data(),
                                 field_bytes[h]);
                   },
                   _fields[h]);
      }
      _particle_to_cell[p] = INVALID_CELL;
      ++num_sent;
    }
    else
      lost.push_back(p);
  }
  timer_walk.stop();
  timer_walk.flush();

  // Hand particles over in rounds, until none is left to hand over.
  // Received particles that stay on this process are kept as records,
  // with their cell: an owned cell, or `parked` if their walk failed.
  // Each round's walks visit at least one cell, out of each particle's
  // budget, so there are at most walk::max_walk_steps rounds.
  dolfinx::common::Timer timer_handover(
    "leopart::Particles::relocate hand-over");
  const std::int32_t parked = num_owned_cells;
  std::vector<std::byte> staged;
  std::vector<std::int32_t> staged_cells;
  std::int32_t num_staged_lost = 0;
  std::int64_t num_lost_global = 0;
  for (bool first = true;; first = false)
  {
    // Processes agree whether to go on, and how many particles fell
    // back, and on the first round whether any has ghost cells
    const std::int64_t num_lost
      = static_cast<std::int64_t>(lost.size()) + num_staged_lost;
    const std::array<std::int64_t, 3> local{
      static_cast<std::int64_t>(outgoing_dest.size()), num_lost,
      cell_map->num_ghosts() > 0};
    std::array<std::int64_t, 3> global = local;
    if (parallel)
    {
      MPI_Allreduce(local.data(), global.data(), 3, MPI_INT64_T, MPI_SUM,
                    mesh.comm());
    }
    if (first and parallel and global[2] == 0 and !_warned_unghosted)
    {
      _warned_unghosted = true;
      if (dolfinx::MPI::rank(mesh.comm()) == 0)
      {
        spdlog::warn(
          "leopart::Particles::relocate: the mesh has no ghost cells, so "
          "particles moving to another process are found by the much "
          "slower global search. Create the mesh with ghost cells, e.g. "
          "GhostMode.shared_facet, for them to be handed over directly.");
      }
    }
    if (global[0] == 0)
    {
      num_lost_global = global[1];
      break;
    }

    // Send each record to its destination: a count per neighbour, then
    // the records, each record one element of an MPI type
    std::vector<int> send_counts(dest_ranks.size(), 0);
    for (const int d : outgoing_dest)
      ++send_counts[d];
    std::vector<int> send_displs(dest_ranks.size() + 1, 0);
    std::partial_sum(send_counts.begin(), send_counts.end(),
                     send_displs.begin() + 1);
    std::vector<std::byte> send(outgoing.size());
    {
      std::vector<int> next(send_displs.begin(), send_displs.end() - 1);
      for (std::size_t i = 0; i < outgoing_dest.size(); ++i)
      {
        std::memcpy(send.data() + next[outgoing_dest[i]]++ * record_size,
                    outgoing.data() + i * record_size, record_size);
      }
    }
    outgoing.clear();
    outgoing_dest.clear();

    std::vector<int> recv_counts(src_ranks.size());
    send_counts.reserve(1);
    recv_counts.reserve(1);
    MPI_Neighbor_alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(),
                          1, MPI_INT, comm);
    std::vector<int> recv_displs(src_ranks.size() + 1, 0);
    std::partial_sum(recv_counts.begin(), recv_counts.end(),
                     recv_displs.begin() + 1);
    std::vector<std::byte> received(recv_displs.back() * record_size);

    MPI_Datatype record_type;
    MPI_Type_contiguous(static_cast<int>(record_size), MPI_BYTE,
                        &record_type);
    MPI_Type_commit(&record_type);
    MPI_Neighbor_alltoallv(send.data(), send_counts.data(),
                           send_displs.data(), record_type, received.data(),
                           recv_counts.data(), recv_displs.data(),
                           record_type, comm);
    MPI_Type_free(&record_type);

    // Settle each received particle in the cell it was found in, or walk
    // on from the cell it was handed over at
    for (std::size_t r = 0; r < received.size(); r += record_size)
    {
      const std::byte* record = received.data() + r;
      Handover h;
      std::memcpy(&h, record, sizeof(Handover));
      const std::int64_t cell = h.cell - first_cell;
      walk::Walk w;
      if (cell < 0 or cell >= num_owned_cells)
        w = {};
      else if (h.found)
        w = {.cell = static_cast<std::int32_t>(cell), .found = true};
      else
      {
        std::memcpy(xp.data(), record + x_offset, ncopy * sizeof(T));
        w = walker.locate(std::span<const T>(xp.data(), gdim),
                          static_cast<std::int32_t>(cell), h.steps);
      }

      const std::int32_t steps = h.steps - w.steps;
      if (w.found and w.cell < num_owned_cells)
        staged_cells.push_back(w.cell);
      else if (hand_over(w, steps))
      {
        std::memcpy(queue(w.cell, w.found, steps) + x_offset,
                    record + x_offset, record_size - x_offset);
        continue;
      }
      else
      {
        staged_cells.push_back(parked);
        ++num_staged_lost;
      }
      staged.insert(staged.end(), record, record + record_size);
    }
  }

  // Unpack the received particles staying on this process into arrays
  const std::size_t num_rows = staged_cells.size();
  std::vector<T> row_x(num_rows * xdim);
  std::vector<std::int64_t> row_ids(num_rows);
  for (std::size_t i = 0; i < num_rows; ++i)
  {
    const std::byte* record = staged.data() + i * record_size;
    std::memcpy(row_x.data() + i * xdim, record + x_offset,
                xdim * sizeof(T));
    std::memcpy(&row_ids[i], record + id_offset, sizeof(std::int64_t));
  }
  std::vector<AnyField> row_fields;
  row_fields.reserve(_fields.size());
  for (std::size_t h = 0; h < _fields.size(); ++h)
  {
    std::visit(
      [&]<class U>(const Field<U>& f)
      {
        Field<U> g(f.name, f.value_shape(), num_rows);
        for (std::size_t i = 0; i < num_rows; ++i)
        {
          std::memcpy(g.data(i).data(),
                      staged.data() + i * record_size + field_offsets[h],
                      field_bytes[h]);
        }
        row_fields.push_back(std::move(g));
      },
      _fields[h]);
  }
  std::vector<AnyValues> row_values;
  row_values.reserve(row_fields.size());
  for (const AnyField& f : row_fields)
  {
    row_values.push_back(std::visit(
      []<class U>(const Field<U>& g) -> AnyValues { return g.data(); }, f));
  }
  const NewRows rows{.cells = staged_cells,
                     .x = row_x,
                     .x_stride = xdim,
                     .global_ids = row_ids,
                     .fields = row_values};

  // Free the records before the sort allocates the particles' storage
  std::vector<std::byte>().swap(staged);
  std::vector<std::byte>().swap(outgoing);
  timer_handover.stop();
  timer_handover.flush();

  // Search globally for the particles whose walk failed, unless there are
  // none. The search takes particle indices, which the sort adding the
  // received particles changes: it gathers this process's failed
  // particles in the cell `parked`, past the owned cells, from which the
  // search moves every one.
  const std::int32_t num_lost
    = static_cast<std::int32_t>(lost.size()) + num_staged_lost;
  if (num_lost_global == 0)
    sort_by_cell(num_owned_cells, rows);
  else if (num_sent == 0 and num_rows == 0)
    relocate_bbox(mesh, lost);
  else
  {
    for (const std::int32_t p : lost)
      _particle_to_cell[p] = parked;
    sort_by_cell(num_owned_cells + 1, rows);
    std::vector<std::int32_t> pidxs_parked(_cell_offsets[parked + 1]
                                           - _cell_offsets[parked]);
    std::iota(pidxs_parked.begin(), pidxs_parked.end(),
              _cell_offsets[parked]);
    relocate_bbox(mesh, pidxs_parked);
  }

  return num_lost;
}
//------------------------------------------------------------------------
template <std::floating_point T>
typename Particles<T>::PointOwnership
Particles<T>::determine_point_ownership(
  const dolfinx::mesh::Mesh<T>& mesh,
  std::span<const std::int32_t> pidxs,
  T padding)
{
  using namespace dolfinx;
  using namespace dolfinx::geometry;

  dolfinx::common::Timer timer("leopart::Particles::determine_point_ownership");
  
  MPI_Comm comm = mesh.comm();

  dolfinx::common::Timer timer1("leopart::Particles::determine_point_ownership global collisions");
  // Create a global bounding-box tree to find candidate processes with
  // cells that could collide with the points
  const int tdim = mesh.topology()->dim();
  auto cell_map = mesh.topology()->index_map(tdim);
  const std::int32_t num_cells = cell_map->size_local();
  // NOTE: Should we send the cells in as input?
  std::vector<std::int32_t> cells(num_cells, 0);
  std::iota(cells.begin(), cells.end(), 0);
  BoundingBoxTree<T> bb(
    mesh, tdim, padding, std::span<const std::int32_t>(cells));
  BoundingBoxTree<T> global_bbtree = bb.create_global_tree(comm);

  // Get positions of required pidxs, padded to 3 components
  const std::vector<T> points = positions_padded(pidxs);

  // Compute collisions:
  // For each point in `x` get the processes it should be sent to
  graph::AdjacencyList collisions = compute_collisions(global_bbtree, std::span<const T>(points));

  // Get unique list of outgoing ranks
  std::vector<std::int32_t> out_ranks = collisions.array();
  std::sort(out_ranks.begin(), out_ranks.end());
  out_ranks.erase(std::unique(out_ranks.begin(), out_ranks.end()),
                  out_ranks.end());

  // Compute incoming edges (source processes)
  std::vector in_ranks = dolfinx::MPI::compute_graph_edges_nbx(comm, out_ranks);
  std::sort(in_ranks.begin(), in_ranks.end());

  // Create neighborhood communicator in forward direction
  MPI_Comm forward_comm;
  MPI_Dist_graph_create_adjacent(
      comm, in_ranks.size(), in_ranks.data(), MPI_UNWEIGHTED, out_ranks.size(),
      out_ranks.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &forward_comm);

  // Compute map from global mpi rank to neighbor rank, "collisions" uses
  // global rank
  std::map<std::int32_t, std::int32_t> rank_to_neighbor;
  for (std::size_t i = 0; i < out_ranks.size(); i++)
    rank_to_neighbor[out_ranks[i]] = i;

  timer1.stop();
  timer1.flush();
  // -----------------------------------------------------------------------
  // Send geometry to global process colliding ranks
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer2("leopart::Particles::determine_point_ownership Send geometry to global process colliding ranks");

  struct forward_comm_result
  {
    const std::size_t value_size;
    const std::vector<T> received_data;
    std::vector<std::int32_t> recv_sizes;
    std::vector<std::int32_t> recv_offsets;
    std::vector<std::int32_t> send_sizes;
    std::vector<std::int32_t> send_offsets;
    const std::vector<std::int32_t> unpack_map;
    std::vector<std::int32_t> counter;
  };

  auto send_data_foward = [&forward_comm, &out_ranks, &rank_to_neighbor,
                           &in_ranks, &collisions]
                          (const std::vector<T>& data,
                           const std::size_t value_size)
                          -> forward_comm_result
  {
    // Count the number of data to send per neighbor process
    std::vector<std::int32_t> send_sizes(out_ranks.size());
    for (std::size_t i = 0; i < data.size() / value_size; ++i)
      for (const auto& p : collisions.links(i))
        send_sizes[rank_to_neighbor[p]] += value_size;

    // Compute receive sizes
    std::vector<std::int32_t> recv_sizes(in_ranks.size());
    send_sizes.reserve(1);
    recv_sizes.reserve(1);
    MPI_Request sizes_request;
    MPI_Ineighbor_alltoall(send_sizes.data(), 1, MPI_INT, recv_sizes.data(), 1,
                           MPI_INT, forward_comm, &sizes_request);

    // Compute sending offsets
    std::vector<std::int32_t> send_offsets(send_sizes.size() + 1, 0);
    std::partial_sum(send_sizes.begin(), send_sizes.end(),
                    std::next(send_offsets.begin(), 1));

    // Pack data to send and store unpack map
    std::vector<T> send_data(send_offsets.back());
    std::vector<std::int32_t> counter(send_sizes.size(), 0);
    // unpack map: [index in adj list][pos in x]
    std::vector<std::int32_t> unpack_map(send_offsets.back() / value_size);
    for (std::size_t i = 0; i < data.size() / value_size; ++i)
    {
      for (const auto& p : collisions.links(i))
      {
        const int neighbor = rank_to_neighbor[p];
        const int pos = send_offsets[neighbor] + counter[neighbor];
        std::copy_n(std::next(data.begin(), i * value_size), value_size,
                    std::next(send_data.begin(), pos));
        unpack_map[pos / value_size] = i;
        counter[neighbor] += value_size;
      }
    }

    MPI_Wait(&sizes_request, MPI_STATUS_IGNORE);
    std::vector<std::int32_t> recv_offsets(in_ranks.size() + 1, 0);
    std::partial_sum(recv_sizes.begin(), recv_sizes.end(),
                    std::next(recv_offsets.begin(), 1));

    std::vector<T> received_data((std::size_t)recv_offsets.back());
    MPI_Neighbor_alltoallv(
        send_data.data(), send_sizes.data(), send_offsets.data(),
        dolfinx::MPI::mpi_t<T>, received_data.data(), recv_sizes.data(),
        recv_offsets.data(), dolfinx::MPI::mpi_t<T>, forward_comm);

    return {
      .value_size=value_size,
      .received_data=std::move(received_data),
      .recv_sizes=std::move(recv_sizes),
      .recv_offsets=std::move(recv_offsets),
      .send_sizes=std::move(send_sizes),
      .send_offsets=std::move(send_offsets),
      .unpack_map=std::move(unpack_map),
      .counter=std::move(counter)};
  };

  forward_comm_result res_x = send_data_foward(points, 3);

  // Send a field's values of the particles pidxs along the same routes
  // as their points, returning the received values as a field with one
  // entry per received point
  auto send_like_points
    = [&]<class U>(const Field<U>& f) -> Field<U>
  {
    const std::int32_t vs = static_cast<std::int32_t>(f.value_size());
    auto scale = [vs](const std::vector<std::int32_t>& v)
    {
      std::vector<std::int32_t> w(v.size());
      std::ranges::transform(v, w.begin(),
                             [vs](std::int32_t e) { return e / 3 * vs; });
      return w;
    };
    const std::vector<std::int32_t> send_sizes = scale(res_x.send_sizes);
    const std::vector<std::int32_t> send_offsets = scale(res_x.send_offsets);
    const std::vector<std::int32_t> recv_sizes = scale(res_x.recv_sizes);
    const std::vector<std::int32_t> recv_offsets = scale(res_x.recv_offsets);

    // Entry j of the send buffer is input point unpack_map[j]
    std::vector<U> send(res_x.unpack_map.size() * vs);
    for (std::size_t j = 0; j < res_x.unpack_map.size(); ++j)
      std::ranges::copy(f.data(pidxs[res_x.unpack_map[j]]),
                        send.begin() + j * vs);

    Field<U> received(f.name, f.value_shape(), res_x.recv_offsets.back() / 3);
    MPI_Neighbor_alltoallv(
      send.data(), send_sizes.data(), send_offsets.data(),
      dolfinx::MPI::mpi_t<U>, received.data().data(), recv_sizes.data(),
      recv_offsets.data(), dolfinx::MPI::mpi_t<U>, forward_comm);
    return received;
  };

  Field<std::int64_t> received_ids = send_like_points(_global_ids);

  // Indexed by field handle
  std::vector<AnyField> received_fields;
  received_fields.reserve(_fields.size());
  for (const AnyField& f : _fields)
  {
    received_fields.push_back(std::visit(
      [&](const auto& g) -> AnyField { return send_like_points(g); }, f));
  }

  timer2.stop();
  timer2.flush();
  // -----------------------------------------------------------------------
  // Compute closest entities on the owning ranks
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer3("leopart::Particles::determine_point_ownership Compute closest entities on owning ranks");

  // Get mesh geometry for closest entity
  const mesh::Geometry<T>& geometry = mesh.geometry();
  if (geometry.cmaps().size() > 1)
    throw std::runtime_error("Mixed topology not supported");
  std::span<const T> geom_dofs = geometry.x();
  auto x_dofmap = geometry.dofmaps().front();

  // Compute candidate cells for collisions (and extrapolation)
  const graph::AdjacencyList<std::int32_t> candidate_collisions
      = compute_collisions(bb, std::span<const T>(res_x.received_data.data(),
                                                  res_x.received_data.size()));

  // Squared distance within which a point collides with a cell. The
  // same as in dolfinx::geometry::compute_colliding_cells, which serial
  // relocation uses, so that a particle near a facet is given the same
  // cell whatever the number of processes. It does not depend on T:
  // 10 * epsilon, as DOLFINx uses here, would accept a float point up to
  // 1e-3 from a cell.
  constexpr T collision_tol2 = 1e-12;

  // Each process checks which local cell is closest and computes the squared
  // distance to the cell
  const int rank = dolfinx::MPI::rank(comm);
  std::vector<std::int32_t> cell_indicator(res_x.received_data.size() / 3);
  std::vector<std::int32_t> closest_cells(res_x.received_data.size() / 3);
  for (std::size_t p = 0; p < res_x.received_data.size(); p += 3)
  {
    std::array<T, 3> point;
    std::copy_n(std::next(res_x.received_data.begin(), p), 3, point.begin());
    // Find first collding cell among the cells with colliding bounding boxes
    const int colliding_cell = geometry::compute_first_colliding_cell(
        mesh, candidate_collisions.links(p / 3), point, collision_tol2);
    // If a collding cell is found, store the rank of the current process
    // which will be sent back to the owner of the point
    cell_indicator[p / 3] = (colliding_cell >= 0) ? rank : -1;
    // Store the cell index for lookup once the owning processes has determined
    // the ownership of the point
    closest_cells[p / 3] = colliding_cell;
  }

  timer3.stop();
  timer3.flush();
  // -----------------------------------------------------------------------
  // Communicate reverse the squared differences
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer4("leopart::Particles::determine_point_ownership Communicate reverse the squared differences");

  // Create neighborhood communicator in the reverse direction: send
  // back col to requesting processes
  MPI_Comm reverse_comm;
  MPI_Dist_graph_create_adjacent(
      comm, out_ranks.size(), out_ranks.data(), MPI_UNWEIGHTED, in_ranks.size(),
      in_ranks.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, false, &reverse_comm);

  // Reuse sizes and offsets from first communication set
  // but divide by three
  {
    auto rescale = [](auto& x)
    {
      std::transform(x.cbegin(), x.cend(), x.begin(),
                     [](auto e) { return (e / 3); });
    };
    rescale(res_x.recv_sizes);
    rescale(res_x.recv_offsets);
    rescale(res_x.send_sizes);
    rescale(res_x.send_offsets);

    // The communication is reversed, so swap recv to send offsets
    std::swap(res_x.recv_sizes, res_x.send_sizes);
    std::swap(res_x.recv_offsets, res_x.send_offsets);
  }

  std::vector<std::int32_t> recv_ranks(res_x.recv_offsets.back());
  MPI_Neighbor_alltoallv(cell_indicator.data(), res_x.send_sizes.data(),
                         res_x.send_offsets.data(), MPI_INT32_T, recv_ranks.data(),
                         res_x.recv_sizes.data(), res_x.recv_offsets.data(), MPI_INT32_T,
                         reverse_comm);

  timer4.stop();
  timer4.flush();
  // -----------------------------------------------------------------------
  // For each point find the owning process which minimises the square
  // distance to a cell
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer5("leopart::Particles::determine_point_ownership Find owning process minimise square dist");

  std::vector<std::int32_t> point_owners(points.size() / 3, -1);
  for (std::size_t i = 0; i < res_x.unpack_map.size(); i++)
  {
    const std::int32_t pos = res_x.unpack_map[i];
    // Only insert new owner if no owner has previously been found
    if (recv_ranks[i] >= 0 && point_owners[pos] == -1)
      point_owners[pos] = recv_ranks[i];
  }

  // Create extrapolation marker for those points already sent to other
  // process
  std::vector<std::uint8_t> send_extrapolate(res_x.recv_offsets.back());
  for (std::int32_t i = 0; i < res_x.recv_offsets.back(); i++)
  {
    const std::int32_t pos = res_x.unpack_map[i];
    send_extrapolate[i] = point_owners[pos] == -1;
  }

  timer5.stop();
  timer5.flush();
  // -----------------------------------------------------------------------
  // Communicate forward the destination ranks for each point
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer6("leopart::Particles::determine_point_ownership Communicate forward destination ranks");

  // Swap communication direction, to send extrapolation marker to other
  // processes
  std::swap(res_x.send_sizes, res_x.recv_sizes);
  std::swap(res_x.send_offsets, res_x.recv_offsets);
  std::vector<std::uint8_t> dest_extrapolate(res_x.recv_offsets.back());
  MPI_Neighbor_alltoallv(send_extrapolate.data(), res_x.send_sizes.data(),
                         res_x.send_offsets.data(), MPI_UINT8_T,
                         dest_extrapolate.data(), res_x.recv_sizes.data(),
                         res_x.recv_offsets.data(), MPI_UINT8_T, forward_comm);
  
  std::vector<T> squared_distances(res_x.received_data.size() / 3, -1);

  for (std::size_t i = 0; i < dest_extrapolate.size(); i++)
  {
    if (dest_extrapolate[i] == 1)
    {
      assert(closest_cells[i] == -1);
      std::array<T, 3> point;
      std::copy_n(std::next(res_x.received_data.begin(), 3 * i), 3, point.begin());

      // Find shortest distance among cells with colldiing bounding box
      T shortest_distance = std::numeric_limits<T>::max();
      std::int32_t closest_cell = -1;
      for (auto cell : candidate_collisions.links(i))
      {
        auto dofs = md::submdspan(x_dofmap, cell, md::full_extent);
        std::vector<T> nodes(3 * dofs.size());
        for (std::size_t j = 0; j < dofs.size(); ++j)
        {
          const std::size_t pos = 3 * dofs[j];
          for (std::size_t k = 0; k < 3; ++k)
            nodes[3 * j + k] = geom_dofs[pos + k];
        }
        const std::array<T, 3> d = compute_distance_gjk<T>(
            std::span<const T>(point.data(), point.size()),
            std::span<const T>(nodes));
        if (T current_distance = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            current_distance < shortest_distance)
        {
          shortest_distance = current_distance;
          closest_cell = cell;
        }
      }
      closest_cells[i] = closest_cell;
      squared_distances[i] = shortest_distance;
    }
  }

  std::swap(res_x.recv_sizes, res_x.send_sizes);
  std::swap(res_x.recv_offsets, res_x.send_offsets);

  // Get distances from closest entity of points that were on the other process
  std::vector<T> recv_distances(res_x.recv_offsets.back());
  MPI_Neighbor_alltoallv(
      squared_distances.data(), res_x.send_sizes.data(), res_x.send_offsets.data(),
      dolfinx::MPI::mpi_t<T>, recv_distances.data(), res_x.recv_sizes.data(),
      res_x.recv_offsets.data(), dolfinx::MPI::mpi_t<T>, reverse_comm);

  // Update point ownership with extrapolation information
  std::vector<T> closest_distance(res_x.unpack_map.size(),
                                  std::numeric_limits<T>::max());
  for (std::size_t i = 0; i < out_ranks.size(); i++)
  {
    for (std::int32_t j = res_x.recv_offsets[i]; j < res_x.recv_offsets[i + 1]; j++)
    {
      const std::int32_t pos = res_x.unpack_map[j];
      auto current_dist = recv_distances[j];
      // Update if closer than previous guess and was found
      if (auto d = closest_distance[pos];
          (current_dist > 0) and (current_dist < d))
      {
        point_owners[pos] = out_ranks[i];
        closest_distance[pos] = current_dist;
      }
    }
  }

  // Communication is reversed again to send dest ranks to all processes
  std::swap(res_x.send_sizes, res_x.recv_sizes);
  std::swap(res_x.send_offsets, res_x.recv_offsets);

  // Pack ownership data
  std::vector<std::int32_t> send_owners(res_x.send_offsets.back());
  std::fill(res_x.counter.begin(), res_x.counter.end(), 0);
  for (std::size_t i = 0; i < points.size() / 3; ++i)
  {
    for (auto p : collisions.links(i))
    {
      int neighbor = rank_to_neighbor[p];
      send_owners[res_x.send_offsets[neighbor] + res_x.counter[neighbor]++]
          = point_owners[i];
    }
  }

  // Send ownership info
  std::vector<std::int32_t> dest_ranks(res_x.recv_offsets.back());
  MPI_Neighbor_alltoallv(
      send_owners.data(), res_x.send_sizes.data(), res_x.send_offsets.data(),
      dolfinx::MPI::mpi_t<std::int32_t>, dest_ranks.data(),
      res_x.recv_sizes.data(), res_x.recv_offsets.data(),
      dolfinx::MPI::mpi_t<std::int32_t>, forward_comm);

  timer6.stop();
  timer6.flush();
  // -----------------------------------------------------------------------
  // On the destination ranks select the appropriate data and return
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer7("leopart::Particles::determine_point_ownership On the destination ranks select the appropriate data and return");

  // Unpack dest ranks if point owner is this rank
  std::vector<std::int32_t> owned_recv_ranks;
  owned_recv_ranks.reserve(res_x.recv_offsets.back());
  std::vector<T> owned_recv_points;
  std::vector<std::int32_t> owned_recv_cells;

  // Received entries whose point this rank owns, in increasing order
  std::vector<std::int32_t> owned_recv_entries;

  for (std::size_t i = 0; i < in_ranks.size(); i++)
  {
    for (std::int32_t j = res_x.recv_offsets[i]; j < res_x.recv_offsets[i + 1]; j++)
    {
      if (rank == dest_ranks[j])
      {
        owned_recv_ranks.push_back(in_ranks[i]);
        owned_recv_points.insert(
            owned_recv_points.end(), std::next(res_x.received_data.cbegin(), 3 * j),
            std::next(res_x.received_data.cbegin(), 3 * (j + 1)));
        owned_recv_cells.push_back(closest_cells[j]);
        owned_recv_entries.push_back(j);
      }
    }
  }

  // Keep the data of the owned entries, in the same order
  received_ids.gather(owned_recv_entries);
  for (AnyField& f : received_fields)
    std::visit([&](auto& g) { g.gather(owned_recv_entries); }, f);

  MPI_Comm_free(&forward_comm);
  MPI_Comm_free(&reverse_comm);

  timer7.stop();
  timer7.flush();
  return {.src_owner = std::move(point_owners),
          .dest_owner = std::move(owned_recv_ranks),
          .dest_points = std::move(owned_recv_points),
          .dest_cells = std::move(owned_recv_cells),
          .dest_fields = std::move(received_fields),
          .dest_global_ids = std::move(received_ids)};
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::generate_minimum_particles_per_cell(
  const dolfinx::mesh::Mesh<T>& mesh,
  const std::size_t np_per_cell)
{
  const std::int32_t num_cells = mesh.topology()->index_map(
    mesh.topology()->dim())->size_local();

  std::vector<std::int32_t> cells_to_populate;
  std::vector<std::int32_t> np_per_cell_vec;
  for (std::int32_t c = 0; c < num_cells; ++c)
  {
    const std::size_t np_cell = (c < this->num_cells())
      ? _cell_offsets[c + 1] - _cell_offsets[c] : 0;
    if (np_cell >= np_per_cell)
      continue;

    cells_to_populate.push_back(c);
    np_per_cell_vec.push_back(
      static_cast<std::int32_t>(np_per_cell - np_cell));
  }

  const auto [xp_new, p2cell_new] = leopart::generation::mesh_fill(
    mesh, np_per_cell_vec, cells_to_populate);

  // Generated points have gdim components, whereas the particles may
  // store a different number (e.g. 2D positions padded to 3 components),
  // which Field::gather truncates or pads with zeros
  std::vector<std::int64_t> ids(p2cell_new.size());
  assign_new_global_ids(ids);
  sort_by_cell(num_cells, {.cells = p2cell_new,
                           .x = xp_new,
                           .x_stride = static_cast<std::size_t>(
                             mesh.geometry().dim()),
                           .global_ids = ids,
                           .fields = {}});
}
//------------------------------------------------------------------------
template class leopart::Particles<float>;
template class leopart::Particles<double>;
//------------------------------------------------------------------------
