// Copyright (c) 2020-2023 Chris Richardson, Jakob Maljaars and Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <dolfinx.h>
#include <iterator>
#include <limits>
#include <numeric>
#include <ranges>
#include <spdlog/spdlog.h>

#include "generation.h"
#include "Particles.h"
#include "periodic.h"
#include "search.h"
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

/// Add \p dx to the leading values of a particle's entry of a field
template <typename T>
void translate(std::span<T> values, std::span<const T> dx)
{
  for (std::size_t j = 0; j < dx.size(); ++j)
    values[j] += dx[j];
}

/// As translate, for a field's values packed in a record, unaligned, at
/// \p values
template <typename T>
void translate_packed(std::byte* values, std::span<const T> dx)
{
  for (std::size_t j = 0; j < dx.size(); ++j)
  {
    T v;
    std::memcpy(&v, values + j * sizeof(T), sizeof(T));
    v += dx[j];
    std::memcpy(values + j * sizeof(T), &v, sizeof(T));
  }
}

/// Stops particles that no process found in the mesh in the cells their
/// walks left it from (see Particles::relocate)
template <std::floating_point T>
class Stopper
{
public:
  /// @param mesh A mesh walk::ReferenceContainment supports, unless
  /// \p stop_cells is empty
  /// @param x The particles' positions
  /// @param stop_cells Empty, or for each particle being relocated the
  /// cell to stop it in, or INVALID_CELL for none
  Stopper(const dolfinx::mesh::Mesh<T>& mesh, Field<T>& x,
          std::span<const std::int32_t> stop_cells)
      : _x(x), _gdim(mesh.geometry().dim()), _stop_cells(stop_cells)
  {
    if (!stop_cells.empty())
      _containment.emplace(mesh);
  }

  /// Move particle \p p, the i-th being relocated, into its stop cell
  /// @return The cell, or INVALID_CELL if it has none, or cannot be
  /// moved into it
  std::int32_t stop(std::size_t i, std::int32_t p)
  {
    if (_stop_cells.empty() or _stop_cells[i] == INVALID_CELL)
      return INVALID_CELL;
    std::span<T> xp = _x.data(p);
    const std::size_t ncopy = std::min(xp.size(), _gdim);
    std::array<T, 3> x{};
    std::copy_n(xp.begin(), ncopy, x.begin());
    if (!_containment->move_into(std::span<T>(x.data(), _gdim),
                                 _stop_cells[i]))
      return INVALID_CELL;
    std::copy_n(x.begin(), ncopy, xp.begin());
    return _stop_cells[i];
  }

private:
  Field<T>& _x;
  std::size_t _gdim;
  std::span<const std::int32_t> _stop_cells;
  std::optional<walk::ReferenceContainment<T>> _containment;
};

/// Particles unpacked from records (see RecordLayout::unpack), as the
/// arrays of Particles::NewRows
template <std::floating_point T>
struct UnpackedRecords
{
  /// Positions, all of their components
  std::vector<T> x;

  /// Global IDs
  std::vector<std::int64_t> global_ids;

  /// The fields' values, indexed by handle, and views of them
  std::vector<AnyField> fields;
  std::vector<AnyValues> values;
};

/// Layout of the record in which a particle is sent to another process:
/// a header, then the particle's position (all of its components),
/// global ID and the values of each field, in order of handle. Values
/// are copied with std::memcpy, so need no alignment.
template <std::floating_point T>
class RecordLayout
{
public:
  /// @param header_size Bytes before the position
  /// @param xdim Number of components of a position
  /// @param fields The particles' fields, indexed by handle
  RecordLayout(std::size_t header_size, std::size_t xdim,
               const std::deque<AnyField>& fields)
      : _xdim(xdim), _x_offset(header_size),
        _id_offset(header_size + xdim * sizeof(T)),
        _size(_id_offset + sizeof(std::int64_t))
  {
    for (const AnyField& f : fields)
    {
      _field_offsets.push_back(_size);
      _field_bytes.push_back(std::visit(
        []<class U>(const Field<U>& g) { return g.value_size() * sizeof(U); },
        f));
      _size += _field_bytes.back();
    }
  }

  /// Bytes in a record
  std::size_t size() const { return _size; }

  /// Offset of the position, the first value after the header
  std::size_t x_offset() const { return _x_offset; }

  /// Offset of the values of the field with handle \p h
  std::size_t field_offset(std::int32_t h) const { return _field_offsets[h]; }

  /// Write particle \p p's position, global ID and field values into
  /// \p record, after its header
  void write(std::byte* record, const Field<T>& x,
             const Field<std::int64_t>& global_ids,
             const std::deque<AnyField>& fields, std::int32_t p) const
  {
    std::memcpy(record + _x_offset, x.data(p).data(), _xdim * sizeof(T));
    std::memcpy(record + _id_offset, global_ids.data(p).data(),
                sizeof(std::int64_t));
    for (std::size_t h = 0; h < fields.size(); ++h)
    {
      std::visit(
        [&](const auto& f)
        {
          std::memcpy(record + _field_offsets[h], f.data(p).data(),
                      _field_bytes[h]);
        },
        fields[h]);
    }
  }

  /// Unpack the particles of contiguous records
  /// @param fields The particles' fields, whose names, shapes and value
  /// types the unpacked fields take
  UnpackedRecords<T> unpack(std::span<const std::byte> records,
                            const std::deque<AnyField>& fields) const
  {
    const std::size_t n = records.size() / _size;
    UnpackedRecords<T> rows;
    rows.x.resize(n * _xdim);
    rows.global_ids.resize(n);
    for (std::size_t i = 0; i < n; ++i)
    {
      const std::byte* record = records.data() + i * _size;
      std::memcpy(rows.x.data() + i * _xdim, record + _x_offset,
                  _xdim * sizeof(T));
      std::memcpy(&rows.global_ids[i], record + _id_offset,
                  sizeof(std::int64_t));
    }
    rows.fields.reserve(fields.size());
    for (std::size_t h = 0; h < fields.size(); ++h)
    {
      std::visit(
        [&]<class U>(const Field<U>& f)
        {
          Field<U> g(f.name, f.value_shape(), n);
          for (std::size_t i = 0; i < n; ++i)
          {
            std::memcpy(g.data(i).data(),
                        records.data() + i * _size + _field_offsets[h],
                        _field_bytes[h]);
          }
          rows.fields.push_back(std::move(g));
        },
        fields[h]);
    }
    rows.values.reserve(rows.fields.size());
    for (const AnyField& f : rows.fields)
    {
      rows.values.push_back(std::visit(
        []<class U>(const Field<U>& g) -> AnyValues { return g.data(); }, f));
    }
    return rows;
  }

private:
  std::size_t _xdim;
  std::size_t _x_offset;
  std::size_t _id_offset;
  std::size_t _size;
  std::vector<std::size_t> _field_offsets;
  std::vector<std::size_t> _field_bytes;
};

/// Send records over a neighbourhood communicator, each to one
/// destination, and receive those sent to this process: a count per
/// destination, then the records, each one element of an MPI type.
/// @param records Contiguous records of record_size bytes
/// @param dest Index among the destinations of \p comm of each record's
/// destination
/// @return The records received, in order of source, and from each
/// source in the order it sent them
std::vector<std::byte> exchange_records(MPI_Comm comm,
                                        std::span<const std::byte> records,
                                        std::span<const int> dest,
                                        std::size_t record_size)
{
  int num_src = 0, num_dest = 0, weighted = 0;
  MPI_Dist_graph_neighbors_count(comm, &num_src, &num_dest, &weighted);

  std::vector<int> send_counts(num_dest, 0);
  for (const int d : dest)
    ++send_counts[d];
  std::vector<int> send_displs(num_dest + 1, 0);
  std::partial_sum(send_counts.begin(), send_counts.end(),
                   send_displs.begin() + 1);
  std::vector<std::byte> send(records.size());
  {
    std::vector<int> next(send_displs.begin(), send_displs.end() - 1);
    for (std::size_t i = 0; i < dest.size(); ++i)
    {
      std::memcpy(send.data() + next[dest[i]]++ * record_size,
                  records.data() + i * record_size, record_size);
    }
  }

  std::vector<int> recv_counts(num_src);
  send_counts.reserve(1);
  recv_counts.reserve(1);
  MPI_Neighbor_alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                        MPI_INT, comm);
  std::vector<int> recv_displs(num_src + 1, 0);
  std::partial_sum(recv_counts.begin(), recv_counts.end(),
                   recv_displs.begin() + 1);
  std::vector<std::byte> received(recv_displs.back() * record_size);

  MPI_Datatype record_type;
  MPI_Type_contiguous(static_cast<int>(record_size), MPI_BYTE, &record_type);
  MPI_Type_commit(&record_type);
  MPI_Neighbor_alltoallv(send.data(), send_counts.data(), send_displs.data(),
                         record_type, received.data(), recv_counts.data(),
                         recv_displs.data(), record_type, comm);
  MPI_Type_free(&record_type);
  return received;
}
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
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  std::span<const std::int32_t> pidxs)
{
  relocate_bbox_on_proc_or_stop(mesh, tree, pidxs, {});
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox_on_proc_or_stop(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  std::span<const std::int32_t> pidxs,
  std::span<const std::int32_t> stop_cells)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate_bbox_on_proc");
  check_indices(pidxs);

  const std::int32_t total_cells
    = mesh.topology()->index_map(mesh.topology()->dim())->size_local();
  // Get positions of required pidxs, padded to 3 components
  const std::vector<T> xp = positions_padded(pidxs);

  // Assign each particle the first candidate cell containing it.
  // Particles outside the mesh stop in their stop cell, or are dropped
  // by the sort.
  dolfinx::common::Timer timer1("leopart::Particles::relocate_bbox_on_proc collisions");
  const std::vector<std::int32_t> found
    = walk::locate_in_tree(mesh, tree, std::span<const T>(xp));
  Stopper<T> stopper(mesh, _x, stop_cells);
  for (std::size_t l = 0; l < pidxs.size(); ++l)
  {
    _particle_to_cell[pidxs[l]]
      = walk::exists(found[l]) ? found[l] : stopper.stop(l, pidxs[l]);
  }
  timer1.stop();
  timer1.flush();

  sort_by_cell(total_cells);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
{
  std::vector<std::int32_t> pidxs(num_particles());
  std::iota(pidxs.begin(), pidxs.end(), 0);
  relocate_bbox(mesh, tree, global_tree, pidxs);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  std::span<const std::int32_t> pidxs)
{
  relocate_bbox_or_stop(mesh, tree, global_tree, pidxs, {});
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_bbox_or_stop(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  std::span<const std::int32_t> pidxs,
  std::span<const std::int32_t> stop_cells)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate_bbox");
  check_indices(pidxs);
  check_comm(mesh.comm());

  if (dolfinx::MPI::size(mesh.comm()) == 1)
  {
    relocate_bbox_on_proc_or_stop(mesh, tree, pidxs, stop_cells);
    return;
  }
  const int rank = dolfinx::MPI::rank(mesh.comm());
  const std::int32_t total_cells
    = mesh.topology()->index_map(mesh.topology()->dim())->size_local();

  const walk::ProcessCells own = find_owners(mesh, tree, global_tree, pidxs);

  // Particles this process owns are assigned their cell. Those another
  // process owns are sent to it, as records whose header is the cell,
  // and are dropped by the sort, with those outside the mesh that do not
  // stop in their stop cell.
  dolfinx::common::Timer timer_send(
    "leopart::Particles::relocate_bbox send particles");
  const RecordLayout<T> layout(sizeof(std::int32_t), _x.value_size(),
                               _fields);
  std::vector<std::byte> outgoing;
  std::vector<int> outgoing_dest;
  Stopper<T> stopper(mesh, _x, stop_cells);
  for (std::size_t i = 0; i < pidxs.size(); ++i)
  {
    const std::int32_t p = pidxs[i];
    const std::int32_t n = own.neighbour[i];
    const std::int32_t cell = static_cast<std::int32_t>(own.cell[i]);
    if (walk::exists(n) and _search_neighbours[n] == rank)
      _particle_to_cell[p] = cell;
    else if (walk::exists(n))
    {
      const std::size_t pos = outgoing.size();
      outgoing.resize(pos + layout.size());
      std::memcpy(outgoing.data() + pos, &cell, sizeof(std::int32_t));
      layout.write(outgoing.data() + pos, _x, _global_ids, _fields, p);
      outgoing_dest.push_back(n);
      _particle_to_cell[p] = INVALID_CELL;
    }
    else
      _particle_to_cell[p] = stopper.stop(i, p);
  }

  std::vector<std::byte> received = exchange_records(
    _search_comm->comm(), outgoing, outgoing_dest, layout.size());
  std::vector<std::byte>().swap(outgoing);
  const UnpackedRecords<T> rows = layout.unpack(received, _fields);
  std::vector<std::int32_t> row_cells(rows.global_ids.size());
  for (std::size_t i = 0; i < row_cells.size(); ++i)
  {
    std::memcpy(&row_cells[i], received.data() + i * layout.size(),
                sizeof(std::int32_t));
  }

  // Free the records before the sort allocates the particles' storage
  std::vector<std::byte>().swap(received);
  timer_send.stop();
  timer_send.flush();

  sort_by_cell(total_cells, {.cells = row_cells,
                             .x = rows.x,
                             .x_stride = _x.value_size(),
                             .global_ids = rows.global_ids,
                             .fields = rows.values});
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
{
  std::vector<std::int32_t> pidxs(num_particles());
  std::iota(pidxs.begin(), pidxs.end(), 0);
  return relocate_walk(mesh, tree, global_tree, nullptr, {}, pidxs, {});
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  std::span<const std::int32_t> pidxs,
  std::span<const std::int32_t> stop_facets)
{
  return relocate_walk(mesh, tree, global_tree, nullptr, {}, pidxs,
                       stop_facets);
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  const walk::PeriodicFacetPairing<T>& periodic,
  std::span<const std::int32_t> translated_fields)
{
  std::vector<std::int32_t> pidxs(num_particles());
  std::iota(pidxs.begin(), pidxs.end(), 0);
  return relocate_walk(mesh, tree, global_tree, &periodic, translated_fields,
                       pidxs, {});
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::int32_t Particles<T>::relocate(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  const walk::PeriodicFacetPairing<T>& periodic,
  std::span<const std::int32_t> translated_fields,
  std::span<const std::int32_t> pidxs,
  std::span<const std::int32_t> stop_facets)
{
  return relocate_walk(mesh, tree, global_tree, &periodic, translated_fields,
                       pidxs, stop_facets);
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
std::int32_t Particles<T>::relocate_walk(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  const walk::PeriodicFacetPairing<T>* periodic,
  std::span<const std::int32_t> translated_fields,
  std::span<const std::int32_t> pidxs,
  std::span<const std::int32_t> stop_facets)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate");
  check_indices(pidxs);
  check_comm(mesh.comm());

  // The same on every process, so all throw
  if (!walk::CellWalker<T>::supported(mesh))
    throw std::invalid_argument(
      "Particles::relocate walks between cells, which needs a mesh of one "
      "cell type with gdim equal to tdim (see walk::CellWalker::supported). "
      "With gdim above tdim, use relocate_bbox.");

  // A process may have no stop facets, so processes agree whether any
  // has, for all to throw
  if (!walk::ReferenceContainment<T>::can_move_into(
        mesh.topology()->cell_type()))
  {
    int stopping = !stop_facets.empty();
    MPI_Allreduce(MPI_IN_PLACE, &stopping, 1, MPI_INT, MPI_MAX, mesh.comm());
    if (stopping)
      throw std::invalid_argument(
        "Particles::relocate cannot stop particles in pyramids");
  }

  // Fields moved with the positions across periodic facets
  const std::size_t xdim = _x.value_size();
  std::vector<std::span<T>> moved;
  for (const std::int32_t h : translated_fields)
  {
    Field<T>& f = field<T>(h);
    if (f.value_size() != xdim)
      throw std::invalid_argument(
        "Translated field \"" + f.name + "\" must have the value size of "
        "the positions");
    moved.push_back(f.data());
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
  MPI_Comm comm = !parallel ? MPI_COMM_NULL
                  : periodic ? periodic->comm()
                             : handover_comm(cell_map);

  // Processes particles are handed over to (see handover_comm, and
  // PeriodicFacetPairing::destination_ranks). Sorted.
  std::span<const int> dest_ranks
    = periodic ? periodic->destination_ranks() : cell_map->src();

  // A particle handed over is one record, whose header is a Handover
  const std::size_t gdim = mesh.geometry().dim();
  const std::size_t ncopy = std::min(xdim, gdim);
  const RecordLayout<T> layout(sizeof(Handover), xdim, _fields);
  const std::size_t record_size = layout.size();
  const std::size_t x_offset = layout.x_offset();

  // Records to hand over, and the index in dest_ranks of each one's
  // destination
  std::vector<std::byte> outgoing;
  std::vector<int> outgoing_dest;

  // Queue a record for the process a walk that ended as w goes on on,
  // with `steps` cells left to visit, with its Handover written, and
  // return it for the caller to write the rest: the owner of the ghost
  // cell it ended in, or of the cell beyond the periodic facet it crossed
  auto queue = [&](const walk::Walk& w, std::int32_t steps)
  {
    Handover h{.cell = walk::NO_CELL, .steps = steps, .found = w.found};
    if (walk::exists(w.pair))
    {
      h.cell = periodic->global_cell(w.pair);
      outgoing_dest.push_back(periodic->destination_index(w.pair));
    }
    else
    {
      const std::int32_t g = w.cell - num_owned_cells;
      h.cell = ghosts[g];
      outgoing_dest.push_back(static_cast<int>(std::distance(
        dest_ranks.begin(), std::ranges::lower_bound(dest_ranks,
                                                     ghost_owners[g]))));
    }
    const std::size_t pos = outgoing.size();
    outgoing.resize(pos + record_size);
    std::memcpy(outgoing.data() + pos, &h, sizeof(Handover));
    return outgoing.data() + pos;
  };

  // Whether a walk that ended as w, with `steps` cells left to visit,
  // ends in a ghost cell, or crossed a periodic facet to a cell of
  // another process, from which that cell's owner can go on
  auto hand_over = [num_owned_cells](const walk::Walk& w, std::int32_t steps)
  {
    return walk::exists(w.pair)
             ? steps > 0
             : w.cell >= num_owned_cells and (w.found or steps > 0);
  };

  // The cell to stop a particle in if no process finds it in the mesh:
  // that of the facet a walk that ended as w left the mesh through, if
  // it is a stop facet, which has one cell. Otherwise INVALID_CELL.
  const bool stopping = !stop_facets.empty();
  const std::shared_ptr<const dolfinx::graph::AdjacencyList<std::int32_t>>
    f_to_c = mesh.topology()->connectivity(tdim - 1, tdim);
  auto stop_cell = [&](const walk::Walk& w) -> std::int32_t
  {
    return walk::exists(w.exit_facet)
               and std::ranges::binary_search(stop_facets, w.exit_facet)
             ? f_to_c->links(w.exit_facet).front()
             : INVALID_CELL;
  };

  // Particles whose walk failed are gathered past the owned cells for
  // the global search (see below), in the cell that tells the stop
  // cell of each: `parked` for none, and 1 + c past it for the cell c
  const std::int32_t parked = num_owned_cells;
  auto park = [parked](std::int32_t stop_cell)
  {
    return stop_cell == INVALID_CELL ? parked : parked + 1 + stop_cell;
  };
  auto unpark = [parked](std::int32_t cell)
  {
    return cell == parked ? INVALID_CELL : cell - parked - 1;
  };

  // Walk each particle to its new cell. Positions may store more
  // components than the mesh's gdim, e.g. 2D points padded to 3; a
  // particle with a non-zero extra component is outside a mesh of lower
  // dimension, and is left to relocate_bbox, which deletes it. Missing
  // components are zero.
  dolfinx::common::Timer timer_walk("leopart::Particles::relocate walk");
  std::span<T> x = _x.data();
  walk::CellWalker<T> walker(mesh, periodic);
  std::vector<std::int32_t> lost;
  std::vector<std::int32_t> lost_stop_cells;
  std::int32_t num_sent = 0;
  std::array<T, 3> xp{};

  // A walk crossing periodic facets translates the point xp, and adds
  // the translations to `shift`, zero before each walk. The fields in
  // `moved` are translated by dx, the stored components of `shift`,
  // rather than by the change of xp, whose rounding would make them
  // drift from the positions. The components of xp beyond those stored
  // are then cleared, which the next walk expects to be zero.
  std::array<T, 3> shift{};
  const std::span<const T> dx(shift.data(), ncopy);
  auto locate = [&walker, &xp, &shift, periodic, gdim](std::int32_t cell,
                                                       int max_steps)
  {
    return periodic ? walker.locate_periodic(std::span<T>(xp.data(), gdim),
                                             cell,
                                             std::span<T>(shift.data(), gdim),
                                             max_steps)
                    : walker.locate(std::span<const T>(xp.data(), gdim), cell,
                                    max_steps);
  };
  for (const std::int32_t p : pidxs)
  {
    std::span<T> xp_all = x.subspan(p * xdim, xdim);
    std::copy_n(xp_all.begin(), ncopy, xp.begin());
    const walk::Walk w
      = walk::in_gdim(std::span<const T>(xp_all), gdim)
          ? locate(_particle_to_cell[p], walk::max_walk_steps)
          : walk::Walk{};
    if (w.translated)
    {
      for (std::span<T> f : moved)
        translate(f.subspan(p * xdim, xdim), dx);
      std::copy_n(xp.begin(), ncopy, xp_all.begin());
      std::fill(xp.begin() + ncopy, xp.end(), T(0));
      shift.fill(T(0));
    }
    const std::int32_t steps = walk::max_walk_steps - w.steps;
    if (w.found and w.cell < num_owned_cells)
      _particle_to_cell[p] = w.cell;
    else if (hand_over(w, steps))
    {
      layout.write(queue(w, steps), _x, _global_ids, _fields, p);
      _particle_to_cell[p] = INVALID_CELL;
      ++num_sent;
    }
    else
    {
      lost.push_back(p);
      if (stopping)
        lost_stop_cells.push_back(stop_cell(w));
    }
  }
  timer_walk.stop();
  timer_walk.flush();

  // Hand particles over in rounds, until none is left to hand over.
  // Received particles that stay on this process are kept as records,
  // with their cell: an owned cell, or if their walk failed the cell
  // they are parked in (see `park`).
  // Each round's walks visit at least one cell, out of each particle's
  // budget, so there are at most walk::max_walk_steps rounds.
  dolfinx::common::Timer timer_handover(
    "leopart::Particles::relocate hand-over");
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

    // Send each record to its destination
    std::vector<std::byte> received
      = exchange_records(comm, outgoing, outgoing_dest, record_size);
    outgoing.clear();
    outgoing_dest.clear();

    // Settle each received particle in the cell it was found in, or walk
    // on from the cell it was handed over at
    for (std::size_t r = 0; r < received.size(); r += record_size)
    {
      std::byte* record = received.data() + r;
      Handover h;
      std::memcpy(&h, record, sizeof(Handover));
      const std::int64_t cell = h.cell - first_cell;
      walk::Walk w;
      if (!walk::exists(h.cell) or cell < 0 or cell >= num_owned_cells)
        w = {};
      else if (h.found)
        w = {.cell = static_cast<std::int32_t>(cell), .found = true};
      else
      {
        std::memcpy(xp.data(), record + x_offset, ncopy * sizeof(T));
        w = locate(static_cast<std::int32_t>(cell), h.steps);
      }
      if (w.translated)
      {
        for (const std::int32_t f : translated_fields)
          translate_packed(record + layout.field_offset(f), dx);
        std::memcpy(record + x_offset, xp.data(), ncopy * sizeof(T));
        std::fill(xp.begin() + ncopy, xp.end(), T(0));
        shift.fill(T(0));
      }

      const std::int32_t steps = h.steps - w.steps;
      if (w.found and w.cell < num_owned_cells)
        staged_cells.push_back(w.cell);
      else if (hand_over(w, steps))
      {
        std::memcpy(queue(w, steps) + x_offset, record + x_offset,
                    record_size - x_offset);
        continue;
      }
      else
      {
        staged_cells.push_back(park(stop_cell(w)));
        ++num_staged_lost;
      }
      staged.insert(staged.end(), record, record + record_size);
    }
  }

  // Unpack the received particles staying on this process into arrays
  const std::size_t num_rows = staged_cells.size();
  const UnpackedRecords<T> unpacked = layout.unpack(staged, _fields);
  const NewRows rows{.cells = staged_cells,
                     .x = unpacked.x,
                     .x_stride = xdim,
                     .global_ids = unpacked.global_ids,
                     .fields = unpacked.values};

  // Free the records before the sort allocates the particles' storage
  std::vector<std::byte>().swap(staged);
  std::vector<std::byte>().swap(outgoing);
  timer_handover.stop();
  timer_handover.flush();

  // Search globally for the particles whose walk failed, unless there are
  // none. The search takes particle indices, which the sort adding the
  // received particles changes: it gathers this process's failed
  // particles in the cells from `parked` on, past the owned cells, each
  // in the cell that tells its stop cell (see above), from which the
  // search moves or deletes every one.
  const std::int32_t num_lost
    = static_cast<std::int32_t>(lost.size()) + num_staged_lost;
  if (num_lost_global == 0)
    sort_by_cell(num_owned_cells, rows);
  else if (num_sent == 0 and num_rows == 0)
    relocate_bbox_or_stop(mesh, tree, global_tree, lost, lost_stop_cells);
  else
  {
    for (std::size_t i = 0; i < lost.size(); ++i)
    {
      _particle_to_cell[lost[i]]
        = stopping ? park(lost_stop_cells[i]) : parked;
    }
    sort_by_cell(num_owned_cells + 1, rows);
    std::vector<std::int32_t> pidxs_parked(num_particles()
                                           - _cell_offsets[parked]);
    std::iota(pidxs_parked.begin(), pidxs_parked.end(),
              _cell_offsets[parked]);
    std::vector<std::int32_t> stop_cells;
    if (stopping)
    {
      for (const std::int32_t p : pidxs_parked)
        stop_cells.push_back(unpark(_particle_to_cell[p]));
    }
    relocate_bbox_or_stop(mesh, tree, global_tree, pidxs_parked, stop_cells);
  }

  return num_lost;
}
//------------------------------------------------------------------------
template <std::floating_point T>
walk::ProcessCells Particles<T>::find_owners(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  std::span<const std::int32_t> pidxs)
{
  MPI_Comm comm = mesh.comm();
  if (mesh.geometry().cmaps().size() > 1)
    throw std::runtime_error("Mixed topology not supported");

  // -----------------------------------------------------------------------
  // The processes whose cells' padded bounding boxes contain each point
  // -----------------------------------------------------------------------
  dolfinx::common::Timer timer1(
    "leopart::Particles::relocate_bbox candidate processes");

  // Positions of the particles, padded to 3 components
  const std::vector<T> points = positions_padded(pidxs);

  // The candidate processes of each point, from the global tree, and all
  // of them, sorted
  const dolfinx::graph::AdjacencyList<std::int32_t> candidates
    = dolfinx::geometry::compute_collisions(global_tree,
                                            std::span<const T>(points));
  std::vector<int> out_ranks(candidates.array().begin(),
                             candidates.array().end());
  std::ranges::sort(out_ranks);
  {
    const auto [first, last] = std::ranges::unique(out_ranks);
    out_ranks.erase(first, last);
  }

  // Processes agree whether to keep the communicator: every process
  // must send to its neighbours only
  int keep = _search_comm.has_value()
             and std::ranges::includes(_search_neighbours, out_ranks);
  MPI_Allreduce(MPI_IN_PLACE, &keep, 1, MPI_INT, MPI_MIN, comm);
  if (!keep)
  {
    // Neighbours are the processes this one sends to, its neighbours so
    // far, so that the processes of earlier calls are not built for
    // again, and the processes with this one among either of theirs, so
    // that each is a neighbour of the other whatever neighbours each had
    dolfinx::common::Timer timer(
      "leopart::Particles::relocate_bbox neighbourhood");
    std::vector<int> dest_ranks;
    std::ranges::set_union(out_ranks, _search_neighbours,
                           std::back_inserter(dest_ranks));
    std::vector<int> in_ranks
      = dolfinx::MPI::compute_graph_edges_nbx(comm, dest_ranks);
    std::ranges::sort(in_ranks);
    std::vector<int> neighbours;
    std::ranges::set_union(dest_ranks, in_ranks,
                           std::back_inserter(neighbours));

    _search_comm.reset();
    MPI_Comm neighbourhood;
    MPI_Dist_graph_create_adjacent(
      comm, neighbours.size(), neighbours.data(), MPI_UNWEIGHTED,
      neighbours.size(), neighbours.data(), MPI_UNWEIGHTED, MPI_INFO_NULL,
      false, &neighbourhood);
    _search_comm.emplace(neighbourhood, false);
    _search_neighbours = std::move(neighbours);
    timer.stop();
    timer.flush();
  }
  timer1.stop();
  timer1.flush();

  // Locate the points on their candidate processes, which reply with
  // local cells
  return walk::locate_on_processes(
    mesh, tree, _search_comm->comm(), std::span<const int>(_search_neighbours),
    candidates, std::span<const T>(points), 0,
    "leopart::Particles::relocate_bbox");
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::relocate_refined(const dolfinx::mesh::Mesh<T>& mesh,
                                    std::span<const std::int32_t> parent_cell)
{
  dolfinx::common::Timer timer("leopart::Particles::relocate_refined");

  // Refinement numbers the cells it creates on process r after those
  // created on processes 0, ..., r - 1. Creating the mesh reorders the
  // cells, and keeps that number as each cell's original index.
  const std::int64_t num_created = parent_cell.size();
  std::int64_t first_created = 0;
  MPI_Exscan(&num_created, &first_created, 1,
             dolfinx::MPI::mpi_t<std::int64_t>, MPI_SUM, mesh.comm());
  if (dolfinx::MPI::rank(mesh.comm()) == 0)
    first_created = 0;

  const int tdim = mesh.topology()->dim();
  const std::int32_t num_cells1
    = mesh.topology()->index_map(tdim)->size_local();
  std::span<const std::int64_t> original
    = mesh.topology()->original_cell_index.front();

  // The children of each coarse cell the particles are indexed over, in
  // increasing order: those of cell c are
  // children[offsets[c]], ..., children[offsets[c + 1] - 1]
  const std::int32_t num_cells0 = num_cells();
  std::vector<std::int32_t> parent(num_cells1);
  std::vector<std::int32_t> offsets(num_cells0 + 1, 0);
  for (std::int32_t c = 0; c < num_cells1; ++c)
  {
    parent[c] = parent_cell[original[c] - first_created];
    if (parent[c] < num_cells0)
      ++offsets[parent[c] + 1];
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  std::vector<std::int32_t> children(offsets.back());
  {
    std::vector<std::int32_t> next(offsets.begin(), offsets.end() - 1);
    for (std::int32_t c = 0; c < num_cells1; ++c)
    {
      if (parent[c] < num_cells0)
        children[next[parent[c]]++] = c;
    }
  }

  // How far a particle is outside a cell, and the largest such distance
  // within which it is inside, as in relocate_bbox's test
  const std::size_t gdim = mesh.geometry().dim();
  const std::size_t xdim = _x.value_size();
  const std::size_t ncopy = std::min<std::size_t>(xdim, 3);
  std::span<const T> x_all = _x.data();
  const bool reference = walk::ReferenceContainment<T>::supported(mesh);
  std::optional<walk::ReferenceContainment<T>> containment;
  if (reference)
    containment.emplace(mesh);
  const double tol
    = reference ? walk::reference_tol : walk::gjk_tol * walk::gjk_tol;
  auto distance = [&](std::int32_t p, std::int32_t cell) -> double
  {
    std::array<T, 3> x{};
    std::copy_n(x_all.begin() + p * xdim, ncopy, x.begin());
    if (reference)
      return containment->distance_beyond(std::span<const T>(x.data(), gdim),
                                          cell);
    return dolfinx::geometry::squared_distance(
             mesh, tdim, std::span<const std::int32_t>(&cell, 1),
             std::span<const T>(x))
      .front();
  };

  // Test the particles of a cell against one child at a time, so that a
  // child's geometry is loaded once. A particle takes the first child
  // containing it, or else the one it is least far outside.
  std::vector<double> least;
  for (std::int32_t c = 0; c < num_cells0; ++c)
  {
    const std::int32_t p0 = _cell_offsets[c];
    const std::int32_t p1 = _cell_offsets[c + 1];
    if (p0 == p1)
      continue;
    std::span<const std::int32_t> kids(children.data() + offsets[c],
                                       offsets[c + 1] - offsets[c]);
    std::fill(_particle_to_cell.begin() + p0, _particle_to_cell.begin() + p1,
              kids.empty() ? INVALID_CELL : kids.front());
    least.assign(p1 - p0, std::numeric_limits<double>::infinity());
    for (const std::int32_t k : kids)
    {
      for (std::int32_t p = p0; p < p1; ++p)
      {
        double& d_least = least[p - p0];
        if (d_least <= tol)
          continue;
        if (const double d = distance(p, k); d < d_least)
        {
          d_least = d;
          _particle_to_cell[p] = k;
        }
      }
    }
  }

  sort_by_cell(num_cells1);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void Particles<T>::generate_minimum_particles_per_cell(
  const dolfinx::mesh::Mesh<T>& mesh,
  const std::size_t np_per_cell,
  const generation::CellKey key)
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
    mesh, np_per_cell_vec, cells_to_populate, std::nullopt, key);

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
