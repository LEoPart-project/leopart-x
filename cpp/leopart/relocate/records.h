// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#pragma once

#include <leopart/Property.h>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mpi.h>
#include <numeric>
#include <span>
#include <utility>
#include <variant>
#include <vector>

/// The records in which Particles::relocate sends particles to other
/// processes
namespace leopart::relocate::impl
{
/// The start of the record of a particle that Particles::relocate hands
/// over to another process. The particle's position, global ID and
/// properties follow in the same record.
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

/// Add \p dx to the leading values of a particle's entry of a property
template <typename T>
void translate(std::span<T> values, std::span<const T> dx)
{
  for (std::size_t j = 0; j < dx.size(); ++j)
    values[j] += dx[j];
}

/// As translate, for a property's values packed in a record, unaligned, at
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

/// Particles unpacked from records (see RecordLayout::unpack), as the
/// arrays of Particles::NewRows
template <std::floating_point T>
struct UnpackedRecords
{
  /// Positions, all of their components
  std::vector<T> x;

  /// Global IDs
  std::vector<std::int64_t> global_ids;

  /// The properties' values, indexed by handle, and views of them
  std::vector<AnyProperty> properties;
  std::vector<AnyValues> values;
};

/// Layout of the record in which a particle is sent to another process:
/// a header, then the particle's position (all of its components),
/// global ID and the values of each property, in order of handle. Values
/// are copied with std::memcpy, so need no alignment.
template <std::floating_point T>
class RecordLayout
{
public:
  /// @param header_size Bytes before the position
  /// @param xdim Number of components of a position
  /// @param properties The particles' properties, indexed by handle
  RecordLayout(std::size_t header_size, std::size_t xdim,
               const std::deque<AnyProperty>& properties)
      : _xdim(xdim), _x_offset(header_size),
        _id_offset(header_size + xdim * sizeof(T)),
        _size(_id_offset + sizeof(std::int64_t))
  {
    for (const AnyProperty& f : properties)
    {
      _property_offsets.push_back(_size);
      _property_bytes.push_back(std::visit(
        []<class U>(const Property<U>& g)
        { return g.value_size() * sizeof(U); },
        f));
      _size += _property_bytes.back();
    }
  }

  /// Bytes in a record
  std::size_t size() const { return _size; }

  /// Offset of the position, the first value after the header
  std::size_t x_offset() const { return _x_offset; }

  /// Offset of the values of the property with handle \p h
  std::size_t property_offset(std::int32_t h) const
  {
    return _property_offsets[h];
  }

  /// Write particle \p p's position, global ID and property values into
  /// \p record, after its header
  void write(std::byte* record, const Property<T>& x,
             const Property<std::int64_t>& global_ids,
             const std::deque<AnyProperty>& properties, std::int32_t p) const
  {
    std::memcpy(record + _x_offset, x.data(p).data(), _xdim * sizeof(T));
    std::memcpy(record + _id_offset, global_ids.data(p).data(),
                sizeof(std::int64_t));
    for (std::size_t h = 0; h < properties.size(); ++h)
    {
      std::visit(
        [&](const auto& f)
        {
          std::memcpy(record + _property_offsets[h], f.data(p).data(),
                      _property_bytes[h]);
        },
        properties[h]);
    }
  }

  /// Unpack the particles of contiguous records
  /// @param properties The particles' properties, whose names, shapes and value
  /// types the unpacked properties take
  UnpackedRecords<T> unpack(std::span<const std::byte> records,
                            const std::deque<AnyProperty>& properties) const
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
    rows.properties.reserve(properties.size());
    for (std::size_t h = 0; h < properties.size(); ++h)
    {
      std::visit(
        [&]<class U>(const Property<U>& f)
        {
          Property<U> g(f.name, f.value_shape(), n);
          for (std::size_t i = 0; i < n; ++i)
          {
            std::memcpy(g.data(i).data(),
                        records.data() + i * _size + _property_offsets[h],
                        _property_bytes[h]);
          }
          rows.properties.push_back(std::move(g));
        },
        properties[h]);
    }
    rows.values.reserve(rows.properties.size());
    for (const AnyProperty& f : rows.properties)
    {
      rows.values.push_back(std::visit(
        []<class U>(const Property<U>& g) -> AnyValues { return g.data(); },
        f));
    }
    return rows;
  }

private:
  std::size_t _xdim;
  std::size_t _x_offset;
  std::size_t _id_offset;
  std::size_t _size;
  std::vector<std::size_t> _property_offsets;
  std::vector<std::size_t> _property_bytes;
};

/// Send records over a neighbourhood communicator, each to one
/// destination, and receive those sent to this process: a count per
/// destination, then the records, each one element of an MPI type.
/// @param records Contiguous records of record_size bytes
/// @param dest Index among the destinations of \p comm of each record's
/// destination
/// @return The records received, in order of source, and from each
/// source in the order it sent them
inline std::vector<std::byte>
exchange_records(MPI_Comm comm, std::span<const std::byte> records,
                 std::span<const int> dest, std::size_t record_size)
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
} // namespace leopart::relocate::impl
