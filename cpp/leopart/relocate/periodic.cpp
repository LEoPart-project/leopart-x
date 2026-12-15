// Copyright (c) 2026 Nathan Sime
// This file is part of LEoPart-X, a particle-in-cell package for DOLFIN-X
// License: GNU Lesser GPL version 3 or any later version
// SPDX-License-Identifier:    LGPL-3.0-or-later

#include <algorithm>
#include <dolfinx.h>
#include <iterator>
#include <memory>
#include <stdexcept>

#include <leopart/relocate/periodic.h>
#include <leopart/relocate/search.h>

using namespace leopart::relocate;

//------------------------------------------------------------------------
template <std::floating_point T>
PeriodicFacetPairing<T>::PeriodicFacetPairing(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree,
  std::span<const std::int32_t> facets, std::span<const T> translations)
    : _gdim(mesh.geometry().dim())
{
  dolfinx::common::Timer timer("leopart::relocate::PeriodicFacetPairing");
  if (translations.size() != facets.size() * _gdim)
    throw std::invalid_argument(
      "Number of periodic facets and translations differ");

  const int tdim = mesh.topology()->dim();
  {
    // Creating facets is collective
    std::shared_ptr<dolfinx::mesh::Topology> topology
      = mesh.topology_mutable();
    topology->create_entities(tdim - 1);
    topology->create_connectivity(tdim - 1, tdim);
    topology->create_connectivity(tdim, tdim - 1);
  }

  filter_facets(mesh, facets, translations);
  const std::vector<int> owners = locate_midpoints(mesh, tree, global_tree);
  create_handover(mesh, owners);
}
//------------------------------------------------------------------------
template <std::floating_point T>
void PeriodicFacetPairing<T>::filter_facets(
  const dolfinx::mesh::Mesh<T>& mesh, std::span<const std::int32_t> facets,
  std::span<const T> translations)
{
  const int tdim = mesh.topology()->dim();
  const std::int32_t num_owned_cells
    = mesh.topology()->index_map(tdim)->size_local();
  auto f_to_c = mesh.topology()->connectivity(tdim - 1, tdim);

  std::vector<std::size_t> kept;
  for (std::size_t i = 0; i < facets.size(); ++i)
  {
    std::span<const std::int32_t> cells = f_to_c->links(facets[i]);
    if (cells.size() == 1 and cells.front() < num_owned_cells)
      kept.push_back(i);
  }
  std::ranges::sort(kept, {}, [&facets](std::size_t i) { return facets[i]; });
  _facets.resize(kept.size());
  _translations.resize(kept.size() * _gdim);
  for (std::size_t k = 0; k < kept.size(); ++k)
  {
    _facets[k] = facets[kept[k]];
    std::copy_n(translations.begin() + kept[k] * _gdim, _gdim,
                _translations.begin() + k * _gdim);
  }
}
//------------------------------------------------------------------------
template <std::floating_point T>
std::vector<int> PeriodicFacetPairing<T>::locate_midpoints(
  const dolfinx::mesh::Mesh<T>& mesh,
  const dolfinx::geometry::BoundingBoxTree<T>& tree,
  const dolfinx::geometry::BoundingBoxTree<T>& global_tree)
{
  // The translated midpoints, padded to 3 components
  const int tdim = mesh.topology()->dim();
  std::vector<T> points
    = dolfinx::mesh::compute_midpoints(mesh, tdim - 1, _facets);
  for (std::size_t k = 0; k < _facets.size(); ++k)
    for (std::size_t j = 0; j < _gdim; ++j)
      points[3 * k + j] += _translations[k * _gdim + j];

  // The process and cell containing each, the lowest rank's if several
  MPI_Comm comm = mesh.comm();
  const int rank = dolfinx::MPI::rank(comm);
  const bool parallel = dolfinx::MPI::size(comm) > 1;
  std::vector<int> owners(_facets.size(), NO_PROCESS);
  _global_cells.assign(_facets.size(), NO_CELL);
  if (!parallel)
  {
    const std::vector<std::int32_t> found
      = locate_in_tree(mesh, tree, std::span<const T>(points));
    for (std::size_t k = 0; k < found.size(); ++k)
    {
      if (exists(found[k]))
      {
        owners[k] = rank;
        _global_cells[k] = found[k];
      }
    }
  }
  else
  {
    const dolfinx::graph::AdjacencyList<std::int32_t> candidates
      = dolfinx::geometry::compute_collisions(global_tree,
                                              std::span<const T>(points));
    std::vector<int> out_ranks(candidates.array().begin(),
                               candidates.array().end());
    std::ranges::sort(out_ranks);
    out_ranks.erase(std::ranges::unique(out_ranks).begin(), out_ranks.end());
    std::vector<int> in_ranks
      = dolfinx::MPI::compute_graph_edges_nbx(comm, out_ranks);
    std::ranges::sort(in_ranks);
    std::vector<int> neighbours;
    std::ranges::set_union(out_ranks, in_ranks,
                           std::back_inserter(neighbours));

    MPI_Comm neighbourhood;
    MPI_Dist_graph_create_adjacent(
      comm, neighbours.size(), neighbours.data(), MPI_UNWEIGHTED,
      neighbours.size(), neighbours.data(), MPI_UNWEIGHTED, MPI_INFO_NULL,
      false, &neighbourhood);
    const dolfinx::MPI::Comm search_comm(neighbourhood, false);
    const std::int64_t first_cell
      = mesh.topology()->index_map(tdim)->local_range()[0];
    const ProcessCells found = locate_on_processes(
      mesh, tree, search_comm.comm(), std::span<const int>(neighbours),
      candidates, std::span<const T>(points), first_cell,
      "leopart::relocate::PeriodicFacetPairing");
    for (std::size_t k = 0; k < _facets.size(); ++k)
    {
      if (exists(found.neighbour[k]))
      {
        owners[k] = neighbours[found.neighbour[k]];
        _global_cells[k] = found.cell[k];
      }
    }
  }

  int missing = std::ranges::any_of(
    owners, [](int r) { return !exists(r); });
  if (parallel)
    MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_MAX, comm);
  if (missing)
    throw std::runtime_error(
      "A periodic facet's translated midpoint is in no cell of the mesh");
  return owners;
}
//------------------------------------------------------------------------
template <std::floating_point T>
void PeriodicFacetPairing<T>::create_handover(
  const dolfinx::mesh::Mesh<T>& mesh, std::span<const int> owners)
{
  MPI_Comm comm = mesh.comm();
  const int rank = dolfinx::MPI::rank(comm);
  const std::shared_ptr<const dolfinx::common::IndexMap> cell_map
    = mesh.topology()->index_map(mesh.topology()->dim());
  const std::int64_t first_cell = cell_map->local_range()[0];

  // Pairs leading to this process continue the walk in the local cell;
  // others hand the particle over to the process holding the cell
  std::vector<int> remote;
  _cells.assign(_facets.size(), NO_CELL);
  for (std::size_t k = 0; k < _facets.size(); ++k)
  {
    if (owners[k] == rank)
      _cells[k] = static_cast<std::int32_t>(_global_cells[k] - first_cell);
    else
      remote.push_back(owners[k]);
  }
  std::ranges::sort(remote);
  remote.erase(std::ranges::unique(remote).begin(), remote.end());
  _destination_index.assign(_facets.size(), NO_PROCESS);
  if (dolfinx::MPI::size(comm) == 1)
    return;

  // Hand-over: to the owners of ghost cells and the processes periodic
  // facets lead to, and from those ghosting this process's cells and
  // those whose periodic facets lead here
  std::span<const int> ghost_dest = cell_map->src();
  std::ranges::set_union(ghost_dest, remote,
                         std::back_inserter(_destination_ranks));
  std::vector<int> remote_src
    = dolfinx::MPI::compute_graph_edges_nbx(comm, remote);
  std::ranges::sort(remote_src);
  std::vector<int> sources;
  std::ranges::set_union(cell_map->dest(), remote_src,
                         std::back_inserter(sources));
  MPI_Comm handover;
  MPI_Dist_graph_create_adjacent(
    comm, sources.size(), sources.data(), MPI_UNWEIGHTED,
    _destination_ranks.size(), _destination_ranks.data(), MPI_UNWEIGHTED,
    MPI_INFO_NULL, false, &handover);
  _comm.emplace(handover, false);

  for (std::size_t k = 0; k < _facets.size(); ++k)
  {
    if (owners[k] != rank)
    {
      _destination_index[k] = static_cast<int>(std::distance(
        _destination_ranks.begin(),
        std::ranges::lower_bound(_destination_ranks, owners[k])));
    }
  }
}
//------------------------------------------------------------------------
template class leopart::relocate::PeriodicFacetPairing<float>;
template class leopart::relocate::PeriodicFacetPairing<double>;
//------------------------------------------------------------------------
