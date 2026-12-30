import numpy as np
import matplotlib.tri as mtri


def make_air_domain_checker(domain, cell_tags, air_tag):
    tdim = domain.topology.dim
    if tdim != 2:
        raise ValueError("Air domain checker requires a 2D mesh.")

    domain.topology.create_connectivity(tdim, 0)

    points = domain.geometry.x[:, :2]
    connectivity = domain.topology.connectivity(tdim, 0)
    num_cells = domain.topology.index_map(tdim).size_local

    air_cells = cell_tags.find(air_tag)
    air_cells = air_cells[air_cells < num_cells]

    triangles = []
    for cell in air_cells:
        vertices = connectivity.links(int(cell))
        if len(vertices) != 3:
            raise ValueError("Expected triangular cells. Check the mesh cell type.")
        triangles.append(vertices)

    if not triangles:
        raise ValueError("No local Air cells found. Check the Air physical group tag.")

    triangulation = mtri.Triangulation(
        points[:, 0],
        points[:, 1],
        np.asarray(triangles, dtype=np.int32),
    )
    finder = triangulation.get_trifinder()
    last_point = None
    last_result = False

    def inside_air(x: float, y: float) -> bool:
        nonlocal last_point, last_result
        point = (x, y)
        if point != last_point:
            last_result = finder(float(x), float(y)) >= 0
            last_point = point
        return last_result

    return inside_air
