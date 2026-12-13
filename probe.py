"""Single-triangle range sensor: distance, active face, and derivative checks."""
import warp as wp
import numpy as np

@wp.kernel
def trace(mesh: wp.uint64, x: wp.array[wp.vec3], d: wp.array[wp.vec3], limit: float, mask: int, y: wp.array[float], hits: wp.array[int]):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, x[i], d[i], limit)
    hits[i] = int(q.result)
    if mask == 0 or q.result:
        y[i] = q.t
    else:
        y[i] = limit
