
import warp as wp

@wp.kernel
def measure(mesh: wp.uint64, origin: wp.array[wp.vec3], distance: wp.array[float]):
    hit = wp.mesh_query_ray(mesh, origin[0], wp.vec3(0.0, 0.0, -1.0), 2.0)
    if hit.result:
        distance[0] = hit.t

for device in ("cpu", "cuda:0"):
    with wp.ScopedDevice(device):
        points = wp.array([[-1.1, -1.1, 0.0], [1.1, 1.1, 0.0],
                           [-1.1, 1.1, 0.0], [1.1, -1.1, 0.0]], dtype=wp.vec3)
        mesh = wp.Mesh(points=points, indices=wp.array([0, 1, 2, 1, 0, 3], dtype=int))
        origin = wp.array([[0.0, 0.0, 1.0]], dtype=wp.vec3, requires_grad=True)
        distance = wp.zeros(1, dtype=float, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(measure, dim=1, inputs=[mesh.id, origin], outputs=[distance])
        tape.backward(loss=distance)
        print(device, distance.numpy()[0], origin.grad.numpy()[0, 2])

