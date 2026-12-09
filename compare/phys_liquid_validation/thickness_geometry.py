"""GT-only probe selection and two-sided local surface measurements, in units of L."""
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def basis(normals):
    axis = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    u = np.cross(normals, axis)
    u /= np.linalg.norm(u, axis=1)[:, None]
    return u, np.cross(normals, u)


def cast(scene, origins, directions):
    rays = np.concatenate([origins, directions], axis=-1).astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=1)
    return hit["t_hit"].numpy().astype(float), hit["primitive_normals"].numpy()


def select_probes(vertices, faces, rng):
    # Centering before scaling is performed by the caller.
    vertices, remap = np.unique(vertices, axis=0, return_inverse=True)
    faces = remap[faces].reshape(-1, 3)
    tris = vertices[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    sizes = np.linalg.norm(normals, axis=1)
    keep = sizes > 0
    faces, tris, sizes = faces[keep], tris[keep], sizes[keep]
    normals = normals[keep] / sizes[:, None]
    h = float(np.sqrt(sizes.sum() / (2 * 8192)))
    legacy = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                       o3d.utility.Vector3iVector(faces))
    if not (legacy.is_edge_manifold(False) and legacy.is_vertex_manifold() and legacy.is_orientable()):
        return [], h, "nonmanifold_or_nonorientable"
    if legacy.is_self_intersecting():
        return [], h, "self_intersection"
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    ids = rng.choice(len(tris), size=4096, p=sizes/sizes.sum())
    s, t = rng.random((2, len(ids)))
    s = np.sqrt(s)
    anchors = np.einsum("ni,nij->nj", np.column_stack([1-s, s*(1-t), s*t]), tris[ids])
    n = normals[ids].copy()
    # Use a local inside/outside test, so component winding does not select the liquid side.
    eps = 0.005 * h
    def occupied(points):
        hits = scene.compute_occupancy(o3d.core.Tensor(points.astype(np.float32)), nthreads=1, nsamples=3)
        return hits.numpy() > 0.5
    inside_plus = occupied(anchors + eps*n)
    inside_minus = occupied(anchors - eps*n)
    good = inside_plus != inside_minus
    anchors, n, inside_plus = anchors[good], n[good], inside_plus[good]
    n[inside_plus] *= -1
    if not len(n):
        return [], h, "ok"
    depths, opposite = cast(scene, anchors - eps*n, -n)
    depths += eps
    cos25 = np.cos(np.deg2rad(25))
    # Orientation sign can vary by component. Occupancy and first hits define the liquid chord.
    ok = ((depths >= 3*h) & (depths <= 0.5)
          & (np.abs(np.einsum("ij,ij->i", opposite, n)) >= cos25))
    n, anchors, depths = n[ok], anchors[ok], depths[ok]
    if not len(n):
        return [], h, "ok"
    mid = anchors - 0.5*depths[:, None]*n
    u, v = basis(n)
    rim = mid[:, None, :] + 2.5*h*np.stack((u, -u, v, -v), axis=1)
    dirs = np.broadcast_to(n[:, None, :], rim.shape)
    pos, npos = cast(scene, rim, dirs)
    neg, nneg = cast(scene, rim, -dirs)
    # A five-ray patch (center and four offsets) must consistently cross the solid
    # interior and have two locally flat, opposing boundaries close to the central planes.
    eligible = (occupied(mid) & occupied(rim.reshape(-1, 3)).reshape(-1, 4).all(axis=1)
                & (np.abs(pos-depths[:, None]/2) <= 1.25*h).all(axis=1)
                & (np.abs(neg-depths[:, None]/2) <= 1.25*h).all(axis=1)
                & (np.abs(np.sum(npos*dirs, axis=2)) >= cos25).all(axis=1)
                & (np.abs(np.sum(nneg*dirs, axis=2)) >= cos25).all(axis=1))
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return [], h, "ok"
    tree = cKDTree(mid[ids])
    suppressed = np.zeros(len(ids), dtype=bool)
    probes = []
    for k, i in enumerate(ids):
        if suppressed[k]:
            continue
        probes.append((mid[i], n[i], u[i], v[i], depths[i]))
        suppressed[tree.query_ball_point(mid[i], 3*h)] = True
    return probes, h, "ok"


def fit_side(offsets, u, v, normal, h, gate):
    if len(offsets) < 4:
        return np.nan
    xy = np.column_stack([offsets @ u, offsets @ v]) / h
    z = (offsets @ normal) / h
    keep = (np.sum(xy**2, axis=1) <= 2.5**2) & (np.abs(z) <= gate/h)
    xy, z = xy[keep], z[keep]
    if len(z) < 4:
        return np.nan
    angles = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    if np.diff(angles, append=angles[0]+2*np.pi).max() > np.pi + 1e-10:
        return np.nan
    design = np.column_stack((xy, np.ones(len(z))))
    coeff, _, _, singular = np.linalg.lstsq(design, z, rcond=None)
    if (singular[-1] <= singular[0]/25 or np.linalg.norm(coeff[:2]) > np.tan(np.deg2rad(40))
            or np.sqrt(np.mean((design@coeff-z)**2)) > 0.65 or abs(coeff[2]) > gate/h):
        return np.nan
    return coeff[2]*h


def measure(points, probes, h):
    if not probes:
        return np.empty((0, 2))
    mid, n, u, v, depths = map(np.asarray, zip(*probes))
    gates = np.minimum(2*h, 0.4*depths)
    tree = cKDTree(points)
    sides = np.full((len(probes), 2), np.nan)
    for col, sign in enumerate((1, -1)):
        ends = mid + sign*0.5*depths[:, None]*n
        nearby = tree.query_ball_point(ends, np.hypot(2.5*h, gates))
        for i, ids in enumerate(nearby):
            sides[i, col] = fit_side(points[ids]-ends[i], u[i], v[i], n[i], h, gates[i])
    return sides
