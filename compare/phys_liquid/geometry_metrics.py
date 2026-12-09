"""Shared-coordinate metrics, robust float64 triangle distances and curvature."""
import numpy as np
from scipy.spatial import cKDTree


def read_obj(path):
    vertices, faces = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.startswith('v '):
                vertices.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('f '):
                face = [int(x.split('/')[0])-1 for x in line.split()[1:]]
                assert len(face) == 3 and min(face) >= 0
                faces.append(face)
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def triangle_dist2(points, triangles):
    """Corresponding point/triangle pairs, including arbitrarily thin triangles."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b-a, c-a, points-a
    normal = np.cross(ab, ac)
    n2 = np.einsum('ij,ij->i', normal, normal)
    assert np.all(n2 > 0), 'Zero-area triangles must be removed before evaluation'
    u = np.einsum('ij,ij->i', np.cross(ap, ac), normal) / n2
    v = np.einsum('ij,ij->i', np.cross(ab, ap), normal) / n2
    inside = (u >= 0) & (v >= 0) & (u+v <= 1)
    edge_distances = []
    for start, end in [(a,b), (b,c), (c,a)]:
        edge = end-start
        denom = np.einsum('ij,ij->i', edge, edge)
        t = np.clip(np.einsum('ij,ij->i', points-start, edge)/denom, 0, 1)
        delta = points-(start+t[:, None]*edge)
        edge_distances.append(np.einsum('ij,ij->i', delta, delta))
    squared = np.minimum.reduce(edge_distances)
    plane = np.einsum('ij,ij->i', ap, normal)**2/n2
    squared[inside] = plane[inside]
    return np.maximum(squared, 0)


class TriangleDistance:
    """Exact candidate enclosure using triangle centroid bounding spheres.

    A nearest-centroid triangle provides an upper bound. Any closer triangle's
    centroid must lie within upper_bound + maximum_triangle_radius. The KD tree
    supplies ALL such candidates; float64 point-to-triangle distances select min.
    """
    def __init__(self, vertices, faces):
        self.triangles = vertices[faces]
        self.centers = self.triangles.mean(axis=1)
        self.max_radius = float(np.linalg.norm(self.triangles-self.centers[:,None], axis=-1).max())
        self.tree = cKDTree(self.centers)

    def query(self, points, chunk=1024):
        output = []
        for offset in range(0, len(points), chunk):
            p = np.asarray(points[offset:offset+chunk], dtype=np.float64)
            nearest = self.tree.query(p)[1]
            upper = np.sqrt(triangle_dist2(p, self.triangles[nearest]))
            # nextafter plus coordinate-scale tolerance preserves enclosure under rounding.
            radii = np.nextafter(upper+self.max_radius+1e-12, np.inf)
            candidates = self.tree.query_ball_point(p, radii)
            counts = np.asarray([len(x) for x in candidates])
            assert (counts > 0).all()
            ids = np.concatenate(candidates).astype(np.int64)
            distances = triangle_dist2(np.repeat(p, counts, axis=0), self.triangles[ids])
            output.append(np.sqrt(np.minimum.reduceat(distances, np.r_[0, np.cumsum(counts)[:-1]])))
        return np.concatenate(output)


def area_sample(vertices, faces, count, seed):
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)/2
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tri), size=count, p=area/area.sum())
    uv = rng.random((count,2))
    root = np.sqrt(uv[:,0])
    bary = np.column_stack((1-root, root*(1-uv[:,1]), root*uv[:,1]))
    return np.einsum('ni,nij->nj', bary, tri[chosen])


def standard_scores(prediction, gt, mesh_distance):
    a = cKDTree(gt).query(prediction)[0]
    b = cKDTree(prediction).query(gt)[0]
    nn = cKDTree(prediction).query(prediction, k=2)[0][:,1]
    p2m = mesh_distance.query(prediction)
    values = dict(CD_sq_L2=float(np.mean(a*a)+np.mean(b*b)),
                  HD_L=float(max(a.max(), b.max())),
                  HD_sq_sum_L2=float(a.max()**2+b.max()**2),
                  P2M_L=float(p2m.mean()), P2M_P99_L=float(np.percentile(p2m,99)),
                  NN_CV=float(nn.std()/max(nn.mean(),1e-15)),
                  NN_mean_L=float(nn.mean()), NN_P05_L=float(np.percentile(nn,5)),
                  NN_P50_L=float(np.median(nn)), NN_P95_L=float(np.percentile(nn,95)),
                  duplicate_fraction=float(1-len(np.unique(prediction,axis=0))/len(prediction)))
    for threshold in [0.005, 0.01, 0.02]:
        precision, recall = np.mean(a < threshold), np.mean(b < threshold)
        values[f'Fscore_{str(threshold).replace(".","p")}L'] = float(2*precision*recall/(precision+recall)) if precision+recall else 0.
    return values


def curvature(support, queries, radius, min_neighbors=12, max_neighbors=2048):
    """Absolute mean curvature from fixed-radius PCA + quadratic Monge fit.

    No kNN fallback, no output-dependent radius. Radius-normalized float64 least
    squares. Invalid neighborhoods are explicitly NaN, never silently filled.
    """
    neighborhoods = cKDTree(support).query_ball_point(queries, radius)
    counts = np.asarray([len(x) for x in neighborhoods])
    answer = np.full(len(queries), np.nan)
    conditions = np.full(len(queries), np.nan)
    residuals = np.full(len(queries), np.nan)
    eligible = np.flatnonzero((counts >= min_neighbors) & (counts <= max_neighbors))
    for offset in range(0, len(eligible), 128):
        selected = eligible[offset:offset+128]
        lengths = counts[selected]
        width = int(lengths.max())
        indices = np.zeros((len(selected), width), dtype=np.int64)
        valid = np.arange(width)[None] < lengths[:,None]
        for j, index in enumerate(selected):
            indices[j,:lengths[j]] = neighborhoods[index]
        delta = (support[indices]-queries[selected,None])/radius
        delta = np.where(valid[:,:,None], delta, 0)
        mean = delta.sum(axis=1)/lengths[:,None]
        centered = np.where(valid[:,:,None], delta-mean[:,None], 0)
        covariance = np.einsum('nki,nkj->nij',centered,centered)/lengths[:,None,None]
        _, vectors = np.linalg.eigh(covariance)
        basis = vectors[:,:,[1,2,0]]
        local = np.einsum('nki,nij->nkj',delta,basis)
        x,y,z = local[:,:,0],local[:,:,1],local[:,:,2]
        design = np.stack([np.ones_like(x), x,y,x*x/2,x*y,y*y/2],axis=-1)
        design = np.where(valid[:,:,None],design,0)
        z = np.where(valid,z,0)
        gram = np.einsum('nki,nkj->nij',design,design)
        rhs = np.einsum('nki,nk->ni',design,z)
        eigen = np.linalg.eigvalsh(gram)
        condition = np.sqrt(eigen[:,-1]/np.maximum(eigen[:,0],1e-30))
        conditions[selected] = condition
        good = (eigen[:,0] > 0) & (condition < 1e4)
        if not good.any():
            continue
        coef = np.linalg.solve(gram[good],rhs[good,:,None])[:,:,0]
        _, dx,dy,dxx,dxy,dyy = coef.T
        h = ((1+dy*dy)*dxx - 2*dx*dy*dxy + (1+dx*dx)*dyy)/(2*(1+dx*dx+dy*dy)**1.5)/radius
        answer[selected[good]] = np.abs(h)
        predicted = np.einsum('nki,ni->nk',design[good],coef)
        residuals[selected[good]] = np.sqrt(np.sum(np.where(valid[good],(predicted-z[good])**2,0),axis=1)/lengths[good])
    return answer, dict(neighbor_counts=counts, condition=conditions, residual_over_radius=residuals)


def self_test():
    tri = np.array([[[0,0,0],[1,0,0],[0,1,0]]], dtype=float)
    p = np.array([[.2,.2,.5],[2,0,0],[-1,-1,0],[.3,.3,0]])
    assert np.allclose(triangle_dist2(p,np.repeat(tri,4,axis=0)),[.25,1,2,0],atol=1e-15)
    skinny = np.array([[[0,0,0],[1,0,0],[.5,1e-12,0]]])
    assert triangle_dist2(np.array([[.5,2e-13,.1]]),skinny)[0] == .01 or np.isclose(triangle_dist2(np.array([[.5,2e-13,.1]]),skinny)[0], .01)
    rng = np.random.default_rng(12)
    vertices = rng.normal(size=(300,3))
    faces = np.arange(300).reshape(-1,3)
    points = rng.normal(size=(100,3))
    exhaustive = np.sqrt(triangle_dist2(np.repeat(points,100,axis=0),np.tile(vertices[faces],(100,1,1))).reshape(100,100).min(axis=1))
    assert np.allclose(TriangleDistance(vertices,faces).query(points),exhaustive,atol=1e-13)
    xy = rng.uniform(-1,1,(20000,2))
    plane = np.c_[xy,np.zeros(len(xy))]
    paraboloid = np.c_[xy,.5*(xy*xy).sum(axis=1)]
    plane_h,_ = curvature(plane,np.array([[0.,0.,0.]]),.2)
    paraboloid_h,_ = curvature(paraboloid,np.array([[0.,0.,0.]]),.2)
    assert plane_h[0] < 1e-10 and abs(paraboloid_h[0]-1) < .01, (plane_h,paraboloid_h)
    print('geometry/curvature analytic and exhaustive tests PASSED', flush=True)


if __name__ == '__main__':
    self_test()
