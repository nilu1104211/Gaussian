"""Optional cross-check of the eight new primary variants using float64 KD-tree distances."""
from concurrent.futures import ThreadPoolExecutor
from .validate import records, np, cKDTree, VAL, OUT, NEW, csv


def normalized(y):
    centered = y - y.mean(axis=0,keepdims=True)
    return centered / np.linalg.norm(centered,axis=1).max()


def one(job):
    key,_,row,_ = job
    with np.load(VAL/row['bundle_path']) as z:
        gt = normalized(z['gt'])
    tree = cKDTree(gt)
    result = []
    with np.load(OUT/'proposals'/(key+'.npz')) as z:
        for method in NEW:
            y = normalized(z[method])
            forward = tree.query(y)[0]
            backward = cKDTree(y).query(gt)[0]
            result.append(1000*((forward**2).mean()+(backward**2).mean()))
    return [key]+result


if __name__ == '__main__':
    with ThreadPoolExecutor(3) as pool:
        values = list(pool.map(one,records()))
    assert len(values)==810
    with (OUT/'crosscheck_cd.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame',*NEW])
        writer.writerows(values)
