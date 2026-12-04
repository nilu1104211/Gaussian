"""Verify native dataset code survives a clean Git export and real import."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
GIT = shutil.which('git')


@unittest.skipUnless(GIT, 'Git is required for the clean-export regression')
class SourceShippingTests(unittest.TestCase):
    def test_gat_loader_is_exported_assets_stay_ignored_and_native_getitem_runs(self):
        # A temporary repository/index avoids staging anything in the user's
        # checkout. The old broad data/ rule makes the explicit add fail here.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout, export = root/'checkout', root/'export'
            checkout.mkdir()
            files = ['.gitignore','n_compare/.gitignore',
                'n_compare/PU-GAT-main/data/__init__.py',
                'n_compare/PU-GAT-main/data/data_loader.py',
                'n_compare/PU-GAT-main/upsampling/__init__.py',
                'n_compare/PU-GAT-main/upsampling/utils/data_util.py']
            for name in files:
                destination = checkout/name
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/name,destination)
            git_env = {key:value for key,value in os.environ.items() if not key.startswith('GIT_')}
            git_env.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull)
            def git(*args,check=True):
                result = subprocess.run([GIT,*args],cwd=checkout,env=git_env,
                    capture_output=True,text=True,encoding='utf-8',errors='replace')
                if check:
                    self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
                return result
            git('init','--quiet')
            git('-c','core.autocrlf=false','add','--',*files)
            # Dataset/weight assets must still be ignored after allowing code.
            for name in ('cloud.h5','cloud.npz','weights.pth','train_list.txt','cache/hidden.py'):
                path = checkout/'n_compare/PU-GAT-main/data'/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'fixture')
                self.assertEqual(git('check-ignore','--quiet','--no-index','--',
                    path.relative_to(checkout).as_posix(),check=False).returncode,0)
            export.mkdir()
            git('checkout-index','--all',f'--prefix={export.as_posix()}/')
            script = '''
from pathlib import Path
import sys,json
from types import ModuleType
import h5py,numpy as np
project,work=map(Path,sys.argv[1:])
sys.path.insert(0,str(project))
# A preloaded generic utils module must not redirect PU-GAT augmentation.
sys.modules['utils']=ModuleType('utils')
import data.data_loader as loader
from upsampling.utils import data_util
assert Path(loader.__file__).resolve()==(project/'data/data_loader.py').resolve()
assert loader.utils is data_util
target=np.random.default_rng(61).normal(size=(2,1024,3)).astype('f4')
h5=work/'patches.h5'
with h5py.File(h5,'w') as stream:
    stream['poisson_1024']=target
    stream['poisson_256']=target[:,:256]
split=work/'split.txt'
np.savetxt(split,np.array([0,1]),fmt='%d')
dataset=loader.PUNAN_Dataset(h5_file_path=str(h5),split_dir=str(split))
np.random.seed(39)
points,gt,radius=dataset[0]
assert points.shape==(256,3) and gt.shape==(1024,3) and radius.shape==(1,)
assert np.isfinite(points).all() and np.isfinite(gt).all() and np.isfinite(radius).all()
assert len(dataset)==2
print(json.dumps(dict(imported_from=str(loader.__file__),input=list(points.shape),gt=list(gt.shape))))
'''
            env = dict(os.environ,PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1')
            # Do not inherit a project PYTHONPATH that could hide a missing file
            # in the clean export behind this machine's working-tree sources.
            env.pop('PYTHONPATH',None)
            result = subprocess.run([sys.executable,'-B','-c',script,
                str(export/'n_compare/PU-GAT-main'),str(root)],cwd=export,env=env,
                capture_output=True,text=True,encoding='utf-8',errors='replace')
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            record = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(record['input'],[256,3])
            self.assertEqual(record['gt'],[1024,3])


if __name__=='__main__':
    unittest.main()
