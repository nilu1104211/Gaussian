"""CPU-only formula/aggregation/selection checks; no network or CUDA execution."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compare/phys_liquid'),str(ROOT/'compare')]
import evaluate_pugaussian_protocol as legacy
import unified_metrics as unified
from run_unified import reusable


class UnifiedMetricTests(unittest.TestCase):
    def test_fluid_p2m_uses_exact_common_coordinate_distance(self):
        distance = unified.TriangleDistance(np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float),np.array([[0,1,2]]))
        points = np.array([[.2,.2,.25],[.1,.1,.5]])
        self.assertAlmostEqual(unified.shared_mesh_scores(points,distance)['P2M_x1000'],375.,places=12)

    def test_cd_hd_match_independent_normalization_squared_sum(self):
        gt = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]],dtype=np.float32)
        pred = gt.copy()
        pred[-1] = [1.8,.5,1.3]
        p,g = [],[]
        for cloud,target in [(pred,p),(gt,g)]:
            centered = cloud-cloud.mean(0,keepdims=True)
            target.extend(centered/np.linalg.norm(centered,axis=1).max())
        squared = np.sum((np.asarray(p)[:,None]-np.asarray(g)[None])**2,axis=2)
        a,b = squared.min(1),squared.min(0)
        actual = legacy.point_scores(pred,gt)
        self.assertAlmostEqual(actual['CD'],float(a.mean()+b.mean()),places=7)
        self.assertAlmostEqual(actual['HD'],float(a.max()+b.max()),places=7)
        self.assertGreater(actual['HD'],float(max(a.max(),b.max())))
        invariant = legacy.point_scores(gt*4+np.array([3,-2,7],dtype=np.float32),gt)
        self.assertLess(invariant['CD'],1e-12)
        self.assertLess(invariant['HD'],1e-12)

    def test_p2f_uses_saved_coordinate_mesh_and_no_independent_scaling(self):
        vertices = np.array([[2,3,4],[4,3,4],[2,5,4]],dtype=float)
        faces = np.array([[0,1,2]])
        center = np.array([2,3,4])
        pred = np.array([[.2,.2,.25],[.1,.1,.5]],dtype=np.float32)
        scene = unified.scene_in_saved_coordinates(vertices,faces,center,2.)
        values = legacy.p2f_scores(pred,scene)
        self.assertAlmostEqual(values['P2F'],.375,places=6)
        self.assertAlmostEqual(values['P2F']*1000,375,places=4)
        larger = unified.scene_in_saved_coordinates((vertices-center)*3,faces,np.zeros(3),2.)
        self.assertAlmostEqual(legacy.p2f_scores(pred*3,larger)['P2F'],1.125,places=6)

    def test_thickness_compression_and_one_missing_side(self):
        axis = np.linspace(-.05,.05,17)
        x,y = np.meshgrid(axis,axis)
        def layer(z):
            return np.c_[x.ravel(),y.ravel(),np.full(x.size,z)]
        probes = [(np.zeros(3),np.array([0,0,1]),np.array([1,0,0]),np.array([0,1,0]),.06)]
        clouds = {'exact':np.r_[layer(.03),layer(-.03)],
                  'compressed':np.r_[layer(.024),layer(-.024)]}
        rows = unified.thickness_records(clouds,probes,.01,np.array([.06]),'ok','s',1)
        values = {(row['model'],row['region']):row for row in rows}
        self.assertAlmostEqual(values['exact','all']['MAE_L'],0.,places=10)
        self.assertAlmostEqual(values['compressed','all']['relative_MAE'],.2,places=9)
        self.assertEqual(values['compressed','thin']['recovery'],1.)
        clouds['one_side'] = layer(.03)
        rows = unified.thickness_records(clouds,probes,.01,np.array([.06]),'ok','s',1)
        for row in rows:
            self.assertEqual(row['common_count'],0)
            self.assertIsNone(row['common_MAE_L'])
        dropout = next(row for row in rows if row['model']=='one_side' and row['region']=='all')
        self.assertEqual(dropout['recovery'],0.)
        self.assertIsNone(dropout['MAE_L'])

    def test_sequence_equal_summary_preserves_missing_values(self):
        frames = []
        for sequence,index,value,curvature in [('a',1,1.,.5),('a',2,3.,1.5),('b',1,10.,None)]:
            score = {key:value for key in unified.GEOMETRY_FIELDS}
            for key in ('MCFE','HighCurv_MCFE','MCFE_3h','MCFE_5h','MCFE_8h'):
                score[key] = curvature
            thick = [dict(model='m',sequence_id=sequence,frame_id=index,region=region,mesh_status='ok',
                eligible_probes=0,bilateral_count=0,common_count=0,
                **{key:None for key in unified.THICKNESS_FIELDS}) for region in ('all','thin')]
            frames.append(dict(sequence_id=sequence,frame_id=index,scores={'m':score},thickness=thick))
        with tempfile.TemporaryDirectory() as directory:
            result = unified.summarize(frames,['m'],{'m':7},Path(directory))[0]
            compact = json.loads((Path(directory)/'summary.json').read_text(encoding='utf-8'))[0]
            self.assertEqual(set(compact)-{'model','checkpoint_epoch','n_sequences','n_frames'},set(unified.MAIN_FIELDS))
            self.assertIsNone(compact['thickness_error_percent'])
        self.assertEqual(result['CD_x1000'],6.)
        self.assertEqual(result['MCFE'],1.)
        self.assertEqual(result['MCFE_valid_frames'],2)
        self.assertEqual(result['MCFE_valid_sequences'],1)
        self.assertIsNone(result['thin_common_relative_MAE_percent'])
        self.assertIsNone(result['thickness_bilateral_recovery_percent'])
        self.assertEqual(result['thickness_eligible_frames'],0)
        self.assertIsNone(result['DRE'])
        self.assertIsNone(result['RVE_percent'])

    def test_reuse_requires_matching_weights_and_full_non_diagnostic_split(self):
        record = dict(model='m',checkpoint_sha256='abc',best_epoch=7,config={'epochs':100})
        status = dict(state='completed',completed=732,expected=732,diagnostic=False,
                      frozen_state_unchanged=True,checkpoint_unchanged=True,checkpoint_selection='best.pth')
        provenance = dict(model='m',manifest_sha256='data',checkpoint_sha256='abc',epoch=7,
                          training_config={'epochs':100},selection='minimum_validation_CD')
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/'status.json').write_text(json.dumps(status),encoding='utf-8')
            (folder/'provenance.json').write_text(json.dumps(provenance),encoding='utf-8')
            self.assertTrue(reusable(folder,record,'data',732,False))
            self.assertFalse(reusable(folder,dict(record,checkpoint_sha256='other'),'data',732,False))
            self.assertFalse(reusable(folder,record,'data',1,True))
            status['state'] = 'running'
            (folder/'status.json').write_text(json.dumps(status),encoding='utf-8')
            self.assertFalse(reusable(folder,record,'data',732,False))


if __name__=='__main__':
    unittest.main()
