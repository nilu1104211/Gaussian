"""Select stage-two weights using validation CD; preserve the final epoch too."""
import hashlib
import json
import math
import os
from pathlib import Path


class ValidationCDCheckpoints:
    def __init__(self, directory, save_weights):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in ('best.pth', 'final.pth', 'checkpoint_selection.json'):
            if (self.directory / name).exists():
                raise FileExistsError(f'Use a new model directory: {self.directory / name}')
        self.save_weights = save_weights
        self.best, self.final, self.history = None, None, []

    def _save(self, name, state, epoch, cd):
        path = self.directory / name
        staged = path.with_suffix('.pth.tmp')
        self.save_weights(state, str(staged))
        os.replace(staged, path)
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        return dict(file=name, epoch=epoch, validation_CD_x1000=cd, sha256=digest.hexdigest())

    def observe(self, state, *, epoch, stage, validation_cd, final_epoch=False):
        cd = float(validation_cd)
        if not math.isfinite(cd) or cd < 0:
            raise ValueError(f'Invalid validation CD: {cd}')
        if final_epoch and stage != 2:
            raise ValueError('Final checkpoint must include the trained refinement stage')
        improved = stage == 2 and (self.best is None or cd < self.best['validation_CD_x1000'])
        if improved:
            self.best = self._save('best.pth', state, epoch, cd)
        if final_epoch:
            self.final = self._save('final.pth', state, epoch, cd)
        self.history.append(dict(epoch=epoch, stage=stage, validation_CD_x1000=cd))
        metadata = dict(
            metric='validation_patch_CD_x1000', aggregation='sample_weighted_mean',
            selection='minimum validation CD over stage-two epochs; earliest epoch wins ties',
            validation_forward='PointCloudModel.validate / forward; one refinement followed by FPS in eval',
            test_used_for_selection=False, best=self.best, final=self.final, history=self.history)
        path = self.directory / 'checkpoint_selection.json'
        staged = path.with_suffix('.json.tmp')
        staged.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(staged, path)
        return improved
