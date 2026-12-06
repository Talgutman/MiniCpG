"""Four-metric paired comparison of fixed consensus and comparator panels."""
import argparse
import json
import pickle
import numpy as np
import pandas as pd
from minicpg.analysis_io import BoundStage
from minicpg.panel_controls import METRICS, paired_comparisons

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',required=True)
    ap.add_argument('--out-dir',required=True)
    args = ap.parse_args()
    stage = BoundStage(args.config,args.out_dir)
    plan = json.loads(stage.input('plan').read_text())
    with stage.input('model').open('rb') as f:
        classes = list(pickle.load(f)['class_order'])
    enc = {c:i for i,c in enumerate(classes)}
    keys = ['gse_id','sample_id']
    base = None
    predictions,rows = [],[]
    for panel in plan['primary_panels']:
        for seed in plan['seeds']:
            d = pd.read_csv(stage.input(f'{panel["panel_id"]}_{seed}_main'),sep='\t',float_precision='round_trip')
            observed = d[keys+['tcga_label']]
            if base is None:
                base = observed.copy()
                if base.duplicated(keys).any():
                    raise ValueError('Duplicate evaluation specimens')
            if not base.equals(observed):
                raise ValueError('Prediction inputs must have identical sample order and labels')
            probabilities = d[['proba__'+c for c in classes]].to_numpy()
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1),1,atol=1e-12):
                raise ValueError('Invalid prediction probabilities')
            if not np.array_equal(np.asarray(classes)[probabilities.argmax(1)],d.y_pred):
                raise ValueError('Predictions must be original probability argmax')
            predictions.append(d.y_pred.map(enc).to_numpy())
            rows.append(dict(panel_id=panel['panel_id'],seed=seed,family=panel['family']))
    u = base.merge(pd.read_csv(stage.input('units'),sep='\t'),on=keys,validate='one_to_one',how='left')
    y = base.tcga_label.map(enc)
    if y.isna().any():
        raise ValueError('Truth label absent from model class axis')
    meta = pd.DataFrame(rows)
    point,contrasts,boot = paired_comparisons(np.stack(predictions),y.to_numpy(),len(classes),meta.family.to_numpy(),u.resampling_unit.to_numpy())
    for j,key in enumerate(METRICS):
        meta[key] = point[:,j]
    meta.to_csv(stage.output('metrics_by_model'),sep='\t',index=False)
    meta.groupby(['family','panel_id'])[list(METRICS)].mean().reset_index().to_csv(stage.output('panel_seed_means'),sep='\t',index=False)
    pd.DataFrame(contrasts).to_csv(stage.output('paired_contrasts'),sep='\t',index=False)
    np.savez_compressed(stage.out/'bootstrap_arrays.npz',**boot)
    stage.finish(dict(panels=len(plan['primary_panels']),seeds=plan['seeds'],n=len(base),metrics=METRICS,
                      bootstrap_seed=20261105,bootstrap_replicates=2000,
                      limits=['Conditional on fixed panels/models and evaluated patient groups',
                              'Patient bootstrap does not account for dependence between patients within studies',
                              'Controls drawn from ever-selected probes, not all methylome probes',
                              'Original panel-frequency correlation remains in summarize_panel_comparison.py']))

if __name__ == '__main__':
    main()
