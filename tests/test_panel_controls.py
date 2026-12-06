import json
from pathlib import Path
import numpy as np
import pytest
import pickle
import subprocess
import sys
from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score
from minicpg.panel_controls import control_plan,metric_engine,paired_comparisons
from minicpg.analysis_io import sha256

def test_control_selection_reconstructs_frequency_pool():
    original=json.loads((Path(__file__).parents[1]/'config/single_split_panels.json').read_text())
    plan=control_plan(original)
    controls=plan['primary_panels'][len(original['primary_panels']):]
    assert len(controls)==10
    for row in controls:
        assert len(set(row['probes']))==len(original['primary_panels'][0]['probes'])
        assert all(plan['selection_counts'][p]==1 for p in row['probes'])
    assert plan==control_plan(original)

def test_weighted_metrics_match_sklearn_with_missing_class():
    y=np.array([0,0,1,1,1,2])
    pred=np.array([[0,1,1,2,1,0],[0,0,1,1,1,2]])
    weights=np.array([1,2,3,1,4,2])
    values=metric_engine(pred,y,4)(weights)[:,:,0]
    for i,p in enumerate(pred):
        expected=[f1_score(y,p,labels=np.arange(4),average='macro',sample_weight=weights,zero_division=0),
                  accuracy_score(y,p,sample_weight=weights),
                  f1_score(y,p,average='weighted',sample_weight=weights,zero_division=0),
                  balanced_accuracy_score(y,p,sample_weight=weights)]
        np.testing.assert_allclose(values[i],expected,atol=1e-12)

def test_paired_identical_predictions_cancel_with_repeated_patients():
    y=np.array([0,0,1,1,2,2]);p=np.array([0,1,1,2,2,0])
    _,rows,_=paired_comparisons(np.tile(p,(3,1)),y,4,
       ['consensus','single_split','least_frequency'],['a','a','b','c','d','d'],replicates=40)
    assert all(r['difference']==r['ci_low']==r['ci_high']==0 for r in rows)
    with pytest.raises(ValueError,match='resampling unit'):
        paired_comparisons(np.tile(p,(3,1)),y,4,['consensus','single_split','least_frequency'],[None]*6)

def test_summary_cli_validates_and_records_inputs(tmp_path):
    import pandas as pd
    files={}
    def bind(name,path):
        files[name]={'path':str(path),'sha256':sha256(path)}
    classes=['a','b','c']; truth=['a','a','b','b']
    model=tmp_path/'model.pkl'
    model.write_bytes(pickle.dumps({'class_order':classes}));bind('model',model)
    units=tmp_path/'units.tsv'
    pd.DataFrame({'gse_id':['study']*4,'sample_id':list('1234'),
                  'resampling_unit':list('pqrs')}).to_csv(units,sep='\t',index=False)
    bind('units',units)
    panels=[]
    for family in ['consensus','single_split','least_frequency']:
        panels.append({'panel_id':family,'family':family})
        for seed in [7,17]:
            f=tmp_path/f'{family}_{seed}.tsv'
            d=pd.DataFrame({'gse_id':['study']*4,'sample_id':list('1234'),
                            'tcga_label':truth,'y_pred':truth})
            for c in classes:d['proba__'+c]=[float(t==c)for t in truth]
            d.to_csv(f,sep='\t',index=False);bind(f'{family}_{seed}_main',f)
    plan=tmp_path/'plan.json';plan.write_text(json.dumps({'primary_panels':panels,'seeds':[7,17]}));bind('plan',plan)
    config=tmp_path/'bound.json';config.write_text(json.dumps({'files':files}))
    script=Path(__file__).parents[1]/'scripts/summarize_panel_controls.py'
    subprocess.run([sys.executable,str(script),'--config',str(config),'--out-dir',str(tmp_path/'out')],check=True)
    contrast=pd.read_csv(tmp_path/'out/paired_contrasts.tsv',sep='\t')
    assert (contrast[['difference','ci_low','ci_high']]==0).all().all()
    provenance=json.loads((tmp_path/'out/provenance.json').read_text())
    assert provenance['details']['bootstrap_replicates']==2000
    assert provenance['input_sha256']['units']==sha256(units)
