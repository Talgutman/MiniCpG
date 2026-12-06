"""Create the fixed least-frequency control plan and binding templates."""
import argparse
import json
from pathlib import Path
from minicpg.analysis_io import sha256
from minicpg.panel_controls import control_plan

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    args = ap.parse_args()
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be empty')
    out.mkdir(parents=True,exist_ok=True)
    plan = control_plan(json.loads(args.plan.read_text()))
    (out/'panel_controls.json').write_text(json.dumps(plan,indent=2)+'\n')
    keys = ['plan','model','units']+[f'{p["panel_id"]}_{s}_main' for p in plan['primary_panels'] for s in plan['seeds']]
    placeholder = {'path':'<local input path>','sha256':'<bind with bind_analysis_inputs.py>'}
    config = dict(workflow='fixed_panel_controls',files={k:placeholder for k in keys})
    config['files']['plan'] = {'path':'panel_controls.json','sha256':sha256(out/'panel_controls.json')}
    (out/'panel_controls_summary.template.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps({'input_sha256':sha256(args.plan),'control_seed':plan['control_seed']},indent=2)+'\n')

if __name__ == '__main__':
    main()
