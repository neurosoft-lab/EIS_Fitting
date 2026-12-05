"""Command-line access to the same engine used by the v2 desktop."""
import argparse
import json
from pathlib import Path
from . import studio as S
from .v2_settings import load, validate
from .v2_workflow import run

def main(app, argv=None):
    parser=argparse.ArgumentParser(description='EIS Fitting v2')
    root=argparse.ArgumentParser(add_help=False)
    root.add_argument('--settings',type=Path,help='Optional JSON of v2 setting overrides')
    root.add_argument('--mode',choices=['Targeted','Hybrid','Wide'])
    root.add_argument('--workers',type=int)
    root.add_argument('--starts',type=int)
    root.add_argument('--batches',type=int)
    root.add_argument('--max-nfev',type=int)
    root.add_argument('--holdout-channel',type=int)
    modes=parser.add_subparsers(dest='action',required=True)
    one=modes.add_parser('single',parents=[root])
    one.add_argument('--study',choices=list(dict.fromkeys([*S.STUDY_LABELS.values(), *S.STUDIES])),required=True)
    one.add_argument('--material',choices=list(S.DISPLAY.values()),required=True)
    one.add_argument('--data')
    batch=modes.add_parser('batch',parents=[root])
    batch.add_argument('--studies',nargs='+',choices=list(dict.fromkeys([*S.STUDY_LABELS.values(), *S.STUDIES])),default=list(S.STUDIES))
    batch.add_argument('--materials',nargs='+',choices=list(S.DISPLAY.values()),default=list(S.DISPLAY.values()))
    a=parser.parse_args(argv)
    s=load(app)
    if a.settings:
        s.update(json.loads(a.settings.read_text(encoding='utf-8-sig')))
    for k in ('mode','workers','starts','batches','max_nfev','holdout_channel'):
        if getattr(a,k) is not None:s[k]=getattr(a,k)
    if a.action=='single':
        tasks=[(a.study,next(m for m in S.MATERIALS if S.DISPLAY[m]==a.material),a.data)]
    else:tasks=[(g,m,None) for g in a.studies for m in S.MATERIALS if S.DISPLAY[m] in a.materials]
    ans=run(app,tasks,validate(s))
    if ans['status']!='completed':raise SystemExit(1)
