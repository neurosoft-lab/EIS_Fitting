"""Validated v2 settings shared by the desktop and command line."""
from copy import deepcopy
import json, math, os
from pathlib import Path

DEFAULT = dict(
    mode='Hybrid', starts=12, batches=1, max_nfev=100, workers=min(12,os.cpu_count() or 1),
    seed=20261205, min_ratio_dch=1.05, min_ratio_ap=1.05, holdout_channel=4,
    film_dch=233.78358681, film_ap=49.16468138, film_ich=1.64267493,
    ion_dch_low=.5, ion_dch_high=20., ion_ap_low=.1, ion_ap_high=60.,
    film_weight=.008, rs_weight=.05, overlap_seed_release=3.,
    full_gate=.25, band_gate=.30, near_gate=.30, overlap_ap_gate=.30,
)
INT={'starts','batches','max_nfev','workers','seed','holdout_channel'}
FIELDS = {
    'Search':[
        ('mode','Search mode'),('starts','Starts per batch'),('batches','Batches'),
        ('max_nfev','Max evaluations per start'),('workers','CPU workers'),('seed','Reproducible seed'),
        ('holdout_channel','Holdout channel (0 disables)')],
    'Transport':[
        ('min_ratio_dch','DCH min electronic / ionic'),('min_ratio_ap','ap-DCH min electronic / ionic'),
        ('film_dch','DCH film reference (S/m)'),('film_ap','ap-DCH film reference (S/m)'),
        ('film_ich','ICH film reference (S/m)'),('ion_dch_low','DCH soft ionic low (S/m)'),
        ('ion_dch_high','DCH soft ionic high (S/m)'),('ion_ap_low','ap-DCH soft ionic low (S/m)'),
        ('ion_ap_high','ap-DCH soft ionic high (S/m)')],
    'Selection':[
        ('film_weight','Film / ionic soft penalty weight'),('rs_weight','Rs soft penalty weight'),
        ('overlap_seed_release','Overlap seed release factor'),('full_gate','Max full-range RMS increase (pp)'),
        ('band_gate','Max 300–3000 Hz RMS increase (pp)'),('near_gate','Max near-1 kHz Re / Im increase (pp)'),
        ('overlap_ap_gate','ap-DCH Overlap full-range gate (pp)')],
}

def validate(values):
    invalid=set(values)-set(DEFAULT)
    if invalid:raise ValueError(f'Unknown v2 settings: {sorted(invalid)}')
    d=DEFAULT|deepcopy(values)
    if d['mode'] not in ('Hybrid','Targeted','Wide'):raise ValueError('Select Hybrid, Targeted, or Wide.')
    for k in INT:
        d[k]=int(d[k])
    for k in set(d)-INT-{'mode'}:
        d[k]=float(d[k])
        if not math.isfinite(d[k]) or d[k]<0:raise ValueError(f'{k} must be finite and non-negative.')
    for k in ('starts','batches','max_nfev','workers'):
        if d[k]<1:raise ValueError(f'{k} must be positive.')
    if not 0<=d['holdout_channel']<=8 or d['seed']<0:raise ValueError('Invalid holdout channel or random seed.')
    for k in ('min_ratio_dch','min_ratio_ap','overlap_seed_release'):
        if d[k]<=1:raise ValueError(f'{k} must exceed 1.')
    for k in ('film_dch','film_ap','film_ich'):
        if not d[k]>0:raise ValueError(f'{k} must be positive.')
    for m in ('dch','ap'):
        if not 0<d[f'ion_{m}_low']<d[f'ion_{m}_high']:raise ValueError(f'{m} ionic range is invalid.')
    return d

def load(app):
    from .studio import results_root
    p=results_root(app)/'settings.json'
    return validate(json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else {})

def save(app,values):
    from .project import write_json
    from .studio import results_root
    root=results_root(app)
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/'settings.json',validate(values))
