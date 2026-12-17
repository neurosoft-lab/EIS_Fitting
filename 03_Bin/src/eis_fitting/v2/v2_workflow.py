"""Desktop/CLI workflow. Every write is scoped to the v2 Results directory."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import multiprocessing as mp
import time, math
import numpy as np
from scipy.stats import qmc
from . import project as P, studio as S
from .v2_settings import validate
from .v2_search import Dataset, Codec, Stopped, optimize, init_worker
from .run_control import RunControl, pause_checkpoint

def write(path,data):
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True);P.write_json(target,data)

def fitdir(app,study,material):
    return S.fitting_root(app,study,material)

def legacy_dir(app,study,material):
    return S.group_path(Path(app).resolve()/'03_Bin'/'Results',study,material)/'Fitting'

def result_folder(path):
    try:return S.resolve_result_folder(path)
    except (ValueError,OSError,KeyError):return None

def manifest_key(x):
    return (x['dataset'],x['channel'],x['replicate'],x['frequency_points'],x['sha256'])

def matched(root,project,records):
    old=S.read(root/'project.json')
    return (old['options']==project['options'] and [(r['id'],r['geometry'],r.get('replicate',1),r.get('saved_observation',False)) for r in old['datasets']]==
            [(r['id'],r['geometry'],r.get('replicate',1),r.get('saved_observation',False)) for r in project['datasets']] and
            sorted(map(manifest_key,S.read(root/'input_manifest.json')))==sorted(map(manifest_key,records)))

def historical_timing(fitting,project,records):
    for run in sorted(fitting.glob('run_*'),reverse=True):
        try:
            a=S.read(run/'run_manifest.json')
            if a['status']!='completed' or a['reference_policy'] not in ('none','staged'):continue
            if not matched(S.resolve_result_folder(run),project,records):continue
            def dt(k):return datetime.fromisoformat(str(a[k]))
            return dict(seconds=(dt('completed_at')-dt('started_at')).total_seconds(),
                source=str(run),search=a['search'],workflow=a['reference_policy'])
        except (ValueError,OSError,KeyError):continue
    return None

def baseline(root,project,records,problem):
    if root is None:return None
    try:
        b=S.read_bundle(root);m=problem.material
        if (b['row']['study'],b['row']['material'])!=(project['datasets'][0]['study'],m):return None
        p=b['saved']['material_values'][m]
        if set(p)!=set(problem.spec):return None
        rs=[b['saved']['values'][f'measurement/{n}/Rs'] for n in problem.batches]
        ok=matched(root,project,records)
        compat=(all(l<=p[k]<=h and (k not in problem.fixed or p[k]==problem.fixed[k]) for k,(_,l,h) in problem.spec.items())
                and np.all((problem.rs_lo<=rs)&(rs<=problem.rs_hi)))
        q=dict(path=str(root),matches=ok,compatible=bool(compat),parameters=p,rs=dict(zip(problem.batches,rs)))
        if ok:q.update(problem.metrics(p,rs),nfev=0,label='verified_saved_fit')
        return q
    except (ValueError,OSError,KeyError,TypeError):return None

def reference_read(app,study,m,override):
    if study=='Overlap':return None,None
    q=result_folder(override) if override else result_folder(fitdir(app,'Overlap',m))
    if q is None:q=result_folder(legacy_dir(app,'Overlap',m))
    if q is None:return None,None
    try:
        b=S.read_bundle(q)
        if (b['row']['study'],b['row']['material'])!=('Overlap',m):
            raise ValueError('Invalid same-material Overlap seed.')
        return b['saved']['material_values'][m],str(q)
    except (ValueError,OSError,KeyError):
        if override:raise
        return None,None

def ranked(c,base,p,s,require_order):
    issues=[]
    if require_order and c['ratio']<s['min_ratio_'+p.k]-1e-8:issues.append('hard_rail_order')
    if not require_order and p.material!='ICH':return issues
    if base:
        gate=s['overlap_ap_gate'] if p.k=='ap' and p.traces[0].dataset.startswith('Overlap_') else s['full_gate']
        for k,tol in [('full',gate),('band',s['band_gate']),('real905',s['near_gate']),('imag905',s['near_gate'])]:
            if c[k] is not None and base[k] is not None and c[k]>base[k]+tol+1e-9:issues.append(k+'_error')
        if set(c['material_bounds'])-set(base['material_bounds']):issues.append('new_material_boundary')
        if set(c['rs_bounds'])-set(base['rs_bounds']):issues.append('new_Rs_boundary')
    return issues

def physical(c,base,p,s):
    i=c['sigma_i'];k=p.k
    if k=='ich':a=abs(np.log2(i/s['film_ich']))
    else:a=float(np.hypot(np.log2(c['sigma_e']/s['film_'+k]),
                          max(0.,np.log2(i/s['ion_'+k+'_high']),np.log2(s['ion_'+k+'_low']/i))))
    if base:
        shift=max(abs(np.log2(v/base['rs'][b])) for b,v in c['rs'].items())
        a+=.22*shift+.4*max(0.,c['full']-base['full'])
        if c['band'] is not None and base['band'] is not None:a+=.4*max(0.,c['band']-base['band'])
    return float(a+.25*len(c['material_bounds'])+.25*len(c['rs_bounds']))

def _pool_run(pool,jobs,control,log):
    if control.is_set():raise Stopped('Stopped by user.')
    ans=[]
    for f in as_completed([pool.submit(optimize,a) for a in jobs]):
        try:ans.append(f.result())
        except Stopped:pass
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as e:log(f'Candidate skipped: {e}')
    if control.is_set():raise Stopped('Stopped by user.')
    return sorted(ans,key=lambda a:(a['label'],a['full']))

def _wide(problem,center,n,seed):
    codec=Codec(problem)
    if len(codec.lo)==0:return [center]
    u=qmc.Sobol(len(codec.lo),scramble=True,seed=seed).random_base2(int(math.ceil(math.log2(max(2,n)))))[:n]
    x=codec.encode(center)
    lo=np.maximum(codec.lo,x-np.log(100));hi=np.minimum(codec.hi,x+np.log(100))
    pool=lo+(hi-lo)*u
    pool[::3]=codec.lo+(codec.hi-codec.lo)*u[::3]
    return [codec.decode(z) for z in pool]

def _seeds(problem,old,prior,ref,s):
    m=problem.k
    default={k:v[0] for k,v in problem.spec.items()}
    prev=(prior or old or {}).get('parameters',default)
    result=[('saved',prev),('catalog',default)] if prior or old else [('catalog',default)]
    if old and prior and old['parameters']!=prior['parameters']:result.append(('legacy',old['parameters']))
    if m=='ich':
        result.append(('film_seed',{**prev,'rho_i':1/s['film_ich']}))
    else:
        e,i=1/prev['rho_e'],1/prev['rho_i']
        r=s['min_ratio_'+m]
        result += [('film_seed',{**prev,'rho_e':1/s['film_'+m],
             'rho_i':1/min(s['ion_'+m+'_high']*.5,s['film_'+m]/max(2.,r))}),
             ('ordered_transport',{**prev,'rho_e':1/((e+i)*r/(1+r)),'rho_i':1/((e+i)/(1+r))}),
             ('prior_swapped',{**prev,'rho_e':1/max(e,i*r),'rho_i':1/min(i,e/r)})]
    if ref:
        overlap={k:v for k,v in ref.items() if k in problem.spec and k in S.OVERLAP}
        f=s['overlap_seed_release']
        blended={k:float(np.clip(np.sqrt(v*prev[k]),v/f,v*f)) for k,v in overlap.items()}
        result += [('same_material_overlap',{**prev,**overlap}),('overlap_bounded_seed',{**prev,**blended})]
    unique={}
    for name,p in result:unique.setdefault(tuple(sorted(p.items())),(name,p))
    return list(unique.values()),default,prev

def export(app,root,project,traces,records,duplicates,choice,report,control,log):
    pause_checkpoint(control)
    if control.is_set():raise Stopped('Stopped before export.')
    folder=Path(root);folder.mkdir(parents=True,exist_ok=False)
    out=folder/'unified_selected';out.mkdir()
    p=deepcopy(project);p['output_root']=str(folder)
    m=traces[0].material
    if not p.get('parameters'):p['parameters']={}
    for k,v in choice['parameters'].items():
        p['parameters'].setdefault(f'{m}/{k}',{})['value']=v
    for b,v in choice['rs'].items():
        p['parameters'].setdefault(f'measurement/{b}/Rs',{})['value']=v
    p['v2_candidate_source']=choice['label']
    p['v2_effective_constraints']=report['settings']
    p['v2_reference_seed']=report['overlap_reference_seed']
    p['v2_result_classification']=report['classification']
    layout=P.Layout(p,traces);native=P.Problem(p,traces,layout)
    native.run_control=control
    info=dict(termination=report['classification'],objective=float(native.residual(layout.initial)@native.residual(layout.initial)),
              candidates=report['candidate_count'],search_selected_nfev=choice['nfev'],
              optimized_by='v2 multi-start CPU, ordered transport coordinates, profiled per-device Rs',
              global_optimum_proven=False)
    write(out/'optimizer_summary.json',info)
    P.export(p,native,layout.initial,out,records,duplicates,info,log)
    if control.is_set():raise Stopped('Stopped during export; no active result changed.')
    b=S.read_bundle(out)
    assert S.replay_bundle(b)<1e-7
    assert sorted(map(manifest_key,records))==sorted(map(manifest_key,S.read(out/'input_manifest.json')))
    quality=S.result_quality(out)
    assert abs(quality['RMS_percent']-choice['full'])<2e-5
    manifest=dict(schema='eis-fitting-v2-run',status='completed',study=report['study'],material=m,
        run_folder=folder.name,selected_result=out.name,classification=report['classification'],
        started_at=report['started_at'],completed_at=P.timestamp(),search=report['settings'],stages=[dict(path=out.name,**quality)])
    write(folder/'run_manifest.json',manifest)
    S._atomic_text(folder/'SELECTED_RESULT.txt',out.name+'\n')
    S._atomic_text(folder/'RUN_STATUS.txt',f'Completed — {report["classification"]}\n')
    base=folder.parent
    S._atomic_text(base/'LATEST_EVALUATION.txt',str(out.relative_to(base))+'\n')
    if quality['mesh_passed'] and report['classification']=='recommended':
        S._atomic_text(base/'LATEST.txt',folder.name+'\n')
        S._atomic_text(base/'LATEST_RESULT.txt',str(out.relative_to(base))+'\n')
    report.update(verification=dict(replay=True,input_hashes=True,quality=quality),path=str(out))
    return out

def fit_one(app,study,material,data,settings,pool,control,log,reference=None,parameter_overrides=None):
    begin=time.perf_counter();started=P.timestamp()
    s=validate(settings);project=P.validate_project(S.make_project(app,study,material,data))
    if parameter_overrides:project['parameters']=deepcopy(parameter_overrides)
    fitroot=fitdir(app,study,material)
    assert fitroot.is_relative_to(S.results_root(app))
    traces,records,duplicates=P.load_traces(project,True)
    if duplicates:
        raise ValueError('Repeated measurement files cannot stand in for independent device spectra. Check the input files.')
    problem=Dataset(project,traces)
    oldroot=legacy_dir(app,study,material)
    old=baseline(result_folder(oldroot),project,records,problem)
    prior=baseline(result_folder(fitroot),project,records,problem)
    ref,refpath=reference_read(app,study,material,reference)
    timed=historical_timing(oldroot,project,records)
    bc=prior if prior and prior['matches'] and prior['compatible'] else (
        old if old and old['matches'] and old['compatible'] else None)
    anchors=[bc['rs'][b] for b in problem.batches] if bc else None
    both=material!='ICH';suf=problem.k
    ratio=s['min_ratio_'+suf] if both else 0.
    if both:Codec(problem,ratio)
    sv,defaults,center=_seeds(problem,old,prior,ref,s)
    floor=problem.ich_floor(s['film_ich']);n=min(s['starts'],len(sv))
    token=f'{study}/{material}/{S.stamp()}'
    common=dict(token=token,traces=traces,project=project,settings=s,budget=s['max_nfev'])
    def job(label,par,co,w=0.,rw=0.,held=0,budget=None):
        return {**common,'label':label,'start':par,'constraint':co,'film_weight':w,'rs_weight':rw,
               'rs_anchor':anchors if not held else None,'held':held,
               'budget':budget or s['max_nfev']}
    first=[]
    for k,(label,par) in enumerate(sv[:n]):
        if both:first.append(job('ordered_'+label,par,True))
        first.append(job('physical_'+label,par,both,s['film_weight'],s['rs_weight']))
        if k<3 or not bc:first.append(job('free_'+label,par,False))
    count=2 if s['mode']=='Hybrid' else (s['starts'] if s['mode']=='Wide' else 0)
    count=max(count,min(s['starts'],6)) if bc is None else count
    for b in range(s['batches']):
        if not count:break
        for j,par in enumerate(_wide(problem,center,count,s['seed']+b)):
            first.append(job(f'wide_{b}_{j}',par,both))
            if j<2 or s['mode']=='Wide':first.append(job(f'wide_free_{b}_{j}',par,False))
    log(f'{study} | {S.DISPLAY[material]}: {len(traces)} spectra, {len(problem.geom)} unique geometry/frequency grids, {len(first)} initial starts.')
    cand=_pool_run(pool,first,control,log)
    if not cand:raise ValueError('No valid search result.')
    if bc:cand.append({**bc,'parameters':bc['parameters'],'constraint':False})
    refbase=bc or min(cand,key=lambda r:r['full'])
    acceptable=lambda: [x for x in cand if not ranked(x,refbase,problem,s,both)]
    escalation=0
    if both and not acceptable() and s['mode']!='Targeted':
        k=min(10,s['starts']);best=min(cand,key=lambda r:r['full'])
        osel=sorted([x for x in cand if x['ratio']>=ratio-1e-8],key=lambda r:r['full'])
        base_seed=osel[0]['parameters'] if osel else best['parameters']
        retry=[job(f'fallback_{j}',x,True,s['film_weight']*.25,s['rs_weight'],budget=s['max_nfev']+30)
               for j,x in enumerate(_wide(problem,base_seed,k,s['seed']+137))]
        log(f'No feasible near-best ordered result yet. Expanding search by {k} starts.')
        cand.extend(_pool_run(pool,retry,control,log));escalation=k
    for c in cand:
        c['quality_gate_failures']=ranked(c,refbase,problem,s,both)
        c['physical_score']=physical(c,refbase,problem,s)
    best=min(cand,key=lambda a:a['full'])
    physical_ok=sorted(acceptable(),key=lambda a:(a['physical_score'],a['full']))
    diagnostic_only=material=='ICH' and bool(floor['below_axial_floor_in_band'])
    classification='recommended'
    if diagnostic_only or not physical_ok:
        choice=refbase if (bc and bc['matches']) else best
        classification='review_only_ICH_axial_floor' if diagnostic_only else 'review_only_no_quality_matched_ordered_solution'
    else:
        choice=None
        for a in physical_ok:
            a['mesh_error']=problem.mesh_error(a)
            if a['mesh_error']<1.:
                choice=a;break
        if choice is None:
            choice=refbase if bc else best;classification='review_only_mesh'
    held=s['holdout_channel']
    held_summary=None
    if held and len({t.channel for t in traces})>1:
        # No saved/full-fit parameters or Overlap results influence these fits.
        plan=[]
        simple=defaults
        film=({**simple,'rho_i':1/s['film_ich']} if not both else
             {**simple,'rho_e':1/s['film_'+suf],'rho_i':1/min(s['ion_'+suf+'_high']/2,s['film_'+suf]/max(2.,ratio))})
        for label,par in [('catalog',simple),('film',film)]:
            plan.append(job('hold_free_'+label,par,False,held=held,budget=min(s['max_nfev'],90)))
            plan.append(job('hold_profile_'+label,par,both,s['film_weight'],held=held,budget=min(s['max_nfev'],90)))
        out=_pool_run(pool,plan,control,log)
        free=[x for x in out if x['label'].startswith('hold_free_')]
        ordered=[x for x in out if x['label'].startswith('hold_profile_')]
        train=lambda a:min(a,key=lambda q:q['objective']) if a else None
        held_summary=dict(channel=held,training_spectra=sum(t.channel!=held for t in traces),held_spectra=sum(t.channel==held for t in traces),
            description='Both methods refit on training channels only, from catalog/film starts. Rs also trained without the held observations. The held group does not rank full-fit candidates.',
            unconstrained=train(free),profiled=train(ordered))
    report=dict(study=study,material=material,started_at=started,classification=classification,settings=s,
        curves=len(traces),unique_geometries=len(problem.geom),legacy=old,previous_v2=prior,
        comparison_reference=refbase,old_native_timing=timed,overlap_reference_seed=refpath,ICH_axial_check=floor,
        candidate_count=len(cand),escalation_starts=escalation,best_spectral=best,selected=choice,
        candidates=cand,holdout=held_summary,search_seconds=time.perf_counter()-begin)
    run=fitroot/('run_'+S.stamp())
    path=export(app,run,project,traces,records,duplicates,choice,report,control,log)
    report['elapsed_seconds']=time.perf_counter()-begin
    write(run/'v2_report.json',report)
    log(f'Completed {study} | {S.DISPLAY[material]}: {classification}; full RMS {choice["full"]:.4f}% in {report["elapsed_seconds"]:.1f} s.')
    return path,report

def run(app,tasks,settings,log=print,control=None,on_result=None):
    app=Path(app).resolve();s=validate(settings)
    if control is None:control=RunControl()
    tasks=[(S.study_key(task[0]),*task[1:]) for task in tasks]
    batch=S.results_root(app)/'Batches'/('batch_'+S.stamp());batch.mkdir(parents=True,exist_ok=False)
    refs={}; group=[]; begin=time.perf_counter()
    status='completed'
    write(batch/'settings.json',s)
    try:
        with ProcessPoolExecutor(max_workers=s['workers'],mp_context=mp.get_context('spawn'),initializer=init_worker,initargs=(control,)) as pool:
            for task in sorted(tasks,key=lambda a:(list(S.STUDIES).index(a[0]),list(S.MATERIALS).index(a[1]))):
                study,m,data,*ext=task
                pause_checkpoint(control)
                if control.is_set():raise Stopped('Stopped by user.')
                try:
                    result,record=fit_one(app,study,m,data,s,pool,control,log,refs.get(m),ext[0] if ext else None)
                except (ValueError,OSError,KeyError,AssertionError) as exc:
                    group.append(dict(study=study,material=m,error=repr(exc)));log(f'{study}/{m} failed: {exc}')
                    write(batch/'progress.json',group);continue
                if study=='Overlap':refs[m]=result
                group.append(record);write(batch/'progress.json',group)
                if on_result:on_result(result)
    except Stopped:status='interrupted'
    if any('error' in r for r in group) and status=='completed':status='completed_with_errors'
    summary=dict(status=status,elapsed_seconds=time.perf_counter()-begin,groups=group,
                 results=str(batch),completed_count=sum('path' in a for a in group))
    write(batch/'summary.json',summary)
    log(f'Batch {status}: {summary["completed_count"]}/{len(tasks)} results. {batch}')
    return summary
