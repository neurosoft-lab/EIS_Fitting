"""Mixed-conduction multistart fitting with independent electronic/ionic controls."""
from dataclasses import replace
import math
import numpy as np
from scipy.optimize import least_squares
from . import project as P, unified as U
from .run_control import pause_checkpoint

_CONTROL=None
_CACHE={}

class Stopped(RuntimeError):pass

def init_worker(control):
    global _CONTROL
    _CONTROL=control

def checkpoint():
    pause_checkpoint(_CONTROL)
    if _CONTROL is not None and _CONTROL.is_set():raise Stopped('Stopped by user.')

def material_key(material):
    return {'DCH':'dch','Untreated DCH':'ap','ICH':'ich'}[material]

class Dataset:
    def __init__(self, project,traces, held=0):
        self.project=project;self.traces=traces;self.material=traces[0].material;self.options=project['options']
        self.k=material_key(self.material)
        self.layout=P.Layout(project,traces)
        self.spec={k.split('/',1)[1]:v[:3] for k,v in self.layout.entries.items() if k.startswith(self.material+'/')}
        self.fixed={k.split('/',1)[1]:v for k,v in self.layout.fixed.items() if k.startswith(self.material+'/')}
        self.trial=[i for i,t in enumerate(traces) if t.channel!=held]
        self.test=[i for i,t in enumerate(traces) if t.channel==held]
        self.batches=self.layout.batches;self.bi=np.array([self.batches.index(t.batch) for t in traces])
        self.n=len(self.batches)
        size=np.array([len(t.frequency) for t in traces])
        self.sz=size
        self.segment=np.repeat(np.arange(len(traces)),size)
        self.batch_i=self.bi[self.segment]
        counts=np.bincount(self.bi[self.trial],minlength=self.n)
        self.idx_train=np.isin(self.segment,self.trial)
        obs=np.concatenate([t.z for t in traces])
        self.obs=obs
        bs=np.maximum(counts[self.bi],1)
        self.weight=1/(np.sqrt(np.repeat(bs*size,size))*abs(obs))
        self.ws=self.weight[self.idx_train]**2
        self.bt=self.batch_i[self.idx_train]
        self.denom=np.bincount(self.bt,self.ws,minlength=self.n)
        self.lengths=np.r_[0,np.cumsum(size)]
        self.bands=[(t.frequency>=300)&(t.frequency<=3000) for t in traces]
        self.near=[int(np.argmin(abs(np.log(t.frequency/1000)))) for t in traces]
        self.rs_lo=[];self.rs_hi=[];self.rs_fixed=[]
        for b in self.batches:
            n=f'measurement/{b}/Rs';v,l,h,_=self.layout.entries[n]
            self.rs_lo.append(l if n not in self.layout.fixed else v)
            self.rs_hi.append(h if n not in self.layout.fixed else v)
        self.rs_lo=np.array(self.rs_lo);self.rs_hi=np.array(self.rs_hi)
        keys={};self.geom=[];self.gi=[]
        for t in traces:
            key=(repr(t.geometry),t.frequency.tobytes())
            if key not in keys:
                keys[key]=len(self.geom)
                self.geom.append((t.geometry,t.frequency,U.prepare_mesh(t.geometry,self.options['mesh_step_um'])))
            self.gi.append(keys[key])

    def curves(self,par,step=None):
        preds=[U.spectrum(self.material,par,g,f,self.options,0.,mesh=mesh if step is None else U.prepare_mesh(g,step))[0]
               for g,f,mesh in self.geom]
        return np.concatenate([preds[j] for j in self.gi])

    def profiled_rs(self,z,anchors,rs_weight):
        raw=np.bincount(self.bt,(self.obs-z).real[self.idx_train]*self.ws,minlength=self.n)/self.denom
        if anchors is None or not rs_weight:
            return np.clip(raw,self.rs_lo,self.rs_hi)
        centre=np.clip(np.array(anchors),self.rs_lo,self.rs_hi)
        lo=self.rs_lo.copy();hi=np.clip(np.maximum(centre,raw),lo,self.rs_hi)
        for _ in range(40):
            mid=np.sqrt(lo*hi)
            slope=self.denom*(mid-raw)+rs_weight**2*np.log(mid/centre)/mid
            lo=np.where(slope<0,mid,lo);hi=np.where(slope<0,hi,mid)
        return np.sqrt(lo*hi)

    def metrics(self,par,rs,indices=None,reuse=None):
        z=(self.curves(par) if reuse is None else reuse)+np.array(rs)[self.batch_i]
        relative=(z-self.obs)/abs(self.obs)
        tr=[relative[self.lengths[i]:self.lengths[i+1]] for i in range(len(self.sz))]
        ids=self.trial if indices is None else indices
        band=[tr[i][self.bands[i]] for i in ids if self.bands[i].any()]
        jj=np.array([tr[i][self.near[i]] for i in ids])
        rms=lambda x:float(100*np.sqrt(np.mean(np.abs(x)**2)))
        def near(v,l,u):
            return l<u and min(np.log(v/l),np.log(u/v))<.01*np.log(u/l)
        return dict(
             full=float(100*np.sqrt(np.mean([np.mean(abs(tr[i])**2) for i in ids]))),
             band=float(100*np.sqrt(np.mean([np.mean(abs(r)**2) for r in band]))) if band else None,
             real905=rms(jj.real),imag905=rms(jj.imag),
             near_frequency_hz=[float(self.traces[i].frequency[self.near[i]]) for i in ids],
             sigma_i=1/par['rho_i'],sigma_e=1/par['rho_e'] if 'rho_e' in par else None,
             ratio=par['rho_i']/par['rho_e'] if 'rho_e' in par else None,
             material_bounds=[k for k,v in par.items() if k not in self.fixed and near(v,*self.spec[k][1:3])],
             rs_bounds=[b for b,v,l,h in zip(self.batches,rs,self.rs_lo,self.rs_hi) if near(v,l,h)],
             rs={b:float(v) for b,v in zip(self.batches,rs)})

    def mesh_error(self, candidate):
        p=candidate['parameters'];rs=np.array([candidate['rs'][b] for b in self.batches])[self.batch_i]
        coarse=self.curves(p)+rs;fine=self.curves(p,self.options['mesh_step_um']/2)+rs
        return float(100*np.max(abs(fine-coarse)/abs(coarse)))

    def ich_floor(self,film):
        if self.material!='ICH':return None
        lower=[];bad_near=0;bad_band=0;bad_real=0
        for t,j,msk in zip(self.traces,self.near,self.bands):
            mesh=U.prepare_mesh(t.geometry,self.options['mesh_step_um'])
            k=float(np.sum(mesh.axial[mesh.overlap_edges:]))
            if t.z.real[j]<k/film:bad_near+=1
            if msk.any() and np.any(t.z.real[msk]<k/film):bad_band+=1
            if msk.any() and np.any(t.z.real[msk]<=0):bad_real+=1
            good=msk&(t.z.real>0)
            if good.any():lower.append(float(np.max(k/t.z.real[good])))
        return dict(film_S_m=film,spectra=len(self.traces),below_axial_floor_near_1k=bad_near,
            below_axial_floor_in_band=bad_band,spectra_with_nonpositive_real_in_band=bad_real,
            necessary_band_sigma_S_m_range=[min(lower),max(lower)] if lower else [],
            interpretation='Necessary series-resistance limit for this geometry, not an estimated material conductivity.')

class Codec:
    def __init__(self,problem,ratio=0.):
        self.p=problem;self.ratio=ratio
        self.fixed=problem.fixed.copy()
        self.order=ratio>1 and 'rho_e' in problem.spec
        spec=problem.spec
        self.free=[k for k in spec if k not in self.fixed and (not self.order or k not in ('rho_e','rho_i'))]
        self.el=None;self.eh=None;self.il=None;self.ih=None;self.extra=[]
        lo=[np.log(spec[k][1]) for k in self.free];hi=[np.log(spec[k][2]) for k in self.free]
        if self.order:
            r=np.log(ratio)
            def sig(k):
                if k in self.fixed:return [-np.log(self.fixed[k])]*2
                return list(reversed([-np.log(a) for a in spec[k][1:3]]))
            self.el,self.eh=sig('rho_e');self.il,self.ih=sig('rho_i')
            if 'rho_e' not in self.fixed:
                self.el=max(self.el,self.il+r+1e-11)
                if not self.el<self.eh:raise ValueError('Electronic/ionic bounds are incompatible with the hard ratio.')
                self.extra.append('e');lo.append(self.el);hi.append(self.eh)
            if 'rho_i' not in self.fixed:
                if min(self.eh-r,self.ih)<=self.il:raise ValueError('No feasible ionic conductivity under the hard ratio.')
                self.extra.append('i');lo.append(0.);hi.append(1.)
            if 'rho_e' in self.fixed and 'rho_i' in self.fixed and self.el-self.il<r-1e-12:
                raise ValueError('Fixed electronic/ionic values violate the hard ratio.')
        self.lo=np.array(lo);self.hi=np.array(hi)
    def decode(self,x):
        p={**self.fixed,**dict(zip(self.free,np.exp(x[:len(self.free)]).tolist()))}
        if self.order:
            z=dict(zip(self.extra,x[len(self.free):]));le=z.get('e',self.el)
            li=self.il+z.get('i',0)*(min(self.ih,le-np.log(self.ratio))-self.il)
            p.update(rho_e=float(np.exp(-le)),rho_i=float(np.exp(-li)))
        return p
    def encode(self,par):
        z=[np.log(par.get(k,self.p.spec[k][0])) for k in self.free]
        if self.order:
            le=np.clip(-np.log(par.get('rho_e',self.p.spec['rho_e'][0])),self.el,self.eh)
            if 'e' in self.extra:z.append(le)
            if 'i' in self.extra:
                d=max(min(self.ih,le-np.log(self.ratio))-self.il,1e-10)
                z.append((-np.log(par.get('rho_i',self.p.spec['rho_i'][0]))-self.il)/d)
        x=np.asarray(z);eps=np.minimum(np.maximum(self.hi-self.lo,1e-14)*1e-7,1e-7)
        return np.clip(x,self.lo+eps,self.hi-eps)

def optimize(job):
    checkpoint()
    token=job['token'];held=job.get('held',0)
    key=(token,held)
    if key not in _CACHE or 'project' not in job:
        # Spawned workers may see batches from all twelve studies. The parent
        # supplies a prevalidated project and read-only Trace objects per task.
        _CACHE[key]=Dataset(job['project'],job['traces'],held)
        if len(_CACHE)>4: _CACHE.pop(next(iter(_CACHE)))
    problem=_CACHE[key];s=job['settings'];m=problem.k
    ratio=s[f'min_ratio_{m}'] if m!='ich' and job['constraint'] else 0.
    codec=Codec(problem,ratio)
    w=job.get('film_weight',0.)
    wr=job.get('rs_weight',0.);anchors=job.get('rs_anchor')
    regularize=wr>0 and anchors is not None
    def fun(x):
        checkpoint()
        par=codec.decode(x);y=problem.curves(par);rs=problem.profiled_rs(y,anchors,wr)
        diff=(y+rs[problem.batch_i]-problem.obs)[problem.idx_train]*problem.weight[problem.idx_train]
        r=np.r_[diff.real,diff.imag]
        if w and m=='ich':
            r=np.r_[r,w*np.log2(1/par['rho_i']/s['film_ich'])]
        elif w:
            i=1/par['rho_i'];e=1/par['rho_e']
            r=np.r_[r,w*np.log2(e/s['film_'+m]),
                w*max(0.,np.log2(s['ion_'+m+'_low']/i),np.log2(i/s['ion_'+m+'_high']))]
        if regularize:r=np.r_[r,wr*np.log(rs/np.clip(anchors,problem.rs_lo,problem.rs_hi))]
        return r
    x=codec.encode(job['start'])
    if len(x):
        fit=least_squares(fun,x,bounds=(codec.lo,codec.hi),x_scale='jac',ftol=3e-8,xtol=3e-8,gtol=3e-8,max_nfev=job['budget'])
        x,status,nfev,ss=fit.x,int(fit.status),int(fit.nfev),float(fit.fun@fit.fun)
    else:
        rr=fun(x);status,nfev,ss=1,1,float(rr@rr)
    p=codec.decode(x);z=problem.curves(p);rs=problem.profiled_rs(z,anchors,wr)
    rec=problem.metrics(p,rs,reuse=z)
    rec.update(parameters=p,nfev=nfev,status=status,objective=ss,label=job['label'],constraint=job['constraint'],
        film_weight=w,rs_weight=wr,holdout_channel=held)
    if held:
        rec['holdout']=problem.metrics(p,rs,problem.test,reuse=z)
    return rec
