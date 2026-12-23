"""Aggregate full-sequence scores, paired changes and reproducibility checks."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from .ablate import ABLATION
from .simple import SIMPLE
from .validate import OUT, CACHE, METHODS, NEW, np, records

METRICS = ("CD_x1000", "MCFE", "extent_percent")
PAIRS = [("B","manual"), ("B","head20"), ("head20","head20_free"),
         ("manual","manual_safe"), ("head20","head_safe"), ("head20_free","head_cross_safe"),
         ("manual_safe","half_local"), ("half_local","half_cross"),
         ("half_local","adaptive_local"), ("adaptive_local","adaptive_cross"),
         ("half_cross","adaptive_cross")]
EXTRA_PAIRS = [("no_half","manual_safe"), ("no_quad","manual_safe"),
               ("manual_safe","tangent_gain"), ("manual_safe","normal_gain"),
               ("tangent_gain","half_local"), ("normal_gain","half_local")]
SIMPLE_PAIRS = [("no_quad","t5_gain"), ("no_quad","t5_cross"),
                ("t5_gain","t5_gain_cross"), ("t5_cross","t5_gain_cross"),
                ("t5_gain","tangent_gain"), ("t5_gain_cross","half_cross")]


def write(dest,rows):
    with dest.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_one(job):
    (key,position,item,_),extra,simple=job
    name=key+".npz"
    with np.load(OUT/"scores"/name) as z:
        assert str(z["frame"])==key and tuple(z["methods"])==METHODS
        cd,extent,mcfe,mask=z["cd"],z["extent"],z["mcfe"],z["mask"]
        drift=z["center_drift"].max()
        if extra:
            with np.load(OUT/"ablation"/name) as a:
                assert str(a["frame"])==key and tuple(a["methods"])==ABLATION
                cd=np.r_[cd,a["cd"]]
                extent=np.r_[extent,a["extent"]]
                error=a["errors"]
            if simple:
                with np.load(OUT/"simple"/name) as s:
                    assert str(s["frame"])==key and tuple(s["methods"])==SIMPLE
                    cd=np.r_[cd,s["cd"]]
                    extent=np.r_[extent,s["extent"]]
                    error=np.concatenate((error,s["errors"]))
            common = mask & np.isfinite(error).all((0,1))
            if not np.array_equal(common,mask):
                # Recompute original methods on the same new valid sites.
                with np.load(CACHE/"scores"/name) as b, np.load(CACHE/"radius"/name) as e:
                    assert str(b["frame"])==str(e["frame"])==key
                    older=np.concatenate((b["errors"][[0,2,4]],e["extra_errors"][-1:],z["errors"]))
                assert np.array_equal(np.isfinite(older).all((0,1)),mask)
                mcfe=older[:,:,common].mean((1,2))
            mcfe=np.r_[mcfe,error[:,:,common].mean((1,2))]
            mask=common
    assert mask.sum()>=717
    return (dict(group=item["sequence_id"],frame=key,sites=int(mask.sum()),previous50=int(position%20==0),
                 missing=int(int(item["components_without_input"])>0)),np.column_stack((cd,mcfe,extent)),drift)


def run(extra,simple=False):
    extra=extra or simple
    dst=OUT/("final" if simple else "all" if extra else "main")
    dst.mkdir(exist_ok=True)
    methods=METHODS+(ABLATION if extra else ())+(SIMPLE if simple else ())
    with ThreadPoolExecutor(4) as pool:
        frames= list(pool.map(load_one,((r,extra,simple) for r in records())))
    info=[a for a,_,_ in frames]
    y=np.stack([v for _,v,_ in frames])
    assert y.shape==(810,len(methods),3) and np.isfinite(y).all()
    assert len({r["frame"] for r in info})==810
    groups=np.array([r["group"] for r in info])
    prev=np.array([r["previous50"] for r in info],bool)
    missing=np.array([r["missing"] for r in info],bool)
    sites=np.array([r["sites"] for r in info])
    assert prev.sum()==50 and missing.sum()==104
    write(dst/"by_frame.csv",[dict(**meta,method=m,**dict(zip(METRICS,vals[j])))
                               for meta,vals,_ in frames for j,m in enumerate(methods)])
    summary,seq,paired=[],[],[]
    for subset,mask in (("all",np.ones(810,bool)),("other760",~prev),("previous50",prev),
                        ("complete706",~missing),("missing104",missing)):
        seqs=np.unique(groups[mask])
        slices=[mask & (groups==s) for s in seqs]
        per=np.stack([y[idx].mean(0) for idx in slices])
        mean=per.mean(0)
        order=np.argsort(mean[:,0],kind="stable")
        for rank,j in enumerate(order,1):
            summary.append(dict(subset=subset,method=methods[j],rank_CD=rank,frames=int(mask.sum()),
                                sequences=len(seqs),sites=int(sites[mask].sum()),min_sites=int(sites[mask].min()),
                                **dict(zip(METRICS,mean[j]))))
            for s,g in enumerate(seqs):
                seq.append(dict(subset=subset,group=g,method=methods[j],frames=int(slices[s].sum()),
                                **dict(zip(METRICS,per[s,j]))))
        if subset=="all":
            selected=methods[order[0]]
            pairs=PAIRS+(EXTRA_PAIRS if extra else [])+(SIMPLE_PAIRS if simple else [])
            pairs=list(dict.fromkeys(pairs+[(a,b) for a in ("B","head20","head20_radius")
                                               for b in methods[4:] if a!=b]))
            print("Full validation, ranked only by CD")
            for j in order:
                print(methods[j],*[round(v,9) for v in mean[j]])
        draws=np.random.default_rng(42).integers(0,len(seqs),size=(10000,len(seqs)))
        for left,right in pairs:
            i,j=methods.index(left),methods.index(right)
            d=y[mask,j]-y[mask,i]
            ds=per[:,j]-per[:,i]
            lo,hi=np.percentile(ds[draws].mean(1),[2.5,97.5],axis=0)
            for k,metric in enumerate(METRICS):
                paired.append(dict(subset=subset,before=left,after=right,metric=metric,
                                   baseline=mean[i,k],result=mean[j,k],delta=mean[j,k]-mean[i,k],
                                   relative_pct=100*(mean[j,k]/mean[i,k]-1),
                                   better=int((d[:,k]<0).sum()),equal=int((d[:,k]==0).sum()),
                                   worse=int((d[:,k]>0).sum()),sequences_better=int((ds[:,k]<0).sum()),
                                   median_delta=np.median(d[:,k]),bootstrap_low=lo[k],bootstrap_high=hi[k],
                                   all_three_better=int((d<0).all(1).sum())))
    write(dst/"summary.csv",summary)
    write(dst/"by_sequence.csv",seq)
    write(dst/"paired.csv",paired)
    meta=dict(split="val",frames=len(info),sequence_weighting="equal",methods=methods,
              rule="lowest mean validation CD_x1000",selected=selected,
              sites=int(sites.sum()),min_sites=int(sites.min()),max_guarded_center_drift=max(t[2] for t in frames))
    check=OUT/"crosscheck_cd.csv"
    if check.is_file():
        with check.open(encoding="utf-8") as f:
            independent={r["frame"]:[float(r[m]) for m in NEW] for r in csv.DictReader(f)}
        other=np.array([independent[row["frame"]] for row in info])
        meta["max_abs_mean_difference_vs_independent_cd"]=float(abs(other.mean(0)-y[:,4:4+len(NEW),0].mean(0)).max())
    print(meta)
    (dst/"selection.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--include-ablations",action="store_true")
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    run(args.include_ablations,args.final)
