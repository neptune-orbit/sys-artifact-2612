"""Verify the externally dated first-alert query from stored runs, or repeat it on a GPU."""
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from study_paths import HERE,artifact_root,hourly_map

ROOT=artifact_root()

def summarize(runs,offsets,ids,grid,first,stop):
    coarse={n:np.rint(np.linspace(0,len(grid)-1,n)).astype(np.int64) for n in (1024,)}
    counters={str(n):{"fine_nonempty":0,"coarse_nonempty":0,"empty_on_coarse":0,"wholly_missed_runs":0} for n in coarse}
    cases=[]
    for j,identity in enumerate(ids):
        for k,kappa in enumerate((2,3,4,5)):
            group=4*j+k
            rows=runs[offsets[group]:offsets[group+1]]
            assert rows[0,0]==0 and rows[-1,1]==len(grid) and np.array_equal(rows[1:,0],rows[:-1,1])
            frames=rows[:,2]//3
            selected=rows[(frames>=first)&(frames<stop)]
            spans=[]
            for a,b,_ in selected:
                if spans and spans[-1][1]==a:spans[-1][1]=int(b)
                else:spans.append([int(a),int(b)])
            for n,indices in coarse.items():
                sampled=frames[np.searchsorted(rows[:,1],indices,side="right")]
                found=bool(np.any((sampled>=first)&(sampled<stop)))
                rec=counters[str(n)]
                rec["fine_nonempty"]+=int(bool(spans))
                rec["coarse_nonempty"]+=int(found)
                rec["empty_on_coarse"]+=int(bool(spans) and not found)
                rec["wholly_missed_runs"]+=sum(int(np.searchsorted(indices,b)==np.searchsorted(indices,a)) for a,b in spans)
                if n==1024 and spans and not found:
                    cases.append({"institution":int(identity),"kappa":kappa,"gain_index_runs":spans,
                                  "in_window_fine_gains":sum(b-a for a,b in spans)})
    return {"B":len(ids),"queries_by_institution_and_threshold":4*len(ids),
            "counts":counters,"coarse_empty_examples_1024":cases}


def check():
    record=json.loads((HERE/"may_replay.json").read_text(encoding="utf8"))
    with np.load(hourly_map(),allow_pickle=False) as f:grid=f["gains"]
    with np.load(ROOT/"data/cesnet26_may_hourly.npz",allow_pickle=False) as data, np.load(HERE/"may_replay_runs.npz",allow_pickle=False) as maps:
        for w in ("end_exclusive","end_inclusive"):
            key=w
            ids=data[key+"_ids"]; x=data[key+"_x"]; epoch=data[key+"_utc"]
            assert x.shape==(len(ids),len(epoch)) and np.isfinite(x).all() and np.all(np.diff(epoch)==3600)
            start=232
            actual=summarize(maps[key+"_runs"],maps[key+"_offsets"],ids,grid,start,len(epoch))
            assert actual==record["windows"][w],w
            m=actual["counts"]["1024"]
            print(f"{w}: {len(ids)} institutions, {m['fine_nonempty']} fine-grid nonempty, "
                  f"{m['coarse_nonempty']} coarse-grid nonempty, {m['empty_on_coarse']} fine-only pairs.")
        example=record["example"]
        key="end_exclusive"
        ids=data[key+"_ids"];offsets=maps[key+"_offsets"]
        j=4*int(np.flatnonzero(ids==example["anonymous_institution"])[0])
        rows=maps[key+"_runs"][offsets[j]:offsets[j+1]]
        left,right=example["grid_interval"]
        fine=rows[np.searchsorted(rows[:,1],np.arange(left,right),side="right"),2]//3
        assert np.all(fine==example["first_frame"]) and right-left==28 and example["kappa"]==2
        assert int(data[key+"_utc"][int(fine[0])])==int(datetime.fromisoformat(example["local_first_alert"]).timestamp())
        coarse=np.rint(np.linspace(0,len(grid)-1,1024)).astype(np.int64)
        at=int(np.searchsorted(coarse,left))
        adjacent=coarse[at-1:at+1]
        assert adjacent.tolist()==example["adjacent_coarse_indices"] and adjacent[0]<left<right<=adjacent[1]
        assert (rows[np.searchsorted(rows[:,1],adjacent,side="right"),2]//3).tolist()==example["adjacent_coarse_first_frames"]
        sets=[{(v["institution"],v["kappa"]) for v in record["windows"][w]["coarse_empty_examples_1024"]}
              for w in ("end_exclusive","end_inclusive")]
        assert sets[0]==sets[1] and len(sets[0])==23 and len({i for i,k in sets[0]})==20


def repeat(phase,destination):
    import cupy as cp
    sys.path.insert(0,str(ROOT/"src/py"))
    from gpu_runners import ZScoreGpuEngine
    z=ZScoreGpuEngine();summary={}
    with np.load(hourly_map(),allow_pickle=False) as f:grid=f["gains"]
    subset=np.rint(np.linspace(0,len(grid)-1,1024)).astype(np.int64)
    with np.load(ROOT/"data/cesnet26_may_hourly.npz",allow_pickle=False) as data, np.load(HERE/"may_replay_runs.npz",allow_pickle=False) as saved:
        for key in ("end_exclusive","end_inclusive"):
            phase.write_text("dated_"+key,encoding="ascii")
            x=data[key+"_x"];ids=data[key+"_ids"];b,t=x.shape
            xd,gd=cp.asarray(x),cp.asarray(grid);md=cp.asarray(x.max(axis=1));mult=cp.asarray([2.,3.,4.,5.])
            floor=cp.full(b,1e-6,dtype=cp.float64);mu,m2,start=z.compute_batched_seeds_gpu(xd,b,t,True,64)
            coarse=z.run_batched_unpruned_oracle(xd,gd[subset],mult,mu,m2,floor,b,t,len(subset),start,64)
            ref=z.run_batched_unpruned_oracle(xd,gd,mult,mu,m2,floor,b,t,len(grid),start,64)
            shared=z.run_batched_shared(xd,gd,mult,md,mu,m2,floor,b,t,len(grid),start,64,bin_stride=256,
                                        splits=(4,4,4),axis_mode="serial",envelope_mode="affine0")
            assert bool(cp.all(coarse["dense_dev"]==ref["dense_dev"][:,subset,:]).item())
            for field in ("runs","offsets"):
                assert np.array_equal(shared[field],ref[field]) and np.array_equal(ref[field],saved[key+"_"+field])
            summary[key]=summarize(ref["runs"],ref["offsets"],ids,grid,232,t)
            del coarse,ref,shared
    assert summary==json.loads((HERE/"may_replay.json").read_text(encoding="utf8"))["windows"]
    destination.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    phase.write_text("complete",encoding="ascii")

if __name__=="__main__":
    if len(sys.argv)==1:check()
    else:repeat(*map(Path,sys.argv[1:]))
