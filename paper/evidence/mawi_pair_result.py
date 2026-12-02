"""Reconstruct the direct single-stream comparison in Table 7(c) from retained measurements."""
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
def check():
    data=json.loads((HERE/"mawi_pair.json").read_text(encoding="utf8"))
    rows=data["rounds"]
    assert len(rows)==10 and sum(row["order"][0]=="selected" for row in rows)==5
    assert all(row["order"]==(["selected","midpoint"] if i%2==0 else ["midpoint","selected"]) for i,row in enumerate(rows))
    assert data["output_differences"]==data["invalid_offsets"]==0
    assert data["G"]==16777216 and data["T"]==9000 and data["leaf_width"]==16
    assert data["sample_seed_frames"]==64 and data["splits"]==[8,8] and data["thresholds"]==[2.,3.,4.,5.]
    assert data["reference_offsets"]==[0,6,9,12,15]
    for k in range(4):
        first,last=data["reference_offsets"][k:k+2]
        rs=data["reference_runs"][first:last]
        assert rs[0][0]==0 and rs[-1][1]==data["G"] and all(a[1]==b[0] for a,b in zip(rs,rs[1:]))
    event={}
    for name in ("selected","midpoint"):
        work=data["work"][name]
        assert all(row[name]["level_counts"]==work["level_counts"] for row in rows)
        event[name]=[row[name]["stages_ms"]["total_ms"] for row in rows]
        device=statistics.median(event[name]); host=statistics.median(row[name]["host_ms"] for row in rows)
        assert host==data["summary"]["host_ms"][name] and device==data["summary"]["event_ms"][name]
        print(f"{name}: {device:.2f} event ms, {host:.2f} host ms,"
              f" {work['leaf_cells']} leaves, {work['leaf_queries']} leaf queries,"
              f" {work['leaf_frame_visits']:,} post-seed leaf frames")
    ratio=statistics.median(event["selected"])/statistics.median(event["midpoint"])
    wins=sum(y<x for x,y in zip(event["selected"],event["midpoint"],strict=True))
    assert ratio==data["summary"]["selected_over_midpoint"] and wins==data["summary"]["midpoint_wins"]
    print(f"Selected / midpoint median event latency {ratio:.2f}x; midpoint faster in {wins}/{len(rows)} matched blocks.")
if __name__=="__main__":check()
