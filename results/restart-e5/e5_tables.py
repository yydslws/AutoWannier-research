"""Produce shareable tables and the E5 trade-off plot from streamed results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = []
for line in Path("e5a_window.txt").read_text().splitlines():
    m,s,arm,*values = line.split()
    energy,omega,metric,optical,ef2 = map(float,values)
    rows.append(dict(material=m,shell=int(s),model=arm,
                     reference="atom-center" if m in ("MoS2","GaS") else "OpenMX-first-moment",
                     all_meV=energy*1000,Ef2_meV=ef2*1000,
                     omega_pct=omega*100 if m!="graphene" else None,
                     tr_g_pct=metric*100,optical_pct=optical*100))
assert len(rows)==len({(r['material'],r['shell'],r['model']) for r in rows})==64
def save(name,records):
    with open(name,"w") as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
save("e5a.csv",rows)
diagnostics=[]
for line in Path("e5c_final.jsonl").read_text().splitlines():
    x=json.loads(line)
    n=x["n"]
    eig=np.array(x["spectrum"])
    width=n+int(np.argmax(eig[n-1:n+6]-eig[n:n+7]))
    diagnostics.append(dict(material=x["material"],n=n,archive_width=x["archived"],
                            max_semicore_weight=x["max_semicore_weight"],density_gap_width=width,projection_count=n,fixed_plus2=n+2,
                            **{f"sigma_plus{i}":v for i,v in enumerate(x["sigma"])}))
save("e5c.csv",diagnostics)
plt.rcParams.update({"font.family":"serif","xtick.direction":"in","ytick.direction":"in"})
fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
for ax,col,title in zip(axes,("omega_pct","tr_g_pct","optical_pct"),("Berry curvature","Quantum metric trace","Optical strength")):
    for arm,color in zip(("B0","D1","C1o","C1n"),("#6A4C93","#D651A0","#348C8E","#E39825")):
        for src,mark in (("OpenMX-first-moment","o"),("atom-center","x")):
            subset=[r for r in rows if r["model"]==arm and r[col] and r["reference"]==src]
            ax.scatter([r["all_meV"] for r in subset],[r[col] for r in subset],s=15,alpha=.7,
                       color=color,marker=mark,label=arm if mark=="o" else None)
    ax.set(xscale="log",yscale="log",title=title,xlabel="All-target energy RMS (meV)")
    ax.grid(True,ls=":",alpha=.3)
axes[0].set_ylabel("Relative RMS error (%)")
axes[-1].legend()
fig.suptitle("Dev8, two radii per material   •   circles: OpenMX   ×: atom-center reference")
fig.savefig("e5a.png",dpi=300)
