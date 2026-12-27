"""Draw the paper's data figures from runs/v2/results.json and demo/data/demo.json. Called by build.py.

Text stays text in these files: Typst sets it in the paper's typeface.
"""
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("svg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT, REPO = HERE / "figures", HERE.parent
d = json.loads((REPO / "runs/v2/results.json").read_text())
plt.rcParams.update({"svg.hashsalt":"night-shift","svg.fonttype":"none","font.family":"New Computer Modern","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
 "axes.linewidth":.6,"axes.edgecolor":"#777","xtick.major.width":.5,"ytick.major.width":.5,"xtick.color":"#333","ytick.color":"#333","xtick.major.size":2.5,"ytick.major.size":2.5,"axes.labelsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5})
O,B,K,G="#1d4f91","#eb6834","#1baf7a","#8b97a4"; INK="#222"
W=3.35
def save(f,n): f.savefig(OUT/f"{n}.svg",transparent=True,metadata={"Date":None}); plt.close(f)

# 1 example window
w=json.loads((REPO/"demo/data/demo.json").read_text())["windows"][0]; on=w["attack_start"]
END=on+144-1 # data/frozen/attacks.csv: 22.04 A303 lasts 144 seconds
f,ax=plt.subplots(3,1,figsize=(W,2.35),sharex=True,gridspec_kw=dict(height_ratios=[.6,1.3,1],hspace=.28,left=.13,right=.965,top=.93,bottom=.15))
for a,s in zip(ax,w["series"]):
    a.plot(range(300),s["values"],color=O,lw=1); a.axvspan(on,END,color=B,alpha=.09,lw=0); a.axvline(on,color=B,lw=.9,ls=(0,(3,2)))
    a.set_xlim(0,299); a.text(3,1.0,s["role"],transform=a.get_xaxis_transform(),fontsize=7.5,color=INK,va="bottom")
ax[0].set_ylim(470,481); ax[0].set_yticks([475])
ax[0].text(on+3,1.0,f"attack begins, second {on}",transform=ax[0].get_xaxis_transform(),fontsize=7.5,va="bottom",color=INK)
ax[2].set_xlabel("second of the window"); ax[2].set_xticks([0,60,120,180,240,299]); ax[2].set_xticklabels(["0","60","120","180","240","300"])
save(f,"example")

# 3 health
f,a=plt.subplots(figsize=(W,1.95)); f.subplots_adjust(left=.155,right=.985,top=.96,bottom=.2)
for k,v in d["training"]["separation"].items(): a.plot([x/1000 for x,_ in v],[y for _,y in v],color=O,lw=.6,alpha=.45)
a.axhline(.3,color=B,lw=1,ls=(0,(4,2))); a.text(15.4,.32,"warning level, 0.30",ha="right",fontsize=7.5,color=INK)
a.annotate("lowest reading, 0.537",(.5,.537),(2.2,.44),fontsize=7.5,color=INK,arrowprops=dict(arrowstyle="-",lw=.5,color="#666"))
a.set_ylim(0,1); a.set_xlim(0,15.5); a.set_xlabel("training updates (thousands)"); a.set_ylabel("encoder separation"); a.set_yticks([0,.25,.5,.75,1]); a.set_yticklabels(["0","0.25","0.50","0.75","1"])
save(f,"health")

# 4 swap
sw=d["held_out"]["swap"]["main"]; rec=d["held_out"]["recordings"]
names=[r["recording"].replace("/hai-test","/test").replace("/"," ")+f" ({r['events']})" for r in rec]+["Weighted (110)"]
real=sw["real"]+[d["held_out"]["systems"]["main"]["ap"]]; swp=sw["swapped"]+[sw["swapped_ap"]]
f,a=plt.subplots(figsize=(W,2.3)); f.subplots_adjust(left=.285,right=.975,top=.9,bottom=.165)
y=[7.4-i for i in range(7)]+[0]
for yy,r,s in zip(y,real,swp):
    a.plot([s,r],[yy,yy],color="#c7d0da",lw=1.4,zorder=1)
    a.scatter([r],[yy],s=24,color=O,zorder=3); a.scatter([s],[yy],s=22,facecolor="white",edgecolor=G,lw=1.2,zorder=3)
a.text(real[-1]+.03,0,f"{real[-1]:.3f}",va="center",fontsize=7.5); a.text(swp[-1]+.035,.42,f"{swp[-1]:.3f}",va="center",ha="center",fontsize=7.5)
a.axhline(.7,color="#ccc",lw=.5); a.set_yticks(y); a.set_yticklabels(names); a.tick_params(axis="y",length=0); a.spines["left"].set_visible(False)
a.set_xlim(0,1); a.set_ylim(-.5,7.9); a.set_xlabel("average precision"); a.xaxis.grid(True,color="#eee",lw=.5); a.set_axisbelow(True)
a.scatter([.02],[8.5],s=22,facecolor="white",edgecolor=G,lw=1.2,clip_on=False); a.text(.05,8.5,"swapped curves",va="center",fontsize=7.5)
a.scatter([.5],[8.5],s=24,color=O,clip_on=False); a.text(.53,8.5,"real curves",va="center",fontsize=7.5)
save(f,"swap")

# 5 tradeoff
X=d["historical"]["tradeoff"]
f,a=plt.subplots(figsize=(W,2.25)); f.subplots_adjust(left=.13,right=.985,top=.97,bottom=.18)
for k,c,ls,l,m in(("main",O,"-","Night Shift","o"),("matched_hgb",B,"-","Gradient boosting","s"),("matched_rocket",K,(0,(4,1.5)),"MiniRocket","^")):
    a.step([p[0] for p in X[k]],[p[2] for p in X[k]],where="post",color=c,lw=1.4,ls=ls,label=l)
    s=d["historical"]["systems"][k]["1pct"]; a.scatter([s["false_alarms"]],[s["events_found"]],s=26,color=c,marker=m,edgecolor="white",lw=.7,zorder=5)
a.axvline(14,color="#666",lw=.7,ls=(0,(2,2))); a.text(14.4,2,"limit, 14",fontsize=7.5,color=INK)
a.set_xlim(0,40); a.set_ylim(0,57); a.set_yticks([0,14,28,42,56]); a.set_xlabel("false alarms allowed (of 1,454 normal examples)"); a.set_ylabel("attacks found (of 56)")
a.legend(frameon=False,fontsize=7.5,loc="lower right",bbox_to_anchor=(1,.12),handlelength=1.8)
save(f,"tradeoff")
