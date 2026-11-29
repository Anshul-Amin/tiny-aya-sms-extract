import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#888","xtick.color":"#444","ytick.color":"#444","axes.labelcolor":"#222"})
BLUE="#257de0"; GRAY="#b9b9b9"; INK="#222"; MUTE="#666"
fig,(a,b)=plt.subplots(1,2,figsize=(3.3,1.95),gridspec_kw={"width_ratios":[1.05,1],"wspace":0.42})
# (a) size vs accuracy, GPU, unseen formats
xs=[6.7,3.9,2.5]; ys=[88.7,86.7,73.7]; names=["16-bit (full)","8-bit","4-bit"]
a.plot(xs,ys,color=BLUE,lw=2,marker="o",ms=5,mec="white",mew=1,zorder=3)
offs=[(-1,-9,"left","top"),(0,7,"center","bottom"),(-4,0,"right","center")]
for x,y,n,(dx,dy,ha,va) in zip(xs,ys,names,offs):
    a.annotate(f"{n}\n{y}%",(x,y),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,fontsize=6.5,color=INK,linespacing=1.1)
a.set_xlim(7.3,2.0); a.set_ylim(60,95)
a.set_xticks([6.7,3.9,2.5]); a.set_xticklabels(["6.7","3.9","2.5"])
a.set_xlabel("Model size (GB)"); a.set_ylabel("Exact match (%)")
a.set_title("(a) Shrinking the model",fontsize=7.5,loc="left",color=INK,pad=4)
a.grid(axis="y",color="#e6e6e6",lw=0.6); a.set_axisbelow(True)
# (b) which 4 layers stay at full precision in the 4-bit model (dot plot, no zero baseline needed)
labels=["none","random","circuit"]; vals=[73.7,68.7,75.3]; cols=[GRAY,GRAY,BLUE]
P=[0,1.25,2.5]
for i,(v,c) in zip(P,zip(vals,cols)):
    b.plot([i],[v],marker="o",ms=7,color=c,mec="white",mew=1,zorder=3)
    b.text(i,v+1.6,f"{v}",ha="center",va="bottom",fontsize=7,color=INK)
b.annotate("",xy=(2.3,75.0),xytext=(1.42,69.2),arrowprops=dict(arrowstyle="->",color=INK,lw=0.9))
b.text(2.0,69.6,"+6.6",fontsize=7.5,color=INK,ha="left",weight="bold")
b.set_xticks(P); b.set_xticklabels(labels,fontsize=6.6); b.set_xlim(-0.6,3.1)
b.set_xlabel("Layers kept at 16-bit\n(4-bit model)")
b.set_ylim(60,95)
b.set_title("(b) Which layers to protect",fontsize=7.5,loc="left",color=INK,pad=4)
b.grid(axis="y",color="#e6e6e6",lw=0.6); b.set_axisbelow(True)
for ax in (a,b): ax.tick_params(length=2)
fig.savefig("paper/quant_size_acc.pdf",bbox_inches="tight",pad_inches=0.02)
