"""Build the two monochrome validation charts from aggregate, frozen scores."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT=Path(__file__).resolve().parents[1]
DATA=json.loads((ROOT/'results/paired.json').read_text('utf-8'))
KEYS=['recent','az','water','epa_test','aq_test','aq_ochem','aq_bigsol','aq_cbio']
EN=['ChEMBL · 2023 onward','AstraZeneca · pH 7.4','New pure water','EPA S2','AqSolDBc','OChem','BigSolDB 2.1','SolCbio3 · intrinsic']
ZH=['ChEMBL · 2023 年起','阿斯利康 · pH 7.4','新增纯水','EPA S2','AqSolDBc','OChem','BigSolDB 2.1','SolCbio3 · 本征溶解度']

def draw(zh):
    choose=lambda en,cn:cn if zh else en
    fig=plt.figure(figsize=(12,6.2),dpi=146,facecolor='white')
    ax=fig.add_axes((0,0,1,1),xlim=(0,1200),ylim=(620,0))
    ax.axis('off')
    fonts={f.name for f in fm.fontManager.ttflist}
    family=next((x for x in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','SimHei'] if x in fonts),'DejaVu Sans') if zh else 'DejaVu Sans'
    def txt(x,y,value,size=11,bold=False,align='left',color='#151515'):
        ax.text(x,y,value,fontsize=size,fontfamily=family,weight='bold' if bold else 'normal',
                va='center',ha=align,color=color)
    def line(x,y,a,b,col='#bbb',width=.7,ls='-'):
        ax.plot([x,a],[y,b],color=col,lw=width,linestyle=ls,solid_capstyle='butt')
    txt(24,31,choose('Aqueous solubility on eight evaluation panels','水相溶解度 · 八组配对评估'),18,True)
    txt(1176,30,'MolAstria   /   1.1 → 1.2',12,True,'right')
    line(24,61,1176,61,'#161616',1.3)
    txt(24,85,choose('Evaluation panel','评估分组'),11,True)
    txt(304,85,'n',11,True,'right')
    txt(399,85,'MAE 1.1',11,True,'right')
    txt(497,85,'MAE 1.2',11,True,'right')
    txt(728,85,choose('MAE change (logS)','MAE 变化（logS）'),11,True,'center')
    txt(1176,85,choose('Change  [95% CI]','变化量  [95% 区间]'),11,True,'right')
    line(24,107,1176,107)
    pos=lambda x:542+(x+.25)/.40*372
    for t in [-.25,-.2,-.15,-.1,-.05,0,.05,.1,.15]:
        x=pos(t)
        line(x,110,x,495,'#151515' if t==0 else '#dddddd',1 if t==0 else .6,'--' if t==0 else '-')
        txt(x,514,'0' if t==0 else f'{t:+.2f}',9,False,'center')
    for i,key in enumerate(KEYS):
        m=DATA[key];y=132+47*i
        txt(24,y,(ZH if zh else EN)[i],11,i<3)
        txt(304,y,f"{m['n']:,}",11,False,'right')
        txt(399,y,f"{m['v11']['mae']:.4f}",11,False,'right')
        txt(497,y,f"{m['v12']['mae']:.4f}",11,True,'right')
        ci=m['scaffold_ci'];lo=ci['lo'];hi=ci['hi'];v=m['change']
        line(pos(lo),y,pos(hi),y,'#181818',1.4)
        for t in (lo,hi):line(pos(t),y-5,pos(t),y+5,'#181818',1.3)
        ax.scatter([pos(v)],[y],s=49,c='#161616' if hi<0 or lo>0 else 'white',edgecolors='black',linewidths=1.3,zorder=3)
        txt(1176,y,f'{v:+.4f}  [{lo:+.4f}, {hi:+.4f}]',10.6,False,'right')
        if i==2:line(24,y+23,1176,y+23)
    line(24,541,1176,541)
    txt(24,564,choose('Negative values indicate lower error in 1.2. Hollow markers indicate intervals that include zero.',
                     '差值为 1.2 减 1.1，负值表示误差降低。空心点表示区间包含零。'),11,True)
    txt(24,593,choose('Paired bootstrap by scaffold, 10,000 draws. Panels can overlap. SolCbio3 tests a different endpoint.',
                     '按分子骨架配对重采样 10,000 次。不同分组可能重叠。SolCbio3 用于检验不同的测量终点。'),10.4,color='#434343')
    fig.savefig(ROOT/'docs/figures'/('validation-1.2-'+('zh' if zh else 'en')+'.png'),dpi=146,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    draw(False)
    draw(True)
