"""Regenerate the historical 1.1 figures. Use draw_validation.py for the 1.2 comparison."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs/figures"
OUT.mkdir(exist_ok=True,parents=True)
inventory=json.loads((ROOT/"docs/parameters/inventory.json").read_text("utf-8"))
metrics=json.loads((ROOT/"results/comparison.json").read_text("utf-8"))
ink="#122e40"
muted="#415d70"
soft="#eff4f6"
rule="#c9d7dc"
teal="#006659"
mint="#e4f6ef"
blue="#26538a"
pale="#ebf1fc"
amber="#914310"
sand="#fff0dc"
purple="#684299"
lilac="#f4edff"
white="#ffffff"
W=1200
zh=False
def t(en,cn):return cn if zh else en

def font(px,bold):
    options=([r"C:/Windows/Fonts/msyhbd.ttc" if bold else r"C:/Windows/Fonts/msyh.ttc",
              "/System/Library/Fonts/PingFang.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"] if zh else
             [r"C:/Windows/Fonts/segoeuib.ttf" if bold else r"C:/Windows/Fonts/segoeui.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else
              "/System/Library/Fonts/Supplemental/Arial.ttf"])
    for p in options:
        if Path(p).exists():return FontProperties(fname=p,size=px*0.72)
    return FontProperties(family="DejaVu Sans",size=px*0.72,weight="bold" if bold else "regular")

def canvas(height):
    global fig,ax,H,texts
    H=height
    texts=[]
    fig=plt.figure(figsize=(W/100,H/100),dpi=100,facecolor=white)
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
    rect(1,1,W-2,H-2,white,rule,16)

def rect(x,y,w,h,bg=soft,ec='none',radius=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={radius}",
                                linewidth=1.1,facecolor=bg,edgecolor=ec))
def label(x,y,s,px=20,col=ink,b=False,ha='center',width=None):
    obj=ax.text(x,y,s,color=col,ha=ha,va='center',fontproperties=font(px,b),linespacing=1.28)
    texts.append((obj,width))
def line(x,y,u,v,c=muted,lw=1.6,ls='-'):
    ax.plot([x,u],[y,v],lw=lw,color=c,ls=ls,solid_capstyle='round')
def arrow(x,y,u,v,c=muted):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle="-|>",mutation_scale=14,
                                 shrinkA=0,shrinkB=0,lw=1.5,color=c))
def header(title,tag):
    label(32,39,title,28,ink,True,'left',880)
    label(W-32,39,tag,17,teal,True,'right',245)
    line(32,74,W-32,74,rule,1)
def save(name):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for obj,width in texts:
        bb=obj.get_window_extent(renderer)
        if width and bb.width>width:
            obj.set_fontsize(obj.get_fontsize()*width/bb.width*.985)
    fig.canvas.draw()
    for obj,width in texts:
        bb=obj.get_window_extent(renderer)
        if bb.x0<0 or bb.x1>W or bb.y0<0 or bb.y1>H:
            raise ValueError('Clipped label '+obj.get_text())
    fig.savefig(OUT/(name+('-zh' if zh else '-en')+'.png'),dpi=180,facecolor='white')
    plt.close(fig)

def architecture():
    canvas(824)
    header(t('One molecular graph, four estimates','从一个分子结构到四路预测'),t('PRECISION   /   1.1','精细模式   /   1.1'))
    rect(32,94,1136,71,ink)
    label(60,129,t('SMILES  →  scope checks  →  canonical graph','SMILES  →  检查适用范围  →  规范分子图'),23,white,True,'left',670)
    label(1140,129,t('3–70 heavy atoms   ·   net charge 0','3–70 个重原子   ·   净电荷 0'),19,'#b8e4dd',False,'right',390)
    colors=[(blue,pale),(teal,mint),(purple,lilac),(amber,sand)]
    reps=[('D   ·   121',t('2D descriptors','二维描述符')),('B   ·   2,048',t('Morgan bits, r = 2','Morgan 指纹，半径 2')),
          ('H   ·   2,048',t('CheMeleon, 2D','CheMeleon 二维图')),('R   ·   720',t('Monroe, 1 conformer','Monroe 单构象'))]
    branches=[('hybrid','CatBoost',t('D + 414 bits of B','D + B 中的 414 位'),t('Mean of 2 ensembles','两组提升树取均值')),
              ('spatial',t('Kernel regression','多核回归'),'D + B + R',t('6,096 reference rows','6,096 条参考记录')),
              ('fusion',t('Gated fusion','门控融合'),'D + H + R',t('2 seeds × 8 members','2 个种子 × 8 个成员')),
              ('tab3d','TabICLv2',t('37 D + PC(H) + PC(R)','37 维 D + 两组主成分'),t('85 columns · 16 passes','85 列输入 · 16 次推理'))]
    xs=[168,456,744,1032]
    for i,x in enumerate(xs):
        label(x,210,reps[i][0],24,ink,True)
        label(x,243,reps[i][1],19,muted,False,width=262)
        arrow(x,166,x,184)
        if i:line(x-144,199,x-144,253,rule,1)
    rect(32,274,1136,38,soft)
    label(600,293,t('Shared feature bank   ·   each branch selects the inputs listed below',
                       '共享特征池   ·   每个分支按下方所列组合取用特征'),18,muted,True)
    for x,(k,n,u,v),(col,fill) in zip(xs,branches,colors):
        arrow(x,313,x,339,col)
        rect(x-136,340,272,177,fill)
        label(x,370,n,24,col,True,width=252)
        label(x,409,u,19,ink,True,width=248)
        label(x,440,v,18,muted,width=252)
        line(x-112,463,x+112,463,col,.8)
        wt=inventory['continuation']['weights'][k]
        label(x,488,f"{k}  ×  {wt:.6f}",19,col,True,width=254)
        arrow(x,518,x,548,col)
    rect(32,550,1136,74,ink)
    label(600,587,t('Weighted mean in log space    →    predicted logS','在 logS 空间固定加权求和    →    预测点值'),25,white,True)
    arrow(387,624,387,655)
    rect(32,657,710,133,mint)
    label(57,686,t('Prediction interval','预测区间'),22,teal,True,'left')
    label(57,725,t('15 descriptors + similarity + estimate + branch SD and range','15 个描述符 + 相似度 + 点值 + 分支标准差与极差'),19,ink,False,'left',655)
    label(57,760,t('19 inputs  →  scale trees  →  half-width = 2.436738 × scale','19 维输入  →  误差尺度树  →  半宽 = 2.436738 × 误差尺度'),19,ink,True,'left',657)
    rect(762,657,406,133,soft)
    label(785,686,t('Separate reference lookup','独立的近邻查询'),22,ink,True,'left')
    label(785,725,t('B  →  Tanimoto  →  top 3 neighbors','B  →  Tanimoto  →  3 个近邻'),19,ink,False,'left',360)
    label(785,760,t('Maximum similarity enters the scale.','最高相似度进入误差尺度模型。'),18,muted,False,'left',362)
    arrow(762,726,743,726,teal)
    save('architecture')

def neural():
    canvas(876)
    header(t('Inside one fusion network','单个融合网络的内部结构'),t('2 SEEDS   /   8 MEMBERS EACH','2 个种子   /   每个 8 成员'))
    rect(32,96,1136,71,soft)
    label(600,118,t('2,889 inputs     =     121 descriptors   +   2,048 CheMeleon   +   720 Monroe',
                     '2,889 维输入     =     121 个描述符   +   2,048 维 CheMeleon   +   720 维 Monroe'),22,ink,True)
    label(600,148,t('Frozen normalization  ·  clip standardized values to [−4, 4]','沿用原版归一化统计量，标准化值截断到 [−4, 4]'),17,muted)
    arrow(302,167,302,191,blue);arrow(890,167,890,191,teal)
    rect(32,193,541,470,pale);rect(594,193,574,470,mint)
    label(302,224,t('Shared trunk   ·   850,256 parameters','共享主干   ·   850,256 个参数'),23,blue,True,width=515)
    label(881,224,t('Gated correction   ·   +82,945','门控校正   ·   新增 82,945 个参数'),23,teal,True,width=550)
    label(302,267,t('Block gains   D × 2.5   H × 0.58   R × 1','分块缩放   D × 2.5   H × 0.58   R × 1'),19,ink,True)
    for i,(dim,drop) in enumerate([('2,889 → 256',.18),('256 → 192',.15),('192 → 128',.10)]):
        y=306+i*85
        arrow(302,y-22,302,y-3,blue)
        rect(62,y,481,62,white)
        label(82,y+31,dim,22,blue,True,'left')
        label(524,y+31,f'SiLU   ·   dropout {drop:.2f}',18,ink,False,'right')
    arrow(302,539,302,561,blue)
    rect(62,563,481,77,white)
    label(302,584,t('Eight member-specific linear readouts','8 个成员各自线性读出'),20,ink,True)
    label(302,616,t('+ shared trend from four raw descriptors','加上 4 个原始描述符给出的共享线性趋势'),18,muted)
    for x,s,t2 in [(744,'D   121 → 80','a'),(1018,'R   720 → 80','b')]:
        rect(x-123,260,246,62,white)
        label(x,291,s+'   ·   '+t2,21,teal,True)
        arrow(x,323,x,347,teal)
    rect(621,349,520,69,white)
    label(881,369,t('80 feature-wise gates','80 个逐维门控系数'),20,ink,True)
    label(881,399,'g = sigmoid(Linear([a, b]))    ·    160 → 80',19,teal)
    arrow(881,418,881,440,teal)
    rect(621,441,520,78,white)
    label(881,464,'a × g + b × (1 − g)',22,teal,True)
    label(881,498,'SiLU   ·   dropout 0.15   ·   80 → 32   ·   SiLU',19,ink)
    arrow(881,520,881,542,teal)
    rect(621,544,520,96,white)
    label(881,570,t('32 → 1   ·   zero-initialized output','32 → 1   ·   输出层从零初始化'),20,ink,True)
    label(881,613,t('δ = 3 tanh(u / 3)   ·   broadcast to 8 members','δ = 3 tanh(u / 3)   ·   加到全部 8 个成员'),19,teal,True)
    for x,col in [(302,blue),(881,teal)]:arrow(x,664,x,695,col)
    rect(32,697,1136,82,ink)
    label(600,722,t('Add the correction, then average members and seeds','主干输出加校正项，再对成员和种子求均值'),23,white,True)
    label(600,756,t('8 outputs per seed   →   2 seed means   →   1 fusion estimate   ×   0.241408',
                     '每个种子 8 个输出   →   2 个种子均值   →   1 个融合预测值   ×   0.241408'),19,'#bfebe0')
    label(600,825,t('The ±3 bound applies to the correction alone. Dropout is disabled at inference.',
                     '±3 只限制门控校正项。推理时关闭所有 dropout。'),19,muted)
    save('fusion')

def evidence():
    canvas(668)
    header(t('How much did the error change?','续训后误差改变了多少？'),t('EPA S2   /   PAIRED MAE','EPA S2   /   配对 MAE'))
    label(32,105,t('Negative values favor 1.1. Lines show 95% paired scaffold bootstrap intervals.',
                   '负值表示 1.1 的误差更小。线段为按骨架配对重采样得到的 95% 区间。'),20,muted,False,'left')
    def xx(v):return 464+(v+.12)*675/.18
    for v in [-.12,-.09,-.06,-.03,0,.03,.06]:
        line(xx(v),180,xx(v),560,ink if v==0 else rule,1.5 if v==0 else 1)
        label(xx(v),584,f'{v:+.2f}' if v else '0',17,muted)
    label(34,155,t('Subset','子集'),18,muted,True,'left')
    label(316,155,'n',18,muted,True)
    label(398,155,t('Δ MAE','MAE 差'),18,muted,True)
    label(800,155,t('1.1 minus 1.0    /    logS','1.1 减去 1.0    /    logS'),19,ink,True)
    for i,(key,txt) in enumerate([('all',t('All holdouts','全部留出分子')),('novel',t('Unseen scaffolds','训练未见骨架')),
        ('familiar',t('Familiar scaffolds','训练已见骨架')),('never_in_old_panels',t('Absent from all prior panels','全部旧分区未见骨架')),
        ('lower_uncertainty',t('Lower predicted error scale','较低误差尺度')),('higher_uncertainty',t('Higher predicted error scale','较高误差尺度'))]):
        m=metrics[key];y=209+64*i;v=m['delta'];lo,hi=m['interval']
        assert -.12<=lo<v<hi<=.06
        c=teal if i<4 else amber
        line(32,y+31,1162,y+31,rule,.65)
        label(34,y,txt,19,ink,i==0,'left',250)
        label(316,y,str(m['n']),19,ink)
        label(398,y,f'{v:+.3f}',19,c,True)
        line(xx(lo),y,xx(hi),y,c,2.8)
        for d in (hi,lo):line(xx(d),y-7,xx(d),y+7,c,2)
        ax.scatter(xx(v),y,s=85,marker="o" if i<4 else "s",color=c,zorder=3)
    label(32,628,t('5,000 resamples per subset. Groups overlap across rows. The two 186-molecule subsets differ.',
                   '每行重采样 5,000 次。各子集可能重叠，两个样本数为 186 的子集并非同一组分子。'),18,muted,False,'left',1120)
    save('paired')

def continuation():
    canvas(680)
    header(t('Continuing the same model','同一个模型如何续训'),t('DEVELOPMENT   /   n = 260','开发集   /   260 个分子'))
    boxes=[
        (t('Original checkpoints','原始检查点'),t('2 networks · 4,923 fit rows','2 个网络 · 4,923 条原拟合记录'),pale,blue),
        (t('12 updates per epoch','每轮更新 12 次'),t('1,173 new + 1,536 replay','1,173 条新样本 + 1,536 条回放'),soft,ink),
        (t('Keep one snapshot','保留一个检查点'),t('Minimize MAE + 0.2 × RMSE','最小化 MAE + 0.2 × RMSE'),mint,teal)]
    for i,(a,b,colour,fg) in enumerate(boxes):
        x=32+i*392
        rect(x,96,352,86,colour)
        label(x+176,120,a,21,fg,True,width=325)
        label(x+176,155,b,18,muted,width=330)
        if i<2:arrow(x+353,139,x+389,139)
    with open(ROOT/'docs/parameters/continuation.csv',encoding='utf-8') as fp:
        traces=list(csv.DictReader(fp))
    label(33,222,t('Validation MAE in logS','开发集 MAE，单位为 logS'),20,ink,True,'left')
    def px(i):return 105+(i-1)*910/35
    def py(m):return 266+267*(.710-m)/.030
    for v in [.680,.685,.690,.695,.700,.705,.710]:
        line(105,py(v),1016,py(v),rule,1)
        label(90,py(v),f'{v:.3f}',17,muted,False,'right')
    for k in [1,6,12,18,24,30,36]:
        label(px(k),560,str(k),17,muted)
    for key,col,mark,style,name in [('plain',blue,'s','--',t('Plain','普通续训')),('gated',teal,'o','-',t('Gated','门控续训'))]:
        r=[v for v in traces if v['run']==key]
        x=[px(int(a['epoch'])) for a in r]
        y=[py(float(a['dev_mae'])) for a in r]
        ax.plot(x,y,color=col,lw=2.6,ls=style)
        i=next(j for j,a in enumerate(r) if a['selected']=='1')
        ax.scatter(x[i],y[i],s=100,color=col,marker=mark,zorder=3)
        label(x[i],y[i]-28,t(f'Epoch {i+1}',f'第 {i+1} 轮'),18,col,True)
        label(1042,y[-1]-4,name,19,col,True,'left')
        label(1042,y[-1]+21,f"{float(r[-1]['dev_mae']):.4f}",17,muted,False,'left')
    label(565,590,t('Epoch','训练轮次'),17,muted)
    label(33,638,t('Markers show checkpoint selection. The other three branches stay at 1.0 for this comparison.',
                    '标记表示选中的检查点。比较这两条训练曲线时，其余三个分支均保持 1.0 状态。'),18,muted,False,'left',1120)
    save('continuation')

def encoders():
    canvas(745)
    header(t('The same molecule through two graph encoders','同一分子经过两种图编码器'),t('COUMARIN   /   C9H6O2','香豆素   /   C9H6O2'))
    items=[
       ('CheMeleon   ·   2D',pale,blue,[
         (t('11 atoms   ·   12 bonds','11 个原子   ·   12 条键'),t('11 × 72 nodes   +   24 × 14 directed bonds','11 × 72 原子特征   +   24 × 14 有向键')),
         (t('Directed edge initialization','有向边初始化'),t('Source atom + bond   ·   86 → 2,048','源原子 + 键   ·   86 → 2,048')),
         (t('5 updates with shared weights','共享权重迭代 5 次'),t('Sum incoming states, remove reverse edge','聚合入边状态，扣除反向边')),
         (t('Read out each atom','逐原子读出'),t('72 + 2,048 → 2,048   ·   ReLU','72 + 2,048 → 2,048   ·   ReLU')),
         (t('Mean over atoms   →   2,048','原子均值池化   →   2,048'),t('8,714,240 parameters','8,714,240 个参数'))]),
       ('Monroe   ·   3D',mint,teal,[
         (t('17 atoms with explicit H','显式加氢后 17 个原子'),t('17 × 3 coordinates   ·   36 × 4 edge codes','17 × 3 坐标   ·   36 × 4 边编码')),
         (t('One force-field conformer','单个力场构象'),t('8 scalar + 11 categorical fields per atom','每个原子 8 个标量 + 11 个类别字段')),
         (t('Structure and distance encoding','结构与距离编码'),t('16 random-walk steps   ·   32 radial bases','16 步随机游走   ·   32 个径向基函数')),
         (t('10 GRIT blocks   ·   10 heads','10 层 GRIT   ·   10 个注意力头'),t('720 hidden channels   ·   stereo edges enabled','隐藏宽度 720   ·   启用立体边')),
         (t('Graph readout   →   720','图级读出   →   720'),t('58,641,357 encoder parameters','58,641,357 个编码器参数'))])]
    for i,(title,fill,col,rows) in enumerate(items):
        x=30+i*582
        rect(x,96,558,553,fill)
        label(x+279,130,title,24,col,True)
        for j,(a,b) in enumerate(rows):
            y=162+j*99
            rect(x+24,y,510,76,white if j<4 else col)
            label(x+279,y+22,a,21,col if j<4 else white,True,width=484)
            label(x+279,y+53,b,18,muted if j<4 else white,width=480)
            if j<4:arrow(x+279,y+77,x+279,y+97,col)
    label(600,696,t('Both vectors enter fusion. Each also supplies 24 principal components to the context model.',
                   '两个向量都进入融合网络，并分别向上下文模型提供 24 个主成分。'),19,muted,width=1120)
    save('encoders')

if __name__=='__main__':
    for zh in (False,True):
        for fn in [architecture,neural,evidence,continuation,encoders]:fn()
