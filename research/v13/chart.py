"""Accessible paired contrasts for screen reading. The SVG embeds exact plotted values."""
from summary_data import *
from html import escape
EN=['Biogen · pH 6.8','ChEMBL · kinetic','ChEMBL · intrinsic','QsarDB · intrinsic','AstraZeneca','Recent papers','SolCbio3','EPA S2','New water set','AqSolDBc','OChem','BigSolDB']
def num(x):return ('−' if x<0 else '+')+f'{abs(x):.3f}'
def forest(rows,en=False):
    W,H=1080,685
    body=[]
    def add(x,y,text,size=15,color='#183a3c',align='start',weight=500):
        body.append(f'<text x="{x:.1f}" y="{y}" text-anchor="{align}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(str(text))}</text>')
    def line(x,y,x2,y2,color='#c5d6d5',width=1,dash=''):
        body.append(f'<line x1="{x:.1f}" y1="{y}" x2="{x2:.1f}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')
    title='Paired change in mean absolute error' if en else '同一批分子，平均绝对误差改变了多少？'
    desc=('1.3 minus 1.2 in logS. Negative values favor 1.3. Bars are 95% scaffold bootstrap intervals.' if en else
          '1.3 减去 1.2，单位为 logS。负值表示误差减小，横线为按分子骨架重采样的 95% 区间。')
    add(22,34,title,23,weight=700)
    add(22,60,desc,15,'#425d5e')
    pos=lambda d:649+964*d
    body.append('<rect x="0" y="77" width="1080" height="35" fill="#e8f1ef"/>')
    for name,x,align in [('Dataset' if en else '面板',23,'start'),('N',257,'end'),('1.2',333,'end'),('1.3',404,'end'),
            ('Lower error' if en else '误差下降',435,'start'),('Higher error' if en else '误差上升',858,'end'),
            ('Δ MAE',953,'end'),('95% interval' if en else '95% 区间',1022,'middle')]:
        add(x,100,name,14,'#284949',align,600)
    for v in [-.2,-.1,0,.1,.2]:
        x=pos(v)
        line(x,112,x,600,'#547574' if v==0 else '#d0dedd',1.5 if v==0 else 1,'' if v==0 else '3 3')
        add(x,619,'0' if v==0 else f'{v:+.1f}'.replace('-','−'),13,'#43605f','middle')
    for j,r in enumerate(rows):
        y=133+j*40
        lower,upper,delta=[r[k] for k in ('ci_low','ci_high','delta')]
        assert -.218<lower<upper<.218
        col='#006d63' if upper<0 else ('#9f461f' if lower>0 else '#50667d')
        tag='◆' if r['evidence']=='new' else ('†' if r['evidence']=='followup' else '')
        name=(EN[j] if en else r['name'])
        body.append('<g><title>'+escape(name+f" | N {r['n']}, MAE {r['mae12']:.6f} → {r['mae13']:.6f}, Δ {delta:+.6f} [{lower:+.6f}, {upper:+.6f}]")+'</title>')
        add(22,y+5,name+(' '+tag if tag else ''),14,'#153e3e','start',600)
        add(257,y+5,f"{r['n']:,}",14,'#455e5d','end')
        add(333,y+5,f"{r['mae12']:.3f}",15,'#4f6364','end')
        add(404,y+5,f"{r['mae13']:.3f}",15,'#143a3a','end',700)
        line(pos(lower),y,pos(upper),y,col,2.5)
        for v in [lower,upper]:line(pos(v),y-5,pos(v),y+5,col,2)
        if lower<=0<=upper:
            body.append(f'<circle cx="{pos(delta):.1f}" cy="{y}" r="5" fill="white" stroke="{col}" stroke-width="2.5"/>')
        else:body.append(f'<rect x="{pos(delta)-5:.1f}" y="{y-5}" width="10" height="10" fill="{col}"/>')
        add(953,y+5,num(delta),15,col,'end',700)
        add(1020,y-1,num(lower),13,'#354e50','middle')
        add(1020,y+14,num(upper),13,'#354e50','middle')
        line(20,y+20,1060,y+20,'#d8e4e1')
        body.append('</g>')
    add(22,646,('◆ Newly held out    † Rechecked after S₀ adaptation    Unmarked rows are legacy panels.' if en else
                '◆ 新留出　　† 本征模型调整后的回测　　未标记为历史面板。空心圆表示区间含 0，实心方块表示区间不含 0。'),14,'#385654')
    add(22,670,('10,000 resamples. Open circles include zero. Filled squares exclude zero. Different endpoints and panels are not pooled.' if en else
                '按骨架成组配对重采样 10,000 次。不同面板可能包含相同分子，不合并汇总。1.3 按实验类型选取输出。'),14,'#385654')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="heading desc" '
        'font-family="Segoe UI,Microsoft YaHei UI,PingFang SC,sans-serif" style="font-variant-numeric:tabular-nums">'
        +f'<title id="heading">{title}</title><desc id="desc">{desc}</desc><rect width="100%" height="100%" fill="#fff"/>'
        +''.join(body)+'</svg>')
if __name__=='__main__':
    info=prepare()
    for en in (False,True):
        (PUB/('comparison.en.svg' if en else 'comparison.zh-CN.svg')).write_text(forest(info['panels'],en),encoding='utf8')
