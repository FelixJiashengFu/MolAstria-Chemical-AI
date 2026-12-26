"""Self-contained validation report. No molecular test rows, assay labels, or web dependencies."""
from chart import *
def build(info):
    from threshold import summarize
    info['screening']=summarize()
    rows=info['panels']
    def p(x):return f'{100*x:.1f}%'
    def f(x):return '—' if x is None else f'{x:.3f}'
    def txt(n):return '—' if n is None else str(n)
    modes={'auto':'综合水相','water':'常规水相','buffer':'近中性缓冲液','intrinsic':'本征 S₀','kinetic':'动力学'}
    def table(headers,vals,caption):
        return ('<div class="scroll" tabindex="0"><table><caption>'+caption+'</caption><thead><tr>'+''.join(
            '<th scope="col">'+escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
            '<tr><th scope="row">'+escape(str(v[0]))+'</th>'+''.join('<td>'+escape(str(t))+'</td>' for t in v[1:])+'</tr>' for v in vals)+'</tbody></table></div>')
    metrics=table(['面板','终点','条数 / 结构数','1.2 MAE','1.3 MAE','95% 差值区间','RMSE','R²','偏差','误差 > 2'],
        [[r['name'],modes[r['endpoint']],f"{r['n']} / {r['unique_keys']}",f(r['mae12']),f(r['mae13']),
          f"{num(r['ci_low'])} 至 {num(r['ci_high'])}",f(r['rmse13']),f(r['r213']),num(r['bias13']),
          f"{r['over212']} → {r['over213']}"] for r in rows],
        '表 1　各终点的点预测。RMSE、R²、偏差为 1.3 数值。箭头表示 1.2 至 1.3。')
    intervals=table(['面板','1.2 覆盖','1.3 覆盖','1.2 宽度','1.3 宽度','1.2 区间分数','1.3 区间分数'],
        [[r['name'],p(r['coverage12']),p(r['coverage13']),f(r['width12']),f(r['width13']),f(r['interval_score12']),f(r['interval_score13'])] for r in rows],
        '表 2　目标覆盖率为 90%。宽度和区间分数以 logS 为单位，区间分数越小越好。')
    low=table(['面板','条数','1.2 MAE','1.3 MAE','1.2 偏差','1.3 偏差'],[[r['name'],r['tail_n13'],f(r['tail_mae12']),f(r['tail_mae13']),
             num(r['tail_bias12']),num(r['tail_bias13'])] for r in rows],
        '表 3　实测 logS ≤ −6 的分子。偏差定义为预测减实测，正值表示高估。')
    support=table(['面板','条数','1.2','1.3 专用','1.3 校正','校正后覆盖','校正后宽度'],[[r['name'],r['n'],f(r['mae12']),f(r['raw13_mae']),f(r['mae13']),
        p(r['coverage13']),f(r['width13'])] for r in rows if r['endpoint']=='intrinsic'],'表 4　仅用结构估计本征溶解度，列出 MAE 和区间指标。')
    la=table(['面板','本地实测','待评估','原 MAE','校准 MAE','原覆盖','校准覆盖','原宽度','校准宽度'],
        [[NAMES[ORDER.index(r['panel'])],r['n_ref'],r['n_score'],f(float(r['base_mae'])),f(float(r['local_mae'])),p(float(r['base_coverage'])),p(float(r['local_coverage'])),
          f(float(r['base_width'])),f(float(r['local_width']))] for r in info['local']],
        '表 5　模拟拥有同一来源的实测表，校准样本与评估样本按骨架隔离。')
    lim=table(['条件','关系','条数','1.2 违反','1.3 违反','1.2 平均越界量','1.3 平均越界量'],
        [[{'buffer':'缓冲液','kinetic':'动力学','solution':'文献水相'}[a['task']],'低于上限' if a['relation']=='<' else '高于下限',a['n'],
             a['contradictions'],b['contradictions'],f(float(a['mean_violation'])),f(float(b['mean_violation']))] for a,b in zip(info['limits'][::2],info['limits'][1::2])],
        '表 6　619 条仅有检测上下限的记录。越界量按全部记录平均，无越界时计零。')
    mobile=['<h2>平均误差的变化</h2><small>横线为 95% 差值区间，竖线表示零差异。左侧为改善，右侧为上升。单位为 logS。</small>']
    for r in rows:
        color='#006d63' if r['ci_high']<0 else ('#9f461f' if r['ci_low']>0 else '#50667d')
        def x(t):return 50+t*220
        tag={'new':'新留出','legacy':'历史','followup':'回测'}[r['evidence']]
        mobile.append(f'''<article><div><b>{r["name"]}</b><span>{r["n"]:,} 条 · {tag}</span></div>
        <div><span>{f(r["mae12"])} → {f(r["mae13"])}</span><strong style="color:{color}">{num(r["delta"])}</strong></div>
        <div class="axis" aria-hidden="true"><i style="left:{x(r["ci_low"])}%;width:{x(r["ci_high"])-x(r["ci_low"])}%;background:{color}"></i>
        <u style="left:{x(r["delta"])}%;background:{color}"></u></div>
        <small>95% 区间　{num(r["ci_low"])} 至 {num(r["ci_high"])}</small></article>''')
    markup=(BASE/'template.html').read_text('utf8')
    markup=markup.replace('@@mini@@',''.join(mobile))
    screen=table(['版本','目标 mg/L','高于','低于','包含目标','方向错误','排序 ρ'],[
        [r['model'],r['threshold_mg_L'],r['above'],r['below'],r['overlaps'],r['above_but_lower']+r['below_but_met'],f(r['spearman_logS'])]
        for r in info['screening'] if r['panel']=='biogen'],'Biogen · pH 6.8 在三个目标浓度下的区间判别')
    markup=markup.replace('@@screen@@',screen)
    replay=''
    if (PUB/'reproduction.csv').is_file():
        with (PUB/'reproduction.csv').open(encoding='utf-8-sig') as file:
            repeated=list(csv.DictReader(file))
        replay='<details><summary>查看独立复跑的 12 组结果</summary>'+table(
            ['面板','条数','首次 MAE','重训 MAE','首次覆盖','重训覆盖','首次宽度','重训宽度'],
            [[r['name'],r['n'],f(float(r['primary_mae'])),f(float(r['retrained_mae'])),
              p(float(r['primary_coverage'])),p(float(r['retrained_coverage'])),f(float(r['primary_width'])),f(float(r['retrained_width']))]
             for r in repeated],'表 7　同一台电脑上从独立目录重新训练。两次运行使用相同的样本划分和随机种子。')+'</details>'
    markup=markup.replace('@@replay@@',replay)
    for k,v in dict(forest=forest(rows),metrics=metrics,intervals=intervals,low=low,support=support,lab=la,limits=lim,
                    payload=json.dumps(info,ensure_ascii=False,allow_nan=False).replace('</','<\\/'),
                    options=''.join(f'<option value="{i}">{r["name"]}</option>' for i,r in enumerate(rows))).items():
        markup=markup.replace('@@'+k+'@@',v)
    assert '@@' not in markup
    (APP/'results/report-1.3.html').write_text(markup,encoding='utf8')
    (DEST/'MolAstria-1.3-Report.html').write_text(markup,encoding='utf8')
if __name__=='__main__':build(prepare())
