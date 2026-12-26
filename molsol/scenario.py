"""Ideal monoprotic pH scenario. The model does not infer pKa or ionization class."""
import math

def _finite(value,label):
    try:n=float(value)
    except (TypeError,ValueError):raise ValueError(label+' must be numeric') from None
    if isinstance(value,bool) or not math.isfinite(n):raise ValueError(label+' must be finite')
    return n

def screening_target(row,mg_l):
    amount=_finite(mg_l,'target mg/L')
    if amount<=0:raise ValueError('Target must be positive.')
    target_log=math.log10(amount)-3-math.log10(row['molar_mass'])
    state=('above' if row['lower90']>target_log else
           'below' if row['upper90']<target_log else 'overlaps')
    return dict(target_mg_L=amount,target_logS=target_log,interval_vs_target=state)

def check_conditions(*,kind,pka,ph,pka_span=0.):
    if kind not in ('acid','base'):raise ValueError('请选择单元酸或单元碱。')
    pka,ph,span=(_finite(v,s) for v,s in ((pka,'pKa'),(ph,'pH'),(pka_span,'pKa span')))
    if not 0<=ph<=14:raise ValueError('pH 必须在 0 到 14 之间。')
    if span<0 or pka-span< -10 or pka+span>24:raise ValueError('pKa 及上下浮动需在 −10 到 24 之间，浮动幅度不能为负。')
    return pka,ph,span

def ph_scenario(row,*,kind,pka,ph,pka_span=0.):
    """Return an idealized shift and a sensitivity range, not a newly calibrated interval."""
    if row.get('endpoint')!='intrinsic' or 'error' in row:raise ValueError('本征溶解度预测成功后才能进行 pH 推演。')
    pka,ph,span=check_conditions(kind=kind,pka=pka,ph=ph,pka_span=pka_span)
    exponent=(1 if kind=='acid' else -1)*(ph-pka)
    def shift(x):return math.log1p(10.**x)/math.log(10.)
    delta=shift(exponent)
    val=row['logS']+delta
    lo=row['lower90']+shift(exponent-span)
    hi=row['upper90']+shift(exponent+span)
    extreme=val>math.log10(1500/row['molar_mass'])
    notes=['仅适用于单元酸或单元碱的理想平衡，碱需输入共轭酸的 pKa。忽略盐析、活度、聚集和固相变化。',
           '范围由 S₀ 预测区间和给定的 pKa 范围传播得到，未经 pH 实验校准。']
    if extreme:notes.append('公式外推到极高浓度，不能据此判断实际可达浓度。')
    return dict(ionization=kind,pKa=pka,pKa_span=span,pH=ph,delta_logS=delta,ideal_logS=val,
                sensitivity_low=lo,sensitivity_high=hi,extreme_extrapolation=extreme,
                ideal_mg_L=None if extreme else 10.**val*row['molar_mass']*1000,notes=notes)
