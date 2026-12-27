"""CLI and strict, non-overwriting spreadsheet I/O."""
import os, sys, json, argparse, csv, math
from pathlib import Path

def read_csv(source):
    with Path(source).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        lookup={k.strip().lower():k for k in (reader.fieldnames or [])}
        if 'smiles' not in lookup:raise ValueError('CSV 需要 SMILES 列。')
        data=[(str(row.get(lookup.get('id')) or i),str(row.get(lookup['smiles']) or ''))
              for i,row in enumerate(reader,1)]
    if not data:raise ValueError('CSV 中没有分子记录。')
    return data

def sheet_safe(v):
    if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):return "'"+v
    return v

FIELDS=['id','input','canonical','model_version','mode','device','logS','lower90','upper90','mol_L','mg_L',
        'molar_mass','max_tanimoto','in_training','known_scaffold','scaffold','forcefield',
        'conformer_seed','parent_logS','transfer_weight','calibration_group','nearest_smiles','nearest_logS','nearest_source','nearest_line',
        'nearest_activity_ids','nearest_assays','nearest_pH','nearest_unit_review','warnings','error','message',
        'endpoint','endpoint_label','in_endpoint_fit','calibration_n','error_scale','model_spread',
        'nearest_measurement','nearest_reference_ids','target_mg_L','target_logS','interval_vs_target',
        'ionization','pKa','pKa_span','pH','delta_logS','ideal_logS','sensitivity_low','sensitivity_high',
        'extreme_extrapolation','ideal_mg_L','scenario_notes','intrinsic_method','intrinsic_support',
        'intrinsic_direct_logS','intrinsic_direct_lower90','intrinsic_direct_upper90','intrinsic_transfer_logS','paired_offset',
        'melting_point_C','neutral_logP','gse_logS','assisted_logS','assisted_lower90','assisted_upper90',
        'assisted_mg_L','assisted_calibration_n','input_model','assisted_notes',
        'local_status','local_logS','local_lower90','local_upper90','local_n_offset','local_n_interval',
        'local_offset','local_width_factor','local_interval_vs_target','transfer_shift','transfer_estimate']

SCREEN_FIELDS=['id','input','canonical','model_version','endpoint','assay_id','medium','nominal_dose_uM','molar_mass',
    'p_ge_1_mg_L','p_ge_10_mg_L','p_ge_30_mg_L','protocol_ceiling_mg_L','probability_n','probability_disagreement',
    'response_index','q','q_lower90','q_upper90','clipped_uM','clipped_lower90_uM','clipped_upper90_uM',
    'calibration_n','max_tanimoto','nearest_pubchem_cid','in_training','in_endpoint_fit','known_scaffold',
    'device','warnings','error','message']
CURVE_FIELDS=['id','input','canonical','model_version','endpoint','temperature_C','method','delta_logS','logS',
    'lower90','upper90','mol_L','mg_L','molar_mass','anchor_supplied','reference_kind','reference_C','reference_logS',
    'second_C','second_logS','slope','population_slope','calibration_n','in_temperature_fit','extreme','exploratory',
    'device','warnings','error','message']

def write_experiment_csv(path,ids,rows,fields):
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for i,row in zip(ids,rows,strict=True):
            item=dict(row,id=i,warnings=' '.join(row.get('warnings',())))
            for point in item.get('points',[{}]):
                writer.writerow({k:sheet_safe(point.get(k,item.get(k,''))) for k in fields})

def write_csv(path,ids,rows):
    rows=list(rows)
    kinds={r.get('endpoint') for r in rows}
    if kinds=={'screen74'}:return write_experiment_csv(path,ids,rows,SCREEN_FIELDS)
    if kinds=={'temperature'}:return write_experiment_csv(path,ids,rows,CURVE_FIELDS)
    if kinds.intersection({'screen74','temperature'}):raise ValueError('请将筛选和温度结果分开导出。')
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for i,r in zip(ids,rows,strict=True):
            nearest=r.get('neighbors',[{}])[0]
            row={k:r.get(k,'') for k in FIELDS}
            if 'scenario' in r:
                scenario=r['scenario']
                row.update({k:v for k,v in scenario.items() if k in FIELDS})
                row['scenario_notes']=' '.join(scenario['notes'])
            if 'assisted' in r:
                assisted=r['assisted']
                row.update({k:v for k,v in assisted.items() if k in FIELDS and k!='calibration_n'})
                row['assisted_calibration_n']=assisted['calibration_n']
                row['assisted_notes']=' '.join(assisted['notes'])
            row['nearest_measurement']=nearest.get('measurement','')
            row['nearest_reference_ids']=nearest.get('reference_ids','')
            row.update(id=i,warnings=' '.join(r.get('warnings',[])),nearest_smiles=nearest.get('smiles',''),
                       nearest_source=nearest.get('source',''),nearest_line='' if 'activity_ids' in nearest else nearest.get('line',''),
                       nearest_activity_ids=nearest.get('activity_ids',''),nearest_assays=nearest.get('assays',''),
                       nearest_pH=nearest.get('pH',''),nearest_unit_review=nearest.get('unit_review',''),
                       nearest_logS=nearest.get('logS',''))
            writer.writerow({k:sheet_safe(val) for k,val in row.items()})

def main():
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description='MolAstria Chemical AI / aqueous logS screening')
    grp=p.add_mutually_exclusive_group(required=True)
    grp.add_argument('--smiles',nargs='+')
    grp.add_argument('--csv',type=Path)
    p.add_argument('--out',type=Path,help='Create a new CSV, never overwrite an existing file')
    p.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    p.add_argument('--mode',choices=['graph','fast','compact','precision'])
    p.add_argument('--endpoint',choices=['auto','water','literature','buffer','intrinsic','kinetic','all','screen74'],default='auto',
                   help='all returns the conventional logS endpoints. screen74 requests the separate pH 7.4 screen.')
    p.add_argument('--screen-74',action='store_true',help='Alias for --endpoint screen74')
    p.add_argument('--temperature-c',type=float,nargs='+',help='Exploratory water curve at one or more temperatures from 10 to 60 C')
    p.add_argument('--reference-c',type=float,help='Temperature of a measured reference, default 25 C')
    p.add_argument('--reference-logs',type=float,help='Measured log10(mol/L) for a single molecule at the reference temperature')
    p.add_argument('--second-c',type=float,help='Optional second measurement, at least 10 C from the first')
    p.add_argument('--second-logs',type=float,help='Second measured log10(mol/L) under the same conditions')
    p.add_argument('--target-mg-l',type=float,help='Compare an interval with this positive screening threshold')
    p.add_argument('--calibration',type=Path,help='Local measured SMILES,observed_logS table for the chosen endpoint')
    p.add_argument('--ionization',choices=['acid','base'],help='Ideal monoprotic pH scenario, single molecule only')
    p.add_argument('--pka',type=float,help='Supply the conjugate acid pKa for a base')
    p.add_argument('--pka-span',type=float,help='Optional plus/minus range for the supplied pKa')
    p.add_argument('--ph',type=float)
    p.add_argument('--mp-c',type=float,help='Optional measured melting point in Celsius. Requires --logp.')
    p.add_argument('--logp',type=float,help='Neutral octanol/water logP, not logD. Requires --mp-c.')
    revisions=p.add_mutually_exclusive_group()
    revisions.add_argument('--original',action='store_true',help='Use the v1.0 checkpoint before continuation')
    revisions.add_argument('--version',choices=['1.0','1.1','1.2','1.3','1.4'],help='Default graph 1.4. Legacy fast mode uses 1.0.')
    args=p.parse_args()
    if args.original:args.version='1.0'
    if not args.mode:args.mode='graph' if args.version in (None,'1.3','1.4') else 'precision'
    if args.version is None:args.version={'graph':'1.4','fast':'1.0'}.get(args.mode,'1.2')
    if (args.mode=='graph')!=(args.version in ('1.3','1.4')):p.error('1.3 和 1.4 使用 graph 模式，其他模式请指定旧版。')
    if args.screen_74:
        if args.endpoint not in ('auto','screen74'):p.error('筛选任务不支持同时指定其他终点。')
        args.endpoint='screen74'
    curve=args.temperature_c is not None
    if args.version!='1.4' and (args.endpoint in ('screen74','literature') or curve):
        p.error('该功能需要 1.4 模型。')
    if args.endpoint=='screen74' or curve:
        if args.calibration or args.target_mg_l is not None:p.error('筛选和温度任务使用独立的校准与输出。')
    if curve and args.endpoint not in ('auto','water'):p.error('温度曲线只适用于纯水趋势。')
    references=any(v is not None for v in (args.reference_c,args.reference_logs,args.second_c,args.second_logs))
    if references and (not curve or args.csv or len(args.smiles)!=1 or args.reference_logs is None):
        p.error('每组实测参考值需要一个 SMILES、--temperature-c 和 --reference-logs。')
    conditions_t=dict(reference_c=25. if args.reference_c is None else args.reference_c,
                      reference_logs=args.reference_logs,second_c=args.second_c,second_logs=args.second_logs)
    if curve:
        from .temperature import check_temperatures,check_pair
        try:
            _,ref,obs=check_temperatures(args.temperature_c,conditions_t['reference_c'],args.reference_logs)
            check_pair(ref,obs,args.second_c,args.second_logs)
        except ValueError as e:p.error(str(e))
    if args.mode=='compact' and args.version!='1.2':p.error('轻量模式仅适用于 1.2。')
    if args.mode!='graph' and args.endpoint!='auto':p.error('指定测量终点需要 graph 模式。')
    if args.calibration and (args.mode!='graph' or args.endpoint=='all'):
        p.error('本地校准需要选择一个常规测量类型。')
    if args.target_mg_l is not None and not (math.isfinite(args.target_mg_l) and args.target_mg_l>0):
        p.error('目标浓度必须是大于零的有限数。')
    use_ph=any(v is not None for v in (args.ionization,args.pka,args.ph,args.pka_span))
    use_lab=args.mp_c is not None or args.logp is not None
    if use_lab:
        if args.csv or len(args.smiles)!=1 or args.endpoint!='intrinsic':
            p.error('附加熔点和 logP 时请选择 --endpoint intrinsic 并输入一个分子。')
        if None in (args.mp_c,args.logp):p.error('需要同时输入 --mp-c 和 --logp。')
        from .assisted import LabPredictor,check_inputs
        try:check_inputs(args.mp_c,args.logp)
        except ValueError as exc:p.error(str(exc))
    if use_ph:
        if args.csv or len(args.smiles)!=1 or args.endpoint!='intrinsic':p.error('pH 推演仅支持 --endpoint intrinsic 下的单个分子。')
        if None in (args.ionization,args.pka,args.ph):p.error('请同时输入 --ionization、--pka 和 --ph。')
        from .scenario import ph_scenario,check_conditions
        conditions=dict(kind=args.ionization,pka=args.pka,ph=args.ph,pka_span=args.pka_span or 0.)
        try:check_conditions(**conditions)
        except ValueError as exc:p.error(str(exc))
    if args.out and args.out.exists():p.error('输出文件已存在，请另选名称。')
    try:
        pairs=read_csv(args.csv) if args.csv else list(enumerate(args.smiles,1))
        from .predict import Predictor
        model=Predictor(args.device,continuation='1.0' if args.original or args.mode=='fast' else args.version)
        adapter=None
        if args.calibration:
            from .local_calibration import LocalCalibration
            adapter=LocalCalibration.from_csv(args.calibration,model,args.endpoint)
        ids,smi=zip(*pairs)
        if curve:
            rows=model.temperature_many(smi,args.temperature_c,**conditions_t)
        elif args.endpoint=='all':
            profiles=model.predict_profiles(smi)
            ids,rows=zip(*[(i,row) for i,profile in zip(ids,profiles) for row in profile.values()])
        else:
            rows=model.predict_many(smi,args.mode,endpoint=args.endpoint)
        for row in rows:
            if 'error' in row:continue
            if use_ph:row['scenario']=ph_scenario(row,**conditions)
            if use_lab:
                row['assisted']=LabPredictor().estimate(row,mp_c=args.mp_c,logp=args.logp)
                row['assisted']['notes'].append('SolCbio3 历史面板中目标 90% 区间只覆盖 75.7%。')
            if args.target_mg_l is not None:
                from .scenario import screening_target
                row.update(screening_target(row,args.target_mg_l))
        if adapter is not None:rows=[adapter.apply(row) for row in rows]
        errors=sum('error' in r for r in rows)
        if args.out:
            write_csv(args.out,ids,rows)
            print(f'{len(rows)-errors} 条已预测，{errors} 条超出范围或无效。已保存至 {args.out}')
        else:
            print(json.dumps([dict(id=i,**r) for i,r in zip(ids,rows)],ensure_ascii=False,indent=2,allow_nan=False))
        if errors:return 2
        return 0
    except (OSError,ValueError,RuntimeError) as e:
        print(str(e),file=sys.stderr)
        return 1

if __name__=='__main__':sys.exit(main())
