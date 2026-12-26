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
        'local_offset','local_width_factor','local_interval_vs_target']

def write_csv(path,ids,rows):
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
    p.add_argument('--endpoint',choices=['auto','water','buffer','intrinsic','kinetic','all'],default='auto',
                   help='Choose a 1.3 endpoint. all returns five rows for each molecule.')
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
    revisions.add_argument('--version',choices=['1.0','1.1','1.2','1.3'],help='Default graph 1.3. Legacy fast mode uses 1.0.')
    args=p.parse_args()
    if args.original:args.version='1.0'
    if not args.mode:args.mode='graph' if args.version in (None,'1.3') else 'precision'
    if args.version is None:args.version={'graph':'1.3','fast':'1.0'}.get(args.mode,'1.2')
    if (args.mode=='graph')!=(args.version=='1.3'):p.error('1.3 使用 graph 模式，其他模式请指定旧版。')
    if args.mode=='compact' and args.version!='1.2':p.error('轻量模式仅适用于 1.2。')
    if args.mode!='graph' and args.endpoint!='auto':p.error('指定测量终点需要 1.3 graph 模式。')
    if args.calibration and (args.mode!='graph' or args.endpoint=='all'):
        p.error('本地校准需要选择一个 1.3 测量类型。')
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
        if args.endpoint=='all':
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
