"""CLI and strict, non-overwriting spreadsheet I/O."""
import os, sys, json, argparse, csv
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
        'nearest_activity_ids','nearest_assays','nearest_pH','nearest_unit_review','warnings','error','message']

def write_csv(path,ids,rows):
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for i,r in zip(ids,rows,strict=True):
            nearest=r.get('neighbors',[{}])[0]
            row={k:r.get(k,'') for k in FIELDS}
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
    p.add_argument('--mode',choices=['fast','compact','precision'],default='precision')
    revisions=p.add_mutually_exclusive_group()
    revisions.add_argument('--original',action='store_true',help='Use the v1.0 checkpoint before continuation')
    revisions.add_argument('--version',choices=['1.0','1.1','1.2'],default='1.2',help='Precision checkpoint. Fast mode always uses 1.0.')
    args=p.parse_args()
    if args.mode=='compact' and (args.version!='1.2' or args.original):p.error('轻量模式仅适用于 1.2。')
    if args.out and args.out.exists():p.error('输出文件已存在，请另选名称。')
    try:
        pairs=read_csv(args.csv) if args.csv else list(enumerate(args.smiles,1))
        from .predict import Predictor
        model=Predictor(args.device,continuation='1.0' if args.original or args.mode=='fast' else args.version)
        ids,smi=zip(*pairs)
        rows=model.predict_many(smi,args.mode)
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
