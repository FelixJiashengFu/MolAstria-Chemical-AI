"""Conservative field-level filter for the ChEMBL 37 physicochemical endpoint."""
import re,gzip,math,collections,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CH=ROOT/'raw/chembl'
AZ='CHEMBL3301364'
OTHER=re.compile(
    r'kinetic|intrinsic|kinetical|turbid|nephel|precipitat|light.scatter|lyophili[sz]ation solubility assay|microsom|'
    r'simulat|supersatur|apparent permeability|fold|bioavail|hemoglobin|haemoglobin|liposom|protein|human |serum|'
    r'plasma|gastric|intestin|duoden|blood|bile|pluron|cyclodextr|dextrin|vitro release|formulat|surfact|complex|'
    r'dmso|dimethyl.sul|ethanol|methanol|alcohol|glycol|sorbitol|propanol|acetonitril|cosolvent|ethyl.acetat|octanol|'
    r'acetone|polysorbate|tween|solutol|sodium dodecyl|sodium lauryl|n-methyl|triton|cremophor|oils?\b|chloroform|'
    r'buffer containing [\d.]+%|fa?s?sif|fessi?f|peg[ -]?\d|hcl\b|hydrochlor|acidic|alkaline|solution of acid|'
    r'calculat|predicted|theoretic|estimated|in.silico|in.sillico|qikprop|dissolution rate|pka|'
    r'salt form|as [a-z -]+ salt|particles?|micell|suspension with|lipid|medium|culture|fluids?|dissolved in [a-z]+ stock|'
    r'dms[o0]|microemulsion|solubility ratio|relative (?:aqueous )?solubility|aqueous stability|fold.increase|'
    r'^solubilization|solubility of (?:unrelated |other |reference |model )?(?:drug |cholesterol|substrate)|permeability|'
    r'co-crystal|cocrystal|peptide|detergent|simulator|dodecane|sds\b|reconstitution|oil.in.water|saturated with|dipropyl|'
    r'cell line|saturated solubility of [^ ]+ in presence|tripalmitin|prodrug of|inhibitor of|surface tension|stability in|'
    r'([\d.]+)\s*[%]|initial concentration|addition of|solubility enhancement|hydrolysi|gelatin|degradation|microemuls|'
    r'co.solvent|solid dispers|amorphous|lactate|tartaric|2-hydroxypropyl|polyvinyl|poloxamer|medium|oleic|castor|serine\b|'
    r'cholate|cholyl|presence of|irradiat|salt solution|containing|\bmedia\b|in excess |lyophili[sz]|'
    r'\b\d+(?:\.\d+)?\s*(?:minutes?|mins?|seconds?|secs?)\b|\b(?:1|2)\s*(?:hr|hrs|h|hours?)\b|'
    r'(?:(?:up)?to|at|from)\s+[\d.]+\s*[uµμ]m\b|capillary electrophoresis with|'
    r'combination with|on dilution|creatinine|precursor|lipophilicity|log\s?[pd]\b|solute in|perfusion|hydrotrope|'
    r'agarose|glycerol|fecal|aqueous.layer|solubility product|[- ]fold|intestinal|in oil|organic solvent|sodium deoxycholate')
PH=re.compile(r'\bp[. ]?h(?:\s*[=:\-]?\s*|\s+of\s+)([0-9]{1,2}(?:[.,]\d+)?)')
TEMP=re.compile(r'(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*(?:degrees?\s*|°\s*|deg\.?\s*)?(celsius\b|centigrade\b|c\b|kelvin\b|k\b)')
WATER=re.compile(r'\baqueous\b|\baq\.?\s|\bwater\b|\bh2o\b|\bh₂o\b')
BUFFER=re.compile(r'\b(?:pbs|phosphate|hepes|tris|mops|hank|saline|buffer|buffers|buffered|borate)\b')
QUALITY=re.compile(r'thermodynamic|equilibrium|shake.?flask|shaking flask|solid starting')
def screen(r):
    def drop(s):raise ValueError(s)
    if r['standard_type']!='Solubility':drop('not_linear_endpoint')
    if r['assay_type']!='P' or not r['standard_flag']:drop('not_physicochemical_standard')
    if r['standard_units'] not in ('nM','ug.mL-1'):drop('unsupported_units')
    if r['potential_duplicate'] or r['data_validity_comment']:drop('flagged')
    if not r['canonical_smiles'] or not r['standard_value'] or r['standard_upper_value'] is not None:drop('missing_or_range')
    if r['parent_molecule_chembl_id']!=r['molecule_chembl_id']:drop('not_parent')
    val=float(r['standard_value'])
    if not math.isfinite(val) or val<=0:drop('nonpositive')
    if r['assay_chembl_id']==AZ:
        if r['standard_units']!='nM' or r['standard_relation'] is not None or not 100<val<1500000:drop('AZ_boundary')
        return 'AZ_buffer',1.,'7.4'
    if r['standard_relation']!='=' or r['relation']!='=':drop('not_exact')
    if not r['document_year'] or not r['document_chembl_id']:drop('undated')
    if r.get('activity_comment') or r.get('standard_text_value'):drop('qualifier')
    desc=' '.join((r.get('assay_description') or '').lower().split())
    if 'solubil' not in desc or OTHER.search(desc):drop('incompatible_protocol')
    props=[]
    for it in r.get('activity_properties',[]):
        if it.get('standard_type')=='pH' and it.get('standard_value') is not None:
            props.append(float(it['standard_value']))
        if str(it.get('standard_type','')).lower()=='temperature' and it.get('standard_value') is not None:
            tv=float(it['standard_value'])
            if not 18<=tv<=30 and not 291.15<=tv<=303.15:drop('temperature')
    ph=[float(t.replace(',','.')) for t in PH.findall(desc)]+props
    if re.search(r'\bp[. ]?h[\s=:.-]*\d+(?:\.\d+)?\s*(?:-|–|to)\s*\d',desc):drop('pH_range')
    if any(not (6<=n<=8) for n in ph) or len(set(ph))>1:drop('pH')
    if not ph and re.search(r'\bp[. ]?h\b',desc):drop('unknown_pH_statement')
    for s,u in TEMP.findall(desc):
        n=float(s)
        if u.startswith('k'):n-=273.15
        if not 18<=n<=30:drop('temperature')
    if '37 deg' in desc or '37°' in desc or '37 °' in desc or 'boiling' in desc:drop('temperature')
    wat=WATER.search(desc)
    buf=BUFFER.search(desc)
    if not (wat or ph or 'pbs' in desc or 'phosphate buffered saline' in desc):drop('ambiguous_solvent')
    if buf and not ph and not ('pbs' in desc or 'phosphate buffered saline' in desc):drop('unknown_buffer')
    if buf or ph:
        ch='buffer_or_pH'
    elif wat:ch='aqueous'
    else:drop('ambiguous')
    # A documented equilibrium or shake-flask assay has priority over an unspecified method.
    q=1.0 if QUALITY.search(desc) else (.76 if ph else .63)
    return ch,q,str(ph[0]) if ph else ''

def extract():
    reasons=collections.Counter()
    kept=collections.Counter()
    counts=collections.Counter()
    with open(ROOT/'cache/accepted.csv','w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames='input_smiles activity molecule assay description year doc unit value channel quality ph'.split())
        out.writeheader()
        for p in sorted(CH.glob('Solubility-*.json.gz')):
            for r in json.load(gzip.open(p))['activities']:
                counts['total']+=1
                try:ch,q,ph=screen(r)
                except ValueError as e:reasons[str(e)]+=1;continue
                counts[ch]+=1
                kept[r['assay_description']]+=1
                out.writerow(dict(input_smiles=r['canonical_smiles'],activity=r['activity_id'],molecule=r['molecule_chembl_id'],
                    assay=r['assay_chembl_id'],description=r['assay_description'],year=r['document_year'] or 0,doc=r['document_chembl_id'],
                    unit=r['standard_units'],value=r['standard_value'],channel=ch,quality=q,ph=ph))
    print(counts,reasons,flush=True)
    with open(ROOT/'cache/assay_review.txt','w',encoding='utf8') as f:
        for desc,n in kept.most_common():print(n,desc,file=f)
    (ROOT/'results/assays.json').write_text(json.dumps(dict(counts=counts,reasons=reasons),indent=2),encoding='utf8')
if __name__=='__main__':extract()
