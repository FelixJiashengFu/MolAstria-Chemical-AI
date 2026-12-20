"""Shared molecular scope, identity and structure-only features."""
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import (Descriptors, Lipinski, Crippen, rdMolDescriptors as rdmd,
                        rdFingerprintGenerator as FG, GraphDescriptors, MolSurf)
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

ELEMENTS = {1,5,6,7,8,9,14,15,16,17,35,53}
FP = FG.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
def parse(text):
    smi=str(text).strip()
    if not smi or len(smi)>1200 or any(c.isspace() for c in smi) or '|' in smi:
        raise ValueError('invalid_smiles')
    if '.' in smi:
        raise ValueError('multiple_fragments')
    with rdBase.BlockLogs():
        m=Chem.MolFromSmiles(smi)
    if m is None or not m.GetNumAtoms():
        raise ValueError('invalid_smiles')
    if Chem.GetFormalCharge(m)!=0:
        raise ValueError('net_charge')
    nums={a.GetAtomicNum() for a in m.GetAtoms()}
    if 6 not in nums or not nums <= ELEMENTS:
        raise ValueError('element_scope')
    if not 3<=m.GetNumHeavyAtoms()<=70:
        raise ValueError('size_scope')
    if any(a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        raise ValueError('isotope_or_radical')
    with rdBase.BlockLogs():
        # Canonical graph is the input to all models, irrespective of input atom order.
        smi=Chem.MolToSmiles(m,canonical=True,isomericSmiles=True)
        m=Chem.MolFromSmiles(smi)
        key=Chem.MolToInchiKey(m).split('-')[0] if m is not None else ''
    if len(key)!=14:
        raise ValueError('inchi_failure')
    return m, smi, key, MurckoScaffoldSmiles(mol=m,includeChirality=False) or '<acyclic>'

def morgan(m):
    return FP.GetFingerprint(m)

def bits(m):
    return FP.GetFingerprintAsNumPy(m)

# All fields come from the graph. No names, row IDs, measured mp, solubility,
# partition coefficient or membership in a particular database are predictors.
_EXCLUDE=('Ipc','SPS','MaxPartialCharge','MinPartialCharge','MaxAbsPartialCharge',
          'MinAbsPartialCharge','NumRadicalElectrons','NumValenceElectrons','qed')
_FUNCTIONS=[(name,fn) for name,fn in Descriptors.descList
            if not (name.startswith(('BCUT2D','EState_VSA','VSA_EState','AUTOCORR','fr_')) or name in _EXCLUDE)]
_GROUPS=[
    ('COOH','[CX3](=[OX1])[OX2H1]'),('sulfonic','S(=O)(=O)[OH]'),
    ('amine','[NX3;H0,H1,H2;!$(N-[C,S,P]=[O,S,N]);!$(N-[a]);!$(N-O)]'),
    ('aza','[nX2H0]'),('phenol','[c][OH]'),('amide','[NX3]-[CX3](=[OX1])'),
    ('alcohol','[CX4][OH]'),('zwitterion','[+1,+2]'),('urea','N-C(=O)-N'),
    ('aniline','[NX3;!$(N-C=O)]-[c]'),('halogen','[F,Cl,Br,I]'),
    ('carbocycle','[c]1[c][c][c][c][c]1'),('ether','[OX2H0]([#6])[#6]'),
    ('carbonyl','[CX3]=[OX1]'),('nitro','[NX3+](=O)[O-]')]
SMARTS=[(k,Chem.MolFromSmarts(p)) for k,p in _GROUPS]
assert all(v is not None for k,v in SMARTS)
NAMES=[n for n,f in _FUNCTIONS]+[n for n,p in SMARTS]+[
    'aromatic_fraction','hetero_fraction','donor_acceptor_density','polar_density',
    'ring_fraction','atoms_per_symmetry_class','max_aromatic_system','rot_fraction',
    'aliphatic_C','nO','nN','nC']
assert len(set(NAMES))==len(NAMES)

def descriptors(m):
    desc=[fn(m) for _,fn in _FUNCTIONS]
    g=[len(m.GetSubstructMatches(pattern)) for _,pattern in SMARTS]
    atoms=list(m.GetAtoms())
    n=m.GetNumHeavyAtoms()
    ar=sum(a.GetIsAromatic() for a in atoms)/n
    mw=Descriptors.MolWt(m)
    rot=rdmd.CalcNumRotatableBonds(m)
    arom=[set(r) for r in m.GetRingInfo().AtomRings() if all(atoms[i].GetIsAromatic() for i in r)]
    systems=[]
    for ring in arom:
        connected=[s for s in systems if s & ring]
        systems=[s for s in systems if not s & ring]+[ring.union(*connected)]
    extra=[ar, rdmd.CalcNumHeteroatoms(m)/n,
        (rdmd.CalcNumHBA(m)+rdmd.CalcNumHBD(m))/n,rdmd.CalcTPSA(m)/mw,
        sum(a.IsInRing() for a in atoms)/n,n/len(set(Chem.CanonicalRankAtoms(m,breakTies=False))),
        max(map(len,systems),default=0),rot/n,
        sum(a.GetAtomicNum()==6 and not a.GetIsAromatic() for a in atoms),
        *[sum(a.GetAtomicNum()==num for a in atoms) for num in (8,7,6)]]
    return np.asarray(desc+g+extra,dtype=np.float32)
