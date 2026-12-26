"""Scaffold and tautomer checks are exclusion guards, not label transforms."""
from rdkit import Chem,rdBase
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize as sm
from molsol.chemistry import parse
from functools import lru_cache
TE=sm.TautomerEnumerator()

@lru_cache(maxsize=65536)
def characterize(s):
    with rdBase.BlockLogs():
        mol,smi,key,sc=parse(s)
        mw=Descriptors.MolWt(mol)
        Chem.RemoveStereochemistry(mol)
        taut=Chem.MolToSmiles(TE.Canonicalize(mol))
    return smi,key,sc,taut,mw
def history_identity(s):
    return characterize(s)
