import csv, math
import numpy as np
from .common import *

from .kernel import tanimoto
from .chemistry import NAMES
SIGNALS=['MolLogP','MolWt','TPSA','NumHDonors','NumHAcceptors','NumRotatableBonds','RingCount',
         'aromatic_fraction','FractionCSP3','COOH','amine','aza','zwitterion','halogen','amide']
def scale_input(x,similarity,pred,values):
    # Information available at query time only. No measured Y or data source.
    return np.column_stack([x[:,[NAMES.index(n) for n in SIGNALS]],similarity,pred,
                 np.std(values,axis=1),np.ptp(values,axis=1)]).astype('f')
def scale_value(est,global_mae,data):
    v=est.predict(data,thread_count=3)
    return (.7*v+.3*global_mae).clip(.25,1.8)
def predict_stack(x,similarity,values,meta,est):
    w=np.asarray(list(meta['weights'].values()))
    y=values@w
    s=scale_value(est,meta['global_mae'],scale_input(x,similarity,y,values))
    return y,s
