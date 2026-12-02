import warnings; warnings.filterwarnings('ignore')
from gears import PertData
import sys; sys.path.insert(0, 'code'); from common import D
pd_ = PertData(D)
pd_.load(data_path=D + '/norman')
ad = pd_.adata
print(ad)
print(ad.obs.head())
print(ad.obs.columns.tolist())
print(ad.var.head())
print('n conds', ad.obs.condition.nunique())
print(ad.obs.condition.value_counts().describe())
print('ctrl cells', (ad.obs.condition=='ctrl').sum())
print(ad.uns.keys())
