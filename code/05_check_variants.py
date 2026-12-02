import warnings; warnings.filterwarnings('ignore')
import sys, torch; sys.path.insert(0, 'code')
from common import *
from gears import PertData, GEARS
from variants import VariantModel
p = PertData(D); p.load(data_path=D + '/norman'); p.prepare_split(split='simulation', seed=1, train_gene_set_size=0.75)
p.get_dataloader(batch_size=32, test_batch_size=128)
g = GEARS(p, device='cpu'); g.model_initialize(hidden_size=64)
stock = g.model.eval()
v0 = VariantModel(dict(g.config, attn=False, resid=False)); v0.load_state_dict(stock.state_dict()); v0.eval()
b = next(iter(p.dataloader['test_loader']))
with torch.no_grad(): print('max |stock - variant(A,B off)| =', (stock(b) - v0(b)).abs().max().item())
