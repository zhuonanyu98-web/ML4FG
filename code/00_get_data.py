# Optional: download the GEARS-preprocessed Norman data into <package root>/data/norman (skipped if present).
import sys; sys.path.insert(0, 'code')
from common import D
from gears import PertData
PertData(D).load(data_name='norman')
print('data ready in', D)
