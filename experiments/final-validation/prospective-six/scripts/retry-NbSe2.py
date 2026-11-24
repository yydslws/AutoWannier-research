import new_materials as m
from pathlib import Path
m.BASE=Path(__file__).resolve().parent/'retries/NbSe2-criterion-1e10'
m.dft('NbSe2')
