"""Paper metric, using the original baseline's band reader and RMS function."""
import importlib.util
import json
from pathlib import Path
import sys

pre, model, band, output = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('original_plot', model / '.baseline-source/plot_openmx_openmx_band.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
config = json.loads((model / 'scdm_config.json').read_text())
ef = config['fermi_level']
kref, reference, _ = module.read_openmx_band(pre / 'openmx.Band', ef)
kmodel, predicted, _ = module.read_openmx_band(band, ef)
predicted = module.filter_valid_bands(predicted)
if config['num_wann'] == 7:
    rms, count = module.compute_band_rms(kref, reference, kmodel, predicted, -7, 0)
else:
    rms, count = module.compute_band_rms(kref, reference[32:46], kmodel, predicted)
result = dict(RMS_meV=float(rms * 1000), bands=int(count), points=len(kref), metric='original paper path; no energy shift')
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
