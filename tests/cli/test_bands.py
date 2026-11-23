"""The public bands command consumes orthonormal SCDM exports without S_k."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from test_evaluate import write_case,hk
ROOT=Path(__file__).resolve().parents[2]

class Bands(unittest.TestCase):
    def test_scdm_identity_metric_and_template_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);pre,out=write_case(d)
            (out/'scdm_config.json').write_text(json.dumps(dict(kmesh=[8,8,1],methods=dict(scdm_entanglement=True))))
            k=[.13,.27,0.]
            (pre/'openmx.Band').write_text('2 0 0\n1 0 0 0 1 0 0 0 1\n1\n1 0 0 0 1 0 0 G M\n2 .13 .27 0\n-1 1\n')
            run=subprocess.run([sys.executable,str(ROOT/'autowannier.py'),'bands','--deeph_dir',str(pre),
                                '--scdm_dir',str(out)],cwd=d,capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            values=np.fromstring((d/'openmx_wann.Band').read_text().splitlines()[-1],sep=' ')*27.21138602
            np.testing.assert_allclose(values,np.linalg.eigvalsh(hk(k)),atol=2e-7)
            self.assertFalse((out/'S_k_wann.h5').exists())

if __name__=='__main__':unittest.main()
