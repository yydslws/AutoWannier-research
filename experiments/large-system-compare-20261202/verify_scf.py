import re
import sys
from pathlib import Path

def verify(raw):
    log = (raw / 'scf.log').read_text(errors='replace')
    inp = (raw / 'openmx.dat').read_text()
    def last(pattern, text):
        hits = re.findall(pattern, text, re.I | re.M)
        if not hits:
            raise ValueError(f'Missing {pattern} in {raw}')
        return hits[-1]
    threshold = float(last(r'^\s*scf\.criterion\s+(\S+)', inp))
    limit = int(last(r'^\s*scf\.maxIter\s+(\d+)', inp))
    step = int(last(r'MD=\s*\d+\s+SCF=\s*(\d+)', log))
    energy = float(last(r'\bdUele\s*=\s*(\S+)', log))
    norm = last(r'\bNormRD\s*=\s*(\S+)', log)
    print(raw, 'SCF', step, '/', limit, 'dUele', energy, 'criterion', threshold, 'NormRD', norm, flush=True)
    if ('The calculation was normally finished.' not in log or re.search(r'\bnan\b', log, re.I)
            or not (abs(energy) < threshold and step < limit)):
        raise ValueError(f'SCF verification failed in {raw}')

if __name__ == '__main__':
    verify(Path(sys.argv[1]))
