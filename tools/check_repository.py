"""Check retained experiment artifacts and relative documentation links."""
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
GROUPS={'reproduction','disentanglement','log-spread','capacity-selection','agent','final-validation','gap-capacity-audit','ao-target-coverage','training-band-overlap'}

def check():
    errors=[]
    actual={p.name for p in (ROOT/'experiments').iterdir() if p.is_dir()}
    if actual!=GROUPS:errors.append(f'Unexpected experiment groups: {actual^GROUPS}')
    for p in (ROOT/'experiments').rglob('*'):
        if p.is_file():
            if p.suffix not in ('.md','.csv','.json') and not (p.suffix=='.png' and p.parent==ROOT/'experiments/final-validation/figures'):
                errors.append(f'Raw artifact in experiments: {p.relative_to(ROOT)}')
            if p.suffix=='.json' and 'configs' not in p.parts:
                errors.append(f'JSON outside configs: {p.relative_to(ROOT)}')
    docs=[ROOT/'README.md',ROOT/'baselines/README.md',*(ROOT/'docs').glob('*.md'),
          *(ROOT/'methods').glob('*.md'),*(ROOT/'experiments').glob('*/README.md')]
    for p in docs:
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',p.read_text()):
            if target.startswith(('http:','https:','/','#','codex:')):continue
            if not (p.parent/target.split('#')[0]).exists():
                errors.append(f'Broken link: {p.relative_to(ROOT)}: {target}')
    for error in errors:print(error)
    if errors:raise SystemExit(1)
    print(f'Repository check passed: {len(GROUPS)} groups, {len(docs)} documents, only documented PNG figures')

if __name__=='__main__':check()
