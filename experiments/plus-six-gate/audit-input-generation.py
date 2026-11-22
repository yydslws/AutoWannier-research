"""Read-only source inventory; never constructs models or reads holdout spectra."""
from pathlib import Path
import hashlib
import json
import socket
import zipfile

HERE = Path(__file__).resolve().parent
DATA = Path('/home/public/dftcourse3/liwensheng/autowannier-data')
ARCHIVE = DATA / 'meta-agent/overlap-investigation/incoming-pao-models-20261119-101405/source'
RAW = ARCHIVE / 'share/lws/projects/autowannier/control/rerun-20261110/outputs/benchmark-method'
INSTALL = Path('/home/dftcourse/from_suzhou/software/openmx3.9')
SMOKE = DATA / 'plus-six-gate/openmx-audit'
C2DB = Path('/home/public1/databkp/taohg/data/C2DB/poscardata.zip')


def receipt(path):
    path = Path(path)
    result = {'path': str(path), 'exists': path.is_file()}
    if path.is_file():
        result.update(bytes=path.stat().st_size,
                      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


def main():
    result = {'host': socket.gethostname(), 'date': '2026-11-22',
              'status': 'tool_smoke_passed_reproduction_metadata_incomplete',
              'new_material_scf_started': False, 'holdout_scoring_started': False}
    result['historical_raw'] = {
        m: {name: receipt(RAW / rel / name)
            for name in ['openmx.dat', 'attempt-1/openmx.out', 'attempt-1/scf.command.json']}
        for m, rel in [('GaS', '7/data/GaS/raw'), ('ZrS2', '15/data/ZrS2/raw')]}
    result['historical_preprocessed'] = {}
    paths = {'GaS': 'meta-agent/inputs/GaS', 'ZrS2': 'scdm-entanglement/inputs/ZrS2',
             'MoTe2': 'scdm-entanglement/inputs/MoTe2',
             'MoS2': 'frozen-scdm-extension-20261119/incoming/MoS2',
             'SnSe2': 'frozen-scdm-extension-20261119/incoming/SnSe2'}
    for m, rel in paths.items():
        p = DATA / rel
        result['historical_preprocessed'][m] = {
            'path': str(p), 'info': json.loads((p/'info.json').read_text()),
            'orbital_types': (p/'orbital_types.dat').read_text().splitlines(),
            'receipts': [receipt(p/f) for f in ['hamiltonians_pred.h5', 'overlaps.h5',
                                              'orbital_types.dat', 'info.json']]}
    result['openmx_installation'] = [receipt(INSTALL / f) for f in
                                    ['source/openmx', 'bin/openmx', 'README_install.md']]
    result['pao_vps'] = {}
    for el in ['Zr', 'Hf', 'Ga', 'In', 'Sn', 'W', 'B', 'N', 'Se', 'S', 'Mo', 'Te']:
        result['pao_vps'][el] = [receipt(INSTALL/'DFT_DATA19/PAO'/f'{el}7.0.pao'),
                                receipt(INSTALL/'DFT_DATA19/VPS'/f'{el}_PBE19.vps')]
    old_pao = ARCHIVE/'share/lws/environments/openmx-3.9-overlap/openmx3.9/DFT_DATA19/PAO'
    result['historical_pao_comparison'] = {}
    for el in ['Ga', 'Zr', 'S']:
        a = receipt(old_pao/f'{el}7.0.pao')
        b = result['pao_vps'][el][0]
        result['historical_pao_comparison'][el] = {
            'archived': a, 'installed': b, 'identical': a.get('sha256') == b.get('sha256')}
    dock = Path('/home/public1/zhaobh/Program/Calc/DeepH-dock/deepx_dock/convert')
    result['available_converter_sources'] = [receipt(dock/f) for f in [
        'openmx/translate_openmx_to_deeph.py', 'deeph/translate_old_dataset_to_new.py']]
    result['smoke'] = {f: receipt(SMOKE/f) for f in [
        'smoke/openmx.dat', 'smoke/smoke.log', 'smoke/openmx.scfout',
        'convert-new.log', 'convert-legacy.log', 'matrix-check.json']}
    result['smoke']['matrix_check'] = json.loads((SMOKE/'matrix-check.json').read_text())
    result['c2db_archive'] = receipt(C2DB)
    result['fixed_materials'] = ['ZrSe2', 'HfS2', 'GaSe', 'InSe', 'SnS2', 'WSe2', 'hBN']
    result['c2db_candidates'] = {}
    with zipfile.ZipFile(C2DB) as z:
        names = z.namelist()
        for mat, formula in zip(result['fixed_materials'],
                                ['ZrSe2', 'HfS2', 'Ga2Se2', 'In2Se2', 'SnS2', 'WSe2', 'BN']):
            entries = sorted(n for n in names if n.startswith(f'poscardata/POSCAR_{formula}-'))
            result['c2db_candidates'][mat] = [
                {'entry': n, 'sha256': hashlib.sha256(z.read(n)).hexdigest(),
                 'poscar_header': z.read(n).decode().splitlines()[:8]} for n in entries]
    result['missing'] = [
        'Original MoTe2/MoS2/SnSe2 raw inputs and executable/preprocessor provenance',
        'Original five-material input-generation/preprocessing scripts or pinned versions',
        'Referenced preregistered minimal-valence rule: per-element orbitals, excluded/target band ranges',
    ]
    out = HERE/'input-generation-audit'
    out.mkdir(exist_ok=True)
    (out/'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
