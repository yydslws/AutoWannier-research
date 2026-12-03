"""13.17 deg twisted bilayer graphene, commensurate (m,n)=(3,2), 76 atoms; OpenMX input matching our graphene setup."""
import json, sys
import numpy as np
m, n = 4, 3
a = 2.46723126043135            # same in-plane constant as our graphene (C2DB)
d = 3.35                        # interlayer distance, fixed geometry, no relaxation
c = 30.0
a1 = a * np.array([1.0, 0.0]); a2 = a * np.array([0.5, np.sqrt(3) / 2])
L1 = m * a1 + n * a2; L2 = -n * a1 + (m + n) * a2
v, w = n * a1 + m * a2, m * a1 + n * a2           # rotation maps v -> w
th = np.arctan2(v[0] * w[1] - v[1] * w[0], v @ w)
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
cell2 = np.array([L1, L2]); inv = np.linalg.inv(cell2)
basis = [np.zeros(2), (a1 + a2) / 3]          # A at origin (AA-stacked rotation centre), B
def layer(rot):
    out = []
    for i in range(-12, 13):
        for j in range(-12, 13):
            for b in basis:
                r = i * a1 + j * a2 + b
                if rot: r = R @ r
                f = r @ inv
                f = f - np.floor(f + 1e-9)
                if not any(np.allclose(f, g, atol=1e-6) for g in out): out.append(f)
    return [f @ cell2 for f in out]
l1, l2 = layer(False), layer(True)
assert len(l1) == len(l2) == 2 * (m * m + m * n + n * n), (len(l1), len(l2))
theta = np.degrees(th); assert abs(np.cos(th) - 73 / 74) < 1e-12
z1, z2 = c / 2 - d / 2, c / 2 + d / 2
pos = [[*r, z1] for r in l1] + [[*r, z2] for r in l2]
cell = [[*L1, 0], [*L2, 0], [0, 0, c]]
OMX = '/home/dftcourse/from_suzhou/software/openmx3.9'
lines = ['System.CurrrentDirectory ./', 'System.Name openmx', f'DATA.PATH {OMX}/DFT_DATA19',
         'level.of.stdout 1', 'level.of.fileout 1', 'Species.Number 1', '<Definition.of.Atomic.Species',
         'C C6.0-s2p2d1 C_PBE19', 'Definition.of.Atomic.Species>', f'Atoms.Number {len(pos)}',
         'Atoms.SpeciesAndCoordinates.Unit Ang', '<Atoms.SpeciesAndCoordinates']
lines += [f'{i} C ' + ' '.join(f'{x:.14f}' for x in r) + ' 2.0 2.0' for i, r in enumerate(pos, 1)]
lines += ['Atoms.SpeciesAndCoordinates>', 'Atoms.UnitVectors.Unit Ang', '<Atoms.UnitVectors']
lines += [' '.join(f'{x:.14f}' for x in row) for row in cell]
lines += ['Atoms.UnitVectors>', 'scf.XcType GGA-PBE', 'scf.SpinPolarization off',
          'scf.SpinOrbit.Coupling off', 'scf.ElectronicTemperature 300.0',
          'scf.energycutoff 400.0', 'scf.maxIter 300', 'scf.EigenvalueSolver band',
          'scf.Kgrid 4 4 1', 'scf.Mixing.Type rmm-diisk', 'scf.Init.Mixing.Weight 0.1',
          'scf.Min.Mixing.Weight 0.001', 'scf.Max.Mixing.Weight 0.3', 'scf.Mixing.History 10',
          'scf.Mixing.StartPulay 8', 'scf.criterion 1.0e-8', 'scf.lapack.dste dstevx',
          'MD.Type nomd', 'MD.maxIter 1', 'HS.fileout on', 'HS.fileout.version 3', 'Band.dispersion off']
out = sys.argv[1]
open(out + '/openmx.dat', 'w').write('\n'.join(lines) + '\n')
json.dump(dict(m=m, n=n, theta_deg=theta, atoms=len(pos), a_A=a, interlayer_A=d, c_A=c,
               supercell_A=float(np.linalg.norm(L1)), ao_count=13 * len(pos), basis='C6.0-s2p2d1',
               scf_kgrid=[4, 4, 1], note='fixed geometry (no relaxation, no vdW correction); same PAO/VPS/cutoff/temperature as graphene in prospective-generalization-20261130'),
          open(out + '/structure.json', 'w'), indent=2)
print(theta, len(pos), np.linalg.norm(L1))
