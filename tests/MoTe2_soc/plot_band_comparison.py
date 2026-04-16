import numpy as np
import matplotlib.pyplot as plt

def read_wannier_band(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    nband = int(lines[0].split()[0])
    npath = int(lines[2].split()[0])
    
    path_info = []
    for i in range(npath):
        parts = lines[3 + i].split()
        nk = int(parts[0])
        k_start = [float(parts[1]), float(parts[2]), float(parts[3])]
        k_end = [float(parts[4]), float(parts[5]), float(parts[6])]
        label_start = parts[7] if len(parts) >= 7 else ""
        label_end = parts[8] if len(parts) >= 8 else ""
        path_info.append((nk, k_start, k_end, label_start, label_end))
    
    kpoints = []
    energies = []
    
    idx = 6
    for nk, k_start, k_end, label_start, label_end in path_info:
        for j in range(nk):
            k_line = lines[idx]
            k_frac = [float(x) for x in k_line.split()[1:4]]
            kpoints.append(k_frac)
            
            energy_line = lines[idx + 1].split()
            energies.append([float(x) for x in energy_line])
            idx += 2
    
    energies = np.array(energies)
    
    valid_bands = []
    for i in range(nband):
        if np.max(energies[:, i]) < 500:
            valid_bands.append(i)
    
    energies_valid = energies[:, valid_bands]
    
    return np.array(kpoints), energies_valid, len(valid_bands), path_info

def read_scdm_band(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    data_lines = []
    for line in lines[1:]:
        if line.strip():
            parts = line.strip().split()
            if len(parts) == 2:
                data_lines.append([float(parts[0]), float(parts[1])])
    
    data = np.array(data_lines)
    
    empty_line_count = sum(1 for line in lines[1:] if not line.strip())
    
    nband = empty_line_count
    nk = int(len(data) / nband)
    
    energies = []
    kdist = data[:nk, 0]
    
    for i in range(nband):
        band_e = data[i * nk:(i + 1) * nk, 1]
        energies.append(band_e)
    
    return kdist, np.array(energies).T, nband

wann_k, wann_e, wann_nband, path_info = read_wannier_band('openmx_wann.Band')
scdm_k, scdm_e, scdm_nband = read_scdm_band('scdm_band.dat')

dft_fermi = -4.110486376960414

hart2eV = 27.21138602

wann_e_corrected = wann_e * hart2eV
wann_e_rel = wann_e_corrected - dft_fermi

nk_total = len(wann_k)
nk_per_segment = 30
n_segments = 3

rlat = np.array([
    [1.7648242755033046, 1.7648242755033046, 0.0],
    [-1.018921772354153, 1.018921772354153, 0.0],
    [-0.0, -0.0, 0.358546255194882]
])

rlat_cols = rlat.T

k_wann_dist = np.zeros(nk_total)
current_dist = 0.0

for i in range(1, nk_total):
    dk_frac = wann_k[i] - wann_k[i-1]
    dk_cart = rlat_cols @ dk_frac
    current_dist += np.linalg.norm(dk_cart)
    k_wann_dist[i] = current_dist

fig, ax = plt.subplots(figsize=(12, 8))

for i in range(wann_nband):
    ax.plot(k_wann_dist, wann_e_rel[:, i], 'b-', linewidth=1.0, alpha=0.8, label='Wannier (Python)' if i == 0 else '')

for i in range(scdm_nband):
    ax.plot(scdm_k, scdm_e[:, i], 'r-', linewidth=1.5, alpha=0.9, label='SCDM (HopTB)' if i == 0 else '')

ax.set_xlabel('k-path (Å⁻¹)', fontsize=12)
ax.set_ylabel('Energy relative to Fermi (eV)', fontsize=12)
ax.set_title(f'Wannier Interpolation Comparison\n(Python Wannier: {wann_nband} bands, HopTB SCDM: {scdm_nband} bands)', fontsize=14)
ax.set_ylim(-7, 2)

ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
ax.axvline(x=0, color='gray', linestyle=':', linewidth=0.5)
ax.axvline(x=k_wann_dist[nk_per_segment-1], color='gray', linestyle=':', linewidth=0.5)
ax.axvline(x=k_wann_dist[2*nk_per_segment-1], color='gray', linestyle=':', linewidth=0.5)

ax.set_xticks([0, k_wann_dist[nk_per_segment-1], k_wann_dist[2*nk_per_segment-1], k_wann_dist[-1]])
ax.set_xticklabels(['Γ', 'M', 'K', 'Γ'])

ax.legend(loc='upper right')

plt.tight_layout()
plt.savefig('band_comparison_wannier.png', dpi=150)
plt.close()

print("="*60)
print("Wannier Band Comparison Analysis")
print("="*60)
print(f"Wannier (Python) bands: {wann_nband}")
print(f"SCDM (HopTB) bands: {scdm_nband}")
print(f"Wannier k-points: {nk_total}")
print(f"SCDM k-points: {len(scdm_k)}")
print(f"Fermi level: {dft_fermi} eV")
print()

nk_compare = min(len(wann_e_rel), len(scdm_e))
nband_compare = min(wann_nband, scdm_nband)

rms_error = np.sqrt(np.mean((wann_e_rel[:nk_compare, :nband_compare] - scdm_e[:nk_compare, :nband_compare])**2))
print(f"RMS error between Wannier bands: {rms_error:.6f} eV")

max_error = np.max(np.abs(wann_e_rel[:nk_compare, :nband_compare] - scdm_e[:nk_compare, :nband_compare]))
print(f"Max absolute error: {max_error:.6f} eV")

print()
print("Energy range comparison:")
print(f"  Wannier (Python): {np.min(wann_e_rel):.2f} to {np.max(wann_e_rel):.2f} eV")
print(f"  SCDM (HopTB): {np.min(scdm_e):.2f} to {np.max(scdm_e):.2f} eV")

print()
print("Plot saved: band_comparison_wannier.png")
print("="*60)