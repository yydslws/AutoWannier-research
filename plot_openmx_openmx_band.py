import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt

HARTREE_TO_EV = 27.21138602
FILL_VALUE = 1000.0

def find_file(filename, search_dirs=None):
    if search_dirs is None:
        search_dirs = ['.', './preprocessed']
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None

def load_fermi_level():
    for config_file in ['band_config.json', 'info.json', 'scdm_config.json']:
        for d in ['.', './preprocessed', './scdm']:
            path = os.path.join(d, config_file)
            if os.path.exists(path):
                with open(path, 'r') as f:
                    config = json.load(f)
                    if 'fermi_level' in config:
                        return config['fermi_level']
    return 0.0

def load_k_data():
    for d in ['.', './preprocessed']:
        path = os.path.join(d, 'band_config.json')
        if os.path.exists(path):
            with open(path, 'r') as f:
                config = json.load(f)
                if 'k_data' in config:
                    return config['k_data']
    return None

def parse_k_data(k_data):
    high_sym_points = []
    labels = []
    k_distance = 0.0
    
    for i, line in enumerate(k_data):
        parts = line.split()
        n_k = int(parts[0])
        k1 = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        k2 = np.array([float(parts[4]), float(parts[5]), float(parts[6])])
        
        segment_length = np.linalg.norm(k2 - k1)
        
        if i == 0:
            high_sym_points.append(0.0)
            if len(parts) > 7:
                labels.append(parts[7])
            else:
                labels.append('')
        
        high_sym_points.append(k_distance + segment_length)
        if len(parts) > 8:
            labels.append(parts[8])
        else:
            labels.append('')
        
        k_distance += segment_length
    
    return np.array(high_sym_points), labels

def read_openmx_band(filename, fermi_level):
    bands = []
    k_points = []
    high_sym_k = []
    
    with open(filename, 'r') as f:
        f.readline()
        f.readline()
        n_path = int(f.readline())
        
        for i in range(n_path):
            line = f.readline()
            parts = line.split()
            n_k = int(parts[0])
            k1 = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            k2 = np.array([float(parts[4]), float(parts[5]), float(parts[6])])
            
            if i == 0:
                k_start = 0.0
                k_end = np.linalg.norm(k2 - k1)
                high_sym_k.append(k_start)
            else:
                k_start = k_points[-1][-1]
                k_end = k_start + np.linalg.norm(k2 - k1)
            
            high_sym_k.append(k_end)
            k_points.append(np.linspace(k_start, k_end, n_k))
        
        k_points = np.concatenate(k_points)
        
        for _ in range(len(k_points)):
            f.readline()
            line = f.readline()
            band = np.array(line.split(), dtype=np.float64) * HARTREE_TO_EV - fermi_level
            bands.append(band)
        
        bands = np.vstack(bands).T
    
    return k_points, bands, np.array(high_sym_k)

def filter_valid_bands(bands, threshold=500.0):
    valid_bands = []
    for band in bands:
        band_max = np.max(band)
        if band_max < threshold:
            valid_bands.append(band)
    return valid_bands

def compute_band_rms(k_dft, bands_dft, k_wann, bands_wann, emin=None, emax=None):
    if len(k_dft) == len(k_wann):
        k_common = k_dft
        bands_wann_interp = np.array(bands_wann)
    else:
        bands_wann_interp = []
        for band in bands_wann:
            band_interp = np.interp(k_dft, k_wann, band)
            bands_wann_interp.append(band_interp)
        bands_wann_interp = np.array(bands_wann_interp)
        k_common = k_dft
    
    bands_dft_arr = np.array(bands_dft)
    
    if emin is not None and emax is not None:
        mask_dft = np.all((bands_dft_arr >= emin) & (bands_dft_arr <= emax), axis=1)
        mask_wann = np.all((bands_wann_interp >= emin) & (bands_wann_interp <= emax), axis=1)
    else:
        mask_dft = np.ones(bands_dft_arr.shape[0], dtype=bool)
        mask_wann = np.ones(bands_wann_interp.shape[0], dtype=bool)
    
    n_match = min(np.sum(mask_dft), np.sum(mask_wann))
    if n_match == 0:
        return None, 0
    
    bands_dft_filtered = bands_dft_arr[mask_dft][:n_match]
    bands_wann_filtered = bands_wann_interp[mask_wann][:n_match]
    
    diff = bands_dft_filtered - bands_wann_filtered
    rms = np.sqrt(np.mean(diff**2))
    
    return rms, n_match

def main():
    parser = argparse.ArgumentParser(description='Plot band structure')
    parser.add_argument('-u', type=float, default=None, help='Upper energy limit (eV)')
    parser.add_argument('-d', type=float, default=None, help='Lower energy limit (eV)')
    args = parser.parse_args()
    
    fermi_level = load_fermi_level()
    print(f"Fermi level: {fermi_level:.6f} eV")
    
    openmx_band_file = find_file('openmx.Band')
    wann_band_file = find_file('openmx_wann.Band')
    
    if openmx_band_file is None:
        print("Error: openmx.Band not found")
        return
    
    print(f"Reading DFT bands from: {openmx_band_file}")
    k_dft, bands_dft, high_sym_dft = read_openmx_band(openmx_band_file, fermi_level)
    print(f"DFT bands shape: {bands_dft.shape}")
    
    bands_wann = None
    k_wann = None
    if wann_band_file is not None:
        print(f"Reading Wannier bands from: {wann_band_file}")
        k_wann, bands_wann, high_sym_wann = read_openmx_band(wann_band_file, fermi_level)
        print(f"Wannier bands shape: {bands_wann.shape}")
        bands_wann = filter_valid_bands(bands_wann)
        print(f"Valid Wannier bands: {len(bands_wann)}")
    
    k_data = load_k_data()
    if k_data is not None:
        high_sym_pos, labels = parse_k_data(k_data)
        print(f"High symmetry points: {labels}")
    else:
        high_sym_pos = high_sym_dft
        labels = [''] * len(high_sym_pos)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for i, band in enumerate(bands_dft):
        ax.plot(k_dft, band, color='b', linewidth=0.8, label='DFT' if i == 0 else '')
    
    if bands_wann is not None:
        for i, band in enumerate(bands_wann):
            ax.scatter(k_wann, band, color='r', s=1, label='Wannier' if i == 0 else '')
        
        rms, n_bands = compute_band_rms(k_dft, bands_dft, k_wann, bands_wann, args.d, args.u)
        if rms is not None:
            print(f"RMS error: {rms:.6f} eV (comparing {n_bands} bands)")
    
    for pos in high_sym_pos:
        ax.axvline(x=pos, color='k', linewidth=0.5, linestyle='--')
    
    valid_labels = [(pos, label) for pos, label in zip(high_sym_pos, labels) if label]
    if valid_labels:
        positions, tick_labels = zip(*valid_labels)
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels)
    
    ax.set_xlim(0, k_dft[-1])
    
    if args.d is not None and args.u is not None:
        ax.set_ylim(args.d, args.u)
    
    ax.set_ylabel("Energy (eV)", fontsize=12)
    ax.set_title("Band Structure", fontsize=14)
    
    handles, labels_legend = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_legend, handles))
    ax.legend(by_label.values(), by_label.keys())
    
    plt.tight_layout()
    
    output_file = 'openmx_wann.jpg'
    plt.savefig(output_file, dpi=300)
    print(f"Figure saved to: {output_file}")
    
if __name__ == '__main__':
    main()
