import numpy as np
import os
import argparse
import json
from typing import Dict, List, Tuple, Union
from scipy.linalg import eigh
import h5py


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--deeph_dir", "-d", required=True, help="path of openmx.Band template"
    )
    parser.add_argument(
        "--scdm_dir",
        "-s",
        required=True,
        help="path of H_k_wann.h5, S_k_wann.h5, scdm_config.json",
    )
    parser.add_argument(
        "--legacy_r_list",
        action="store_true",
        help="reproduce the pre-2026-11-16 one-sided R list (paper-metric reproductions only)",
    )
    return parser.parse_args()


args = parse_args()

config_path = os.path.join(args.scdm_dir, "scdm_config.json")
with open(config_path, "r") as f:
    config = json.load(f)
kmesh = config["kmesh"]
nx, ny, nz = kmesh

template_band = os.path.join(args.deeph_dir, "openmx.Band")

def symmetric_shells(n):
    """Lattice vectors -n//2..n//2 along one axis with Fourier weights.

    On an even mesh the +n/2 and -n/2 terms are the same Fourier mode. Keeping
    only one of them (the old arange(n) - n//2) makes H(k) non-Hermitian off
    the training grid, and eigh silently reads one triangle. Both images are
    kept with weight 1/2, the same rule as scdm2hoptb/ft_transform.jl and
    tools/evaluation.py.
    """
    values = np.arange(-(n // 2), n // 2 + 1)
    weights = np.where((n % 2 == 0) & (np.abs(values) == n // 2), 0.5, 1.0)
    return values, weights


def legacy_shells(n):
    return np.arange(n) - n // 2, np.ones(n)


shells = legacy_shells if args.legacy_r_list else symmetric_shells
Rxlist, wx = shells(nx)
Rylist, wy = shells(ny)
Rzlist, wz = shells(nz)
R_list = []
R_weight = []
for Rz, w3 in zip(Rzlist, wz):
    for Ry, w2 in zip(Rylist, wy):
        for Rx, w1 in zip(Rxlist, wx):
            R_list.append([Rx, Ry, Rz])
            R_weight.append(w1 * w2 * w3)
R_list = np.array(R_list, dtype=np.int_)
R_weight = np.array(R_weight)

H_k_wann_path = os.path.join(args.scdm_dir, "H_k_wann.h5")
S_k_wann_path = os.path.join(args.scdm_dir, "S_k_wann.h5")

with h5py.File(H_k_wann_path, "r") as f:
    H_k_wann = f["H_k_wann"][:]

if os.path.exists(S_k_wann_path):
    with h5py.File(S_k_wann_path, "r") as f:
        S_k_wann = f["S_k_wann"][:]
elif config.get("methods", {}).get("scdm_entanglement", False):
    # SCDM exports an orthonormal Wannier model; its metric is exactly I.
    S_k_wann = np.broadcast_to(np.eye(H_k_wann.shape[-1], dtype=complex), H_k_wann.shape)
else:
    raise FileNotFoundError(S_k_wann_path)

print("H_k_wann shape:", np.shape(H_k_wann))
print("S_k_wann shape:", np.shape(S_k_wann))


def construct_mesh_kpts(nkmesh):
    k1 = np.array([0.0, 0.0, 0.0])
    k2 = np.array([1.0, 1.0, 1.0])
    nkx, nky, nkz = nkmesh
    nkpts = nkx * nky * nkz
    kpts = np.zeros((nkpts, 3))

    ik = 0
    for ikx in range(1, nkx + 1):
        for iky in range(1, nky + 1):
            for ikz in range(1, nkz + 1):
                kx = (ikx - 1) / nkx * (k2[0] - k1[0]) + k1[0]
                ky = (iky - 1) / nky * (k2[1] - k1[1]) + k1[1]
                kz = (ikz - 1) / nkz * (k2[2] - k1[2]) + k1[2]
                kpts[ik, :] = [kx, ky, kz]
                ik += 1
    return kpts


nkmesh = kmesh
kpoints = construct_mesh_kpts(nkmesh)

hart2eV = 27.21138602


def eig_HR(
    HR_whole: Dict[Tuple[int], np.ndarray],
    SR_whole: Dict[Tuple[int], np.ndarray],
    k: np.ndarray,
) -> Tuple:
    for index_R, R in enumerate(HR_whole.keys()):
        if index_R == 0:
            R_l = eval(R)
            Hk = HR_whole[R] * np.exp(1j * 2 * np.pi * np.dot(k, np.array(R_l)))
            Sk = SR_whole[R] * np.exp(1j * 2 * np.pi * np.dot(k, np.array(R_l)))
        else:
            R_l = eval(R)
            Hk += HR_whole[R] * np.exp(1j * 2 * np.pi * np.dot(k, np.array(R_l)))
            Sk += SR_whole[R] * np.exp(1j * 2 * np.pi * np.dot(k, np.array(R_l)))
    if not args.legacy_r_list:
        Hk = (Hk + Hk.conj().T) / 2
    Sk = (Sk + Sk.conj().T) / 2

    E_k, U_k = eigh(Hk, Sk)
    return E_k


H_R = {}
S_R = {}

num_k = np.shape(H_k_wann)[0]
for iR in range(len(R_list)):
    R = R_list[iR]
    R_str = "[{}, {}, {}]".format(R[0], R[1], R[2])
    for ik in range(num_k):
        k = kpoints[ik, :]
        H_k = H_k_wann[ik, :, :]
        S_k = S_k_wann[ik, :, :]
        if R_str not in H_R.keys():
            H_R[R_str] = np.zeros(np.shape(H_k), dtype=np.complex128)
        H_R[R_str] += (
            H_k
            * np.exp(-1j * 2 * np.pi * (k[0] * R[0] + k[1] * R[1] + k[2] * R[2]))
            * R_weight[iR]
            / num_k
        )
        if R_str not in S_R.keys():
            S_R[R_str] = np.zeros(np.shape(S_k), dtype=np.complex128)
        S_R[R_str] += (
            S_k
            * np.exp(-1j * 2 * np.pi * (k[0] * R[0] + k[1] * R[1] + k[2] * R[2]))
            * R_weight[iR]
            / num_k
        )


with open(template_band, "r") as band_f:
    with open("openmx_wann.Band", "w") as out_f:
        line = band_f.readline()
        out_f.write(line)
        nband = int(line.strip().split()[0])
        for _ in range(2):
            line = band_f.readline()
            out_f.write(line)
        line = line.strip().split()
        for _ in range(int(line[0])):
            line = band_f.readline()
            out_f.write(line)
        line = band_f.readline()
        while line:
            out_f.write(line)
            k = np.array(line.strip().split()[1:], dtype=np.float64)
            print(k)
            line = band_f.readline()
            line = band_f.readline()
            E_k = np.real(eig_HR(H_R, S_R, k))
            print(E_k)
            E_k /= hart2eV
            for ieig in range(len(E_k)):
                out_f.write("{:.8f} ".format(E_k[ieig]))
            if len(E_k) < nband:
                for _ in range(nband - len(E_k)):
                    out_f.write("1000.0000 ")
            out_f.write("\n")
