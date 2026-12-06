"""Write a rigid commensurate AA-origin bilayer to POSCAR."""
from pathlib import Path
import math
import numpy as np


def bilayer(m, n):
    a = 2.46 * np.array([[1., 0.], [0.5, math.sqrt(3) / 2]])
    cell = np.array([[m, n], [-n, m+n]]) @ a
    theta = math.acos((m*m+4*m*n+n*n)/(2*(m*m+m*n+n*n)))
    c, s = math.cos(theta), math.sin(theta)
    atoms = []
    for basis, height in [(a, 0.5-1.675/24), (a @ [[c,-s],[s,c]], 0.5+1.675/24)]:
        corners = np.array([[0,0],[1,0],[0,1],[1,1]]) @ cell @ np.linalg.inv(basis)
        lo = np.floor(corners.min(axis=0)).astype(int)-1
        hi = np.ceil(corners.max(axis=0)).astype(int)+1
        layer = []
        for i in range(lo[0], hi[0]+1):
            for j in range(lo[1], hi[1]+1):
                for shift in (0., 1/3):
                    xy = (np.array([i,j])+shift) @ basis @ np.linalg.inv(cell)
                    xy[np.abs(xy)<1e-10] = 0
                    if np.all(xy>=0) and np.all(xy<1-1e-10):
                        layer.append((*xy, height))
        assert len(layer)==2*(m*m+m*n+n*n)
        atoms.extend(layer)
    return cell, atoms


if __name__ == "__main__":
    cell, atoms = bilayer(10,9)
    with Path("POSCAR").open("w") as out:
        print("Rigid TBG(10,9)\n1", file=out)
        for x,y in cell:
            print(x,y,0,file=out)
        print("0 0 24\nC",len(atoms),"Direct",sep="\n",file=out)
        np.savetxt(out, atoms, fmt="%.14f")
