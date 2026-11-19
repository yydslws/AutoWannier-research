"""Audit archived integrator conventions with analytic inputs; no PAO claim or solver change."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from prepare import dump,digest

def load_archive(path):
    # Caller records the hash and pinned blob provenance independently.
    spec=importlib.util.spec_from_file_location('archived_exact_pao_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def preflight(path):
    m=load_archive(path)
    # A unit radial value isolates real spherical-harmonic normalization/order.
    def radial(r):return np.ones((len(r),1))
    m.RAD=[[(l,np.array([0.,2.]),np.ones((2,1)),radial) for l in range(3)]]
    m.CUTOFFS=[2.]
    z,w=np.polynomial.legendre.leggauss(24);phi=(np.arange(48)+.5)*2*np.pi/48
    points=np.stack(np.broadcast_arrays(np.sqrt(1-z[:,None]**2)*np.cos(phi),
        np.sqrt(1-z[:,None]**2)*np.sin(phi),z[:,None]),axis=-1).reshape(-1,3)
    weights=np.broadcast_to(w[:,None]*2*np.pi/48,(24,48)).ravel()
    angular=m.orbitals(points,0);gram=angular.T@(weights[:,None]*angular)
    angular_error=float(np.max(abs(gram-np.eye(9))))
    if angular_error>1e-12:raise ValueError('Archived real harmonic normalization failed')
    # Constant s orbital inside a common sphere: integral at b=0 is RC^3/3.
    m.RAD=[[(0,np.array([0.,2.]),np.ones((2,1)),radial)]]*2
    m.CUTOFFS=[2.,2.];m.RC=1.;m.COUNTS=[1,1]
    m.pos=np.array([[.12,.23,.34],[.2,-.1,.3]]);m.lat=np.diag([.4,.5,.6])
    q=(60,40,48);zero=np.zeros(3);b=np.array([.17,-.11,.09])
    onsite=m.block((0,0,0,1,1),q,np.array([zero,b]))
    sphere_error=abs(float(onsite[0,0,0].real)-1/3)
    if sphere_error>1e-10:raise ValueError('Archived quadrature sphere measure failed')
    key=(1,0,0,1,2);rev=(-1,0,0,2,1)
    forward=m.block(key,q,np.array([b,-b]));reverse=m.block(rev,q,np.array([b]))
    conjugation_error=float(np.max(abs(forward[1]-forward[0].conj())))
    translation_error=float(np.max(abs(reverse[0]-forward[0].T*np.exp(1j*b@(m.lat@np.array(key[:3]))))))
    if max(conjugation_error,translation_error)>1e-9:
        raise ValueError('Archived finite-b translation/conjugation conventions failed')
    return dict(archive=str(path),archive_sha256=digest(path),angular_gram_max_error=angular_error,
        sphere_measure_error=sphere_error,negative_b_conjugation_error=conjugation_error,
        independent_reverse_translation_error=translation_error,passed=True,
        limitations=['Analytic constant radial functions only; not a ZrS2 PAO benchmark',
                    'Does not validate actual PAO ordering, source metric, R cutoff, or integral convergence',
                    'Does not change the archived code or production solver'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.output.exists():raise SystemExit('Refusing to overwrite preflight evidence')
    dump(a.output,preflight(a.archive));print(a.output)
