"""Plot saved development-only MoTe2 conditioning and endpoint diagnostics."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(out):
    with (out/'singular-values.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,name,field,title in [
        (axes[0],'same_target16','alignment_min_singular','16x16 frozen alignment'),
        (axes[1],'final24','projection_min_singular','24x24 SCDM projection'),
        (axes[2],'final24','alignment_min_singular','24x24 frozen alignment')]:
        r=[x for x in rows if x['model']==name]
        x=np.array([float(t['k1']) for t in r]);y=np.array([float(t['k2']) for t in r])
        z=np.array([float(t[field]) for t in r])
        im=ax.scatter(x,y,c=np.log10(z),vmin=-6.1,vmax=0.,marker='s',s=35)
        if name=='final24':
            ax.scatter([1/3,2/3],[1/3,2/3],s=90,facecolors='none',edgecolors='red')
        ax.set(title=title,xlabel='k1 (fractional)',ylabel='k2 (fractional)',aspect='equal')
    fig.colorbar(im,ax=axes,label='log10(min singular value)',shrink=.85)
    fig.savefig(out/'conditioning.png',dpi=180)
    fig.savefig(out/'conditioning.pdf')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    plot(p.parse_args().output)
