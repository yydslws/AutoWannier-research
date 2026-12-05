"""MoS2 diagonal band slope and interband finite-difference checks (point embedding)."""
from e5_geometry_window import *

src=root/"l7-dual-36mat-20261201/runs/MoS2"
ao=AO(json.loads((src/"run.json").read_text())["inputs"])
pos=np.repeat(np.loadtxt(ao.pre/"site_positions.dat").T,ao.counts,axis=0)
diag=[]
inter=[]
scale=[]
for k in val_kpoints()[:16]:
    for axis in range(2):
        eps=1e-5
        dk=np.linalg.solve(ao.B,np.eye(3)[axis])*eps
        grid=k+np.array([[0,0,0],dk,-dk])
        h=fourier(ao.r,ao.h,grid)
        s=fourier(ao.r,ao.s,grid)
        l=power(s,-.5)
        phase=np.exp(-1j*grid@ao.B.T@pos.T)
        hp=phase[:,:,None]*(l@h@l)*phase.conj()[:,None,:]
        energies,u=np.linalg.eigh(hp)
        # Analytic diagonal generalized Hellmann-Feynman velocity.
        w=1j*(ao.r@ao.lat.T)[:,axis]
        dh=fourier(ao.r,ao.h*w[:,None,None],grid[:1])[0]
        ds=fourier(ao.r,ao.s*w[:,None,None],grid[:1])[0]
        c=l[0]@(phase[0].conj()[:,None]*u[0])
        vel=(np.diag(adj(c)@dh@c)-energies[0]*np.diag(adj(c)@ds@c)).real
        diag.extend((vel-(energies[1]-energies[2])/(2*eps))[4:17])
        # Two independent evaluations of the same v-c element.
        v,cband=12,13
        ov=u[0,:,cband].conj()@u[1:,:,cband].T
        du=(u[1,:,cband]*np.exp(-1j*np.angle(ov[0]))-u[2,:,cband]*np.exp(-1j*np.angle(ov[1])))/(2*eps)
        a=u[0,:,v].conj()@((hp[1]-hp[2])/(2*eps))@u[0,:,cband]
        b=(energies[0,cband]-energies[0,v])*(u[0,:,v].conj()@du)
        inter.append(abs(a-b)**2)
        scale.append(abs(a)**2)
print("diagonal RMS eV Angstrom",np.sqrt(np.mean(np.square(diag))))
print("interband relative RMS",np.sqrt(sum(inter)/sum(scale)))
