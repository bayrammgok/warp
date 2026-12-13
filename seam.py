"""Check height derivatives across a coplanar seam with no visibility changes."""
from probe import wp,np,trace
import json,sys
from pathlib import Path

def measure(device,reverse):
    with wp.ScopedDevice(device):
        vertices=wp.array([[-1.1,-1.1,0],[1.1,1.1,0],[-1.1,1.1,0],[1.1,-1.1,0]],dtype=wp.vec3)
        faces=[[0,1,2],[1,0,3]]
        indices=wp.array(np.array(faces[::-1] if reverse else faces,dtype=np.int32).flatten(),dtype=int)
        mesh=wp.Mesh(points=vertices,indices=indices)
        n=4097
        u=np.linspace(-0.9,0.9,n,dtype=np.float32)
        v=np.tile(u,3)
        starts=np.stack([v,v+np.repeat([0.,0.05,-0.05],n),np.ones_like(v)],axis=1).astype(np.float32)
        d=wp.array(np.tile([0.,0.,-1.],(3*n,1)),dtype=wp.vec3,requires_grad=True)
        def sample(h):
            a=starts.copy()
            a[:,2]+=h
            x=wp.array(a,dtype=wp.vec3,requires_grad=True)
            y=wp.zeros(len(x),dtype=float,requires_grad=True)
            hits=wp.zeros(len(x),dtype=int)
            with wp.Tape() as tape:
                wp.launch(trace,len(x),inputs=[mesh.id,x,d,2.,1],outputs=[y,hits])
            assert hits.numpy().all()
            if h==0:
                tape.backward(grads={y:wp.ones_like(y)})
                return y.numpy(),x.grad.numpy()[:,2]
            return y.numpy()
        dist,g=sample(0)
        eps=1/64
        fd=(sample(eps)-sample(-eps))/(2*eps)
        bad=np.abs(g-fd)>1.e-3
        assert np.max(np.abs(fd-1))<1e-4
        return dict(device=device,flipped=reverse,seam=n,controls=2*n,bad_seam=int(bad[:n].sum()),
                    bad_control=int(bad[n:].sum()),zero=int((g==0).sum()),center_grad=float(g[n//2]),
                    max_distance_error=float(abs(dist-1).max()),max_fd_error=float(abs(fd-1).max()),
                    mean_seam_grad=float(g[:n].mean()))
if __name__=='__main__':
    rows=[measure(dev,rev) for dev in ['cpu','cuda:0'] for rev in (False,True)]
    print(wp.__file__,rows)
    Path(__file__).with_name(sys.argv[1]+'.json').write_text(json.dumps(rows,indent=2))
