"""Timed CUDA graph replays of guarded ray queries, separate from compilation and transfers."""
import sys
import json
from pathlib import Path
import numpy as np
from probe import wp, trace

def bench(seam):
    n = 262144
    rng = np.random.default_rng(9684)
    xy = rng.uniform(-0.9, 0.9, (n, 2)).astype(np.float32)
    if seam:
        xy[:,1] = xy[:,0]
    vertices=wp.array([[-1.1,-1.1,0],[1.1,1.1,0],[-1.1,1.1,0],[1.1,-1.1,0]],dtype=wp.vec3)
    mesh=wp.Mesh(points=vertices,indices=wp.array([0,1,2,1,0,3],dtype=int))
    x=wp.array(np.column_stack([xy,np.ones(n)]),dtype=wp.vec3,requires_grad=True)
    d=wp.array(np.tile([0.,0.,-1.],(n,1)),dtype=wp.vec3,requires_grad=True)
    y=wp.zeros(n,dtype=float,requires_grad=True)
    hits=wp.zeros(n,dtype=int)
    def forward():
        wp.launch(trace,n,inputs=[mesh.id,x,d,2.,1],outputs=[y,hits])
    with wp.Tape() as tape:
        forward()
    y.grad.fill_(1.)
    def backward():
        tape.backward()
    backward()
    assert hits.numpy().all()
    assert np.allclose(y.numpy(),1.,atol=1e-5)
    bad=int((abs(x.grad.numpy()[:,2]-1)>1e-3).sum())
    rows={}
    for name,op in [('forward',forward),('backward',backward)]:
        with wp.ScopedCapture() as cap:
            for _ in range(50):
                op()
        for _ in range(10):
            wp.capture_launch(cap.graph)
        a,b=wp.Event(enable_timing=True),wp.Event(enable_timing=True)
        times=[]
        for _ in range(21):
            wp.record_event(a)
            wp.capture_launch(cap.graph)
            wp.record_event(b)
            times.append(wp.get_event_elapsed_time(a,b)*1000/50)
        rows[name]=times
    return dict(n=n,bad=bad,**rows)

if __name__=='__main__':
    with wp.ScopedDevice("cuda:0"):
        result={name:bench(mode) for name,mode in [('interior',False),('seam',True)]}
        Path(__file__).with_name(sys.argv[1]+'.json').write_text(json.dumps(result,indent=2))
        for name,r in result.items():
            print(name,r['bad'],*[np.round(np.percentile(r[k],[25,50,75]),2) for k in ('forward','backward')])
