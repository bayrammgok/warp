from probe import wp,np,trace
import json,sys
from pathlib import Path
rows=[]
for device in ['cpu','cuda:0']:
 with wp.ScopedDevice(device):
    v=wp.array([[-1.1,-1.1,0],[1.1,1.1,0],[-1.1,1.1,0],[1.1,-1.1,0]],dtype=wp.vec3)
    m=wp.Mesh(points=v,indices=wp.array([0,1,2,1,0,3],dtype=int))
    for x0 in [0.,0.05]:
        z=1.
        hist=[]
        for step in range(10):
            x=wp.array([[x0,0.,z]],dtype=wp.vec3,requires_grad=True)
            d=wp.array([[0.,0.,-1.]],dtype=wp.vec3)
            y=wp.zeros(1,dtype=float,requires_grad=True)
            hits=wp.zeros(1,dtype=int)
            with wp.Tape() as tape:
                wp.launch(trace,1,inputs=[m.id,x,d,2.,1],outputs=[y,hits])
            assert hits.numpy()[0]
            e=float(y.numpy()[0])-0.75
            tape.backward(grads={y:wp.array([e],dtype=float)})
            z-=0.5*float(x.grad.numpy()[0,2])
            hist.append(z)
        print(device,x0,z)
        rows.append(dict(device=device,x=x0,heights=hist))
Path(__file__).with_name(sys.argv[1]+'.json').write_text(json.dumps(rows,indent=2))
