import json, numpy as np
from pathlib import Path
root=Path(__file__).parent
for case in ['interior','seam']:
    for op in ['forward','backward']:
        values=[]
        for version in ['base','fixed']:
            data=[json.loads(p.read_text())[case][op] for p in sorted(root.glob(f'timing-{version}-*.json'))]
            assert len(data)==2
            values.append(np.percentile(data,[25,50,75]))
        print(case,op,np.round(values,2),round(100*(values[1][1]/values[0][1]-1),2))
