"""Verify original preprocessing methods against the shared Paddle-prepared samples."""
import ast,json,hashlib
from pathlib import Path
import numpy as np,torch
O=Path(__file__).resolve().parent
path=O/'upstream/UPT-main/src/datasets/shapenet_car.py';tree=ast.parse(path.read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ShapenetCar')
methods=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ('getitem_pressure','getitem_all_pos','getitem_sdf')]
ns={'torch':torch};cls=type('OriginalPreprocessing',(),{})
for m in methods:
 exec(compile(ast.Module(body=[m],type_ignores=[]),str(path),'exec'),ns);setattr(cls,m.name,ns[m.name])
results={};load_orig=torch.load
for split in ['train','test']:
 with np.load(O/'data'/split/'0000.npz') as a: data={k:np.array(a[k],copy=True) for k in a.files}
 obj=cls();obj.uris=[Path('raw_sample')];obj.mean=torch.tensor(-36.3099);obj.std=torch.tensor(48.5743);obj.domain_min=torch.tensor([-2.,-1.,-4.5]);obj.domain_max=torch.tensor([2.,4.5,6.]);obj.scale=200;obj.grid_resolution=(32,32,32);obj.concat_pos_to_sdf=True
 names={'pressure.th':'raw_pressure','mesh_points.th':'raw_mesh','sdf_res32.th':'raw_sdf'}
 torch.load=lambda p:torch.from_numpy(np.array(data[names[Path(p).name]],copy=True))
 try:
  prepared={'pressure':obj.getitem_pressure(0),'mesh_pos':obj.getitem_all_pos(0),'sdf':obj.getitem_sdf(0)}
 finally:torch.load=load_orig
 results[split]={k:dict(max_absolute_diff=float(np.max(np.abs(v.numpy()-data[k]))),shape=list(v.shape)) for k,v in prepared.items()}
results['method_source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();results['note']='Executes original AST method bodies unchanged, with torch.load returning identical exported raw arrays. Two representative raw samples; all model checks use identical canonical inputs.'
(O/'preprocessing_check.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
