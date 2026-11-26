import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('/root/baidu_98_CFD/PaddleCFD');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'examples/UPT'))
import eval as ev
ev.import_runtime_deps();ev.setup_imports()
import paddle_utils
import paddle
paddle.set_device('cpu')
hp=json.loads((OUT/'hp.json').read_text());result={}
for split in ['train','test']:
 ds=ev.build_dataset(ROOT,hp,split);d=OUT/'data'/split;d.mkdir(parents=True,exist_ok=True);items=[]
 for i,uri in enumerate(ds.uris):
  ctx={};a={name:getattr(ds,'getitem_'+name)(i,ctx=ctx).numpy() for name in ['pressure','mesh_pos','sdf','query_pos']}
  if i==0:
   for name,fn in [('raw_mesh','mesh_points.th'),('raw_pressure','pressure.th'),('raw_sdf','sdf_res32.th')]: a[name]=paddle.load(str(uri/fn)).numpy()
  p=d/f'{i:04d}.npz';np.savez_compressed(p,**a)
  items.append(dict(index=i,uri=uri.relative_to(ROOT/'preprocessed').as_posix(),points=len(a['pressure']),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
  if i%100==0:print(split,i,flush=True)
 result[split]=dict(count=len(ds),items=items,mean=float(ds.mean),std=float(ds.std))
(OUT/'data_manifest.json').write_text(json.dumps(result,indent=2));print('DATA_EXPORT_COMPLETE',flush=True)
