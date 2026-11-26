"""Load final PR candidate core modules without replacing live source files."""
import sys,importlib.abc,importlib.util
from pathlib import Path
O=Path(__file__).resolve().parent
paths={
 'models.encoders.rans_perceiver':'ppcfd/models/UPT/encoders/rans_perceiver.py',
 'models.decoders.rans_perceiver':'ppcfd/models/UPT/decoders/rans_perceiver.py',
 'models.composite.rans_simformer_nognn_sdf_model':'ppcfd/models/UPT/composite/rans_simformer_nognn_sdf_model.py',
 'kappamodules.attention.perceiver_attention':'source/UPT/KappaModules/kappamodules/attention/perceiver_attention.py',
 'KappaModules.kappamodules.attention.perceiver_attention':'source/UPT/KappaModules/kappamodules/attention/perceiver_attention.py',
}
class Overlay(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname in paths:return importlib.util.spec_from_file_location(fullname,O/'pr_candidate_source'/paths[fullname])
sys.meta_path.insert(0,Overlay())
big='--batch16-probe' in sys.argv
if big:sys.argv.remove('--batch16-probe')
src=(O/'alignment_worker.py').read_text(encoding='utf-8-sig')
if big:src=src.replace("x,y=collate([sample('test',0)])", "x,y=collate([sample('test',i) for i in range(16)])")
exec(compile(src,str(O/'alignment_worker.py'),'exec'),globals())
