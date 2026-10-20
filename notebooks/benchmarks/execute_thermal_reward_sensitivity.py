"""Execute output-free, saved-result-only notebook with existing local runtime."""
import argparse
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import time
from bs4 import BeautifulSoup
from jupyter_client import KernelManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter
import nbformat


def execute(root,run,python):
    root=Path(root).resolve();run=Path(run).resolve();out=run/'notebook';out.mkdir(exist_ok=True)
    source=root/'notebooks/benchmarks/thermal_reward_sensitivity_eli5.ipynb';nb=nbformat.read(source,4);nbformat.validate(nb)
    assert json.loads((run/'validation.json').read_text())['status']=='pass'
    for c in nb.cells:
        if c.cell_type=='code':
            assert not c.outputs and c.execution_count is None
            for node in ast.walk(ast.parse(c.source)):
                if isinstance(node,ast.Call):
                    name=getattr(node.func,'attr',getattr(node.func,'id',''))
                    assert name not in {'fit','partial_fit','train','pretrain','worker','collect','predict','load_state_dict','load'}
    env=dict(os.environ,THERMAL_REWARD_SENSITIVITY_RUN=str(run),PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',MPLCONFIGDIR=str(out/'.mplcache'),IPYTHONDIR=str(out/'.ipython'),JUPYTER_RUNTIME_DIR=str(out/'.runtime'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv=[str(python),'-m','ipykernel_launcher','-f','{connection_file}']
    client=NotebookClient(nb,km=km,timeout=300,allow_errors=False,resources={'metadata':{'path':str(root)}});tick=time.perf_counter()
    try:client.execute(cwd=str(root),env=env)
    finally:
        if km.has_kernel:km.shutdown_kernel(now=True)
    nbformat.write(nb,out/'thermal_reward_sensitivity_eli5.executed.ipynb');seconds=time.perf_counter()-tick
    assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    templates=Path(sys.base_prefix)/'share/jupyter/nbconvert/templates'
    exporter=HTMLExporter(template_name='classic',exclude_input=True,embed_images=True,extra_template_basedirs=[str(templates)],extra_template_paths=[str(templates)])
    html,_=exporter.from_notebook_node(deepcopy(nb));soup=BeautifulSoup(html,'html.parser')
    for t in soup.find_all('script'):t.decompose()
    for t in soup.find_all('link'):
        if t.get('href','').startswith(('http:','https:','//')):t.decompose()
    for t in soup.find_all('style'):
        if t.string:t.string=re.sub(r'@import[^;]+;','',t.string);t.string=re.sub(r'url\([\'\"]?(?:https?:)?//[^)]+\)','none',t.string)
    style=soup.new_tag('style');style.string='body{font-family:system-ui,sans-serif;color:#243140}.text_cell_render{line-height:1.65}.prompt{display:none}.output_subarea{max-width:100%!important}.output_png img{max-width:100%;height:auto}table{font-size:12px;table-layout:auto!important}td,th{white-space:normal!important;overflow-wrap:anywhere}'
    soup.head.append(style);dest=out/'thermal_reward_sensitivity_eli5.html';dest.write_text(str(soup))
    assert len(soup.find_all('img'))==4 and all(i['src'].startswith('data:') for i in soup.find_all('img'))
    result=dict(status='pass',execution_seconds=seconds,notebook_and_export_seconds=time.perf_counter()-tick,code_cells=sum(c.cell_type=='code' for c in nb.cells),embedded_figures=4,external_scripts=0,html=str(dest),source_output_free=True,new_fits=0,new_inference=0,new_environment_steps=0)
    (out/'execution_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--python',type=Path,default=Path(sys.executable));a=p.parse_args();execute(Path(__file__).resolve().parents[2],a.run,a.python)
