"""Metadata-only audit of available candidate families; no labels or optimization."""
from pathlib import Path
import json,hashlib,collections
D=Path(__file__).resolve().parent
required=['lat.dat','rlat.dat','site_positions.dat','element.dat','orbital_types.dat','info.json','overlaps.h5']
candidates=[
 ('old-new-material-source','/share/lws/projects/autowannier/pilots-20261105','unavailable_on_w003'),
 ('C2DB','/home/public1/databkp/taohg/data/C2DB','structures_only'),
 ('GaN','/home/public/dftcourse3/from_suzhou/LYJ/GaN','no_processed_HS'),
 ('TiO2','/home/public/dftcourse3/from_suzhou/LYJ/TIO2','three_dimensional_raw_DFT'),
 ('CNT','/home/public1/taohg/work/for-deeph-r/CNT/unitcell/openmx','one_dimensional_missing_Ef'),
 ('CrI3','/home/public1/wangzx/EMC/00.dataset/xDeepH/monolayer-11-1-magonly-inference/H/dft/structures/1','spinful_magnetic'),
 ('graphene','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/2D_graphene/deeph','missing_physical_Ef'),
 ('graphene-alt','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/pseudo_dojo/deeph','target_not_registered_duplicate_material'),
 ('SiC','/home/public1/yuanzl/sic_integral_speed_test/sic_diff_test/1','target_dimensionality_and_prior_use_unregistered'),
 ('Si','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Si/deeph','three_dimensional_missing_Ef'),
 ('Al2O3','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Al2O3/deeph','three_dimensional_missing_Ef'),
 ('CaTiO3','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_CaTiO3/deeph','three_dimensional'),
 ('Na','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Na/deeph','three_dimensional_missing_Ef'),
 ('H2O','/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/0D_H2O/deeph','molecule'),
 ('carbyne','/home/public/databkp/lihe/share/to_zhaizh/carbyne/DeepH_finite_diff/inference_H_old/0','one_dimensional'),
 ('MoS2','/home/public1/taohg/temp/gpaw/test_MoS2_inputs/test_deeph_out','previously_used_material'),
 ('MoSe2-original','/share/lws/projects/autowannier/pilots-20261105/trusted-five-20261109/MoSe2/preprocessed','unavailable_on_w003'),
 ('SnS2-original','/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/SnS2/preprocessed','unavailable_on_w003'),
 ('InSe-original','/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/InSe/preprocessed','unavailable_on_w003'),
 ('hBN-original','/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/crosscheck/hBN/preprocessed','unavailable_on_w003'),
 ('WSe2-original','/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/WSe2/preprocessed','unavailable_on_w003')]
rows=[]
for material,path,reason in candidates:
 p=Path(path);r=dict(material=material,path=path,exists=p.is_dir(),status=reason,eligible=False)
 if p.is_dir():
  r['missing_required']=[n for n in required if not (p/n).is_file()];r['hamiltonians']=[n for n in ['hamiltonians_pred.h5','hamiltonians.h5'] if (p/n).is_file()]
  r['metadata_sha256']={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in required if (p/n).is_file() and not n.endswith('.h5')}
  if (p/'info.json').is_file():
   try:r['info']=json.loads((p/'info.json').read_text())
   except ValueError:r['info_error']='invalid JSON'
  if (p/'element.dat').is_file():
   try:r['element_counts']=dict(collections.Counter(int(x) for x in (p/'element.dat').read_text().split()))
   except ValueError:r['elements_error']='invalid elements'
 rows.append(r)
result=dict(host='w003',status='insufficient_verified_new_materials',minimum_requested=5,maximum_requested=10,new_runs_started=0,holdout_scoring_started=False,candidates=rows,search_scope=['rg --files /home/public/dftcourse3 /home/public/dftcourse4 /home/public/xuerj','rg --files /home/public /home/public1 (bounded scan; stopped in repeated QM9 molecular files)','targeted metadata checks listed in candidates'],limitation='Not an exhaustive proof that no suitable data exist; inspected candidates do not provide five eligible new materials with registered targets. Need accessible source paths and physical band-target metadata.')
(D/'data-inventory.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
lines=['# 新材料输入清点（尚未运行）','','当前主机w003；未找到足够5个已核验的新材料输入。以下是检查过的代表性来源，不声称穷尽全服务器。没有启动新材料优化或留出评分。','','|候选|可访问|排除或待核验原因|路径|','|---|---|---|---|']
for r in rows:lines.append('|'+r['material']+'|'+str(r['exists'])+'|'+r['status']+'|'+r['path']+'|')
lines+=['','MoSe2/SnS2/InSe/hBN/WSe2另有更早方法研究记录，因此即使恢复原路径也需核对用户“没用过”的范围，不能自动宣称全新材料。不同超胞/扰动几何/训练快照不计为不同材料。','','完整元数据、缺失文件与SHA256见data-inventory.json。继续新材料验证需要可访问的至少5个适用输入及可明确登记的目标带范围；本轮没有用误差筛选候选。']
(D/'DATA-INVENTORY.md').write_text('\n'.join(lines)+'\n')
print('Audited',len(rows),'representative candidate/source paths; no new optimization or holdout scoring')
