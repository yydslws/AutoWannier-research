# 新材料输入清点（尚未运行）

当前主机w003；未找到足够5个已核验的新材料输入。以下是检查过的代表性来源，不声称穷尽全服务器。没有启动新材料优化或留出评分。

|候选|可访问|排除或待核验原因|路径|
|---|---|---|---|
|old-new-material-source|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105|
|C2DB|True|structures_only|/home/public1/databkp/taohg/data/C2DB|
|GaN|True|no_processed_HS|/home/public/dftcourse3/from_suzhou/LYJ/GaN|
|TiO2|True|three_dimensional_raw_DFT|/home/public/dftcourse3/from_suzhou/LYJ/TIO2|
|CNT|True|one_dimensional_missing_Ef|/home/public1/taohg/work/for-deeph-r/CNT/unitcell/openmx|
|CrI3|True|spinful_magnetic|/home/public1/wangzx/EMC/00.dataset/xDeepH/monolayer-11-1-magonly-inference/H/dft/structures/1|
|graphene|True|missing_physical_Ef|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/2D_graphene/deeph|
|graphene-alt|True|target_not_registered_duplicate_material|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/pseudo_dojo/deeph|
|SiC|True|target_dimensionality_and_prior_use_unregistered|/home/public1/yuanzl/sic_integral_speed_test/sic_diff_test/1|
|Si|True|three_dimensional_missing_Ef|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Si/deeph|
|Al2O3|True|three_dimensional_missing_Ef|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Al2O3/deeph|
|CaTiO3|True|three_dimensional|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_CaTiO3/deeph|
|Na|True|three_dimensional_missing_Ef|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/3D_Na/deeph|
|H2O|True|molecule|/home/public1/yuanzl/julia/AI2DFT.jl/test/_benchmark/0D_H2O/deeph|
|carbyne|True|one_dimensional|/home/public/databkp/lihe/share/to_zhaizh/carbyne/DeepH_finite_diff/inference_H_old/0|
|MoS2|True|previously_used_material|/home/public1/taohg/temp/gpaw/test_MoS2_inputs/test_deeph_out|
|MoSe2-original|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105/trusted-five-20261109/MoSe2/preprocessed|
|SnS2-original|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/SnS2/preprocessed|
|InSe-original|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/InSe/preprocessed|
|hBN-original|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/crosscheck/hBN/preprocessed|
|WSe2-original|False|unavailable_on_w003|/share/lws/projects/autowannier/pilots-20261105/independent-holdout-20261108/WSe2/preprocessed|

MoSe2/SnS2/InSe/hBN/WSe2另有更早方法研究记录，因此即使恢复原路径也需核对用户“没用过”的范围，不能自动宣称全新材料。不同超胞/扰动几何/训练快照不计为不同材料。

完整元数据、缺失文件与SHA256见data-inventory.json。继续新材料验证需要可访问的至少5个适用输入及可明确登记的目标带范围；本轮没有用误差筛选候选。
