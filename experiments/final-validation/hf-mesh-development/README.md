# Hf/Zr 不扫描配置网格开发检验

材料HfS2、HfSe2、ZrS2，网格16/20/24；协议见registration.json，仅改kmesh，全部其他数值参数固定16网格配置。已有16网格四种子复用，20/24网格每配置四种子各3600s，取最小有限Ω。只用每材料原224开发点，补报共同离网格子集，不读取留出。所有训练H(k)/S(k)由既有AO H(R)/S(R)生成，不重跑DFT。log及standard展宽均为平面内有限网格定义，逐WF报告；H_W(R)按晶胞平移距离统计。

状态：20/24网格独立优化中；完整原件 `/home/public/dftcourse3/liwensheng/autowannier-data/hf-mesh-development-20261125/`。source来自registration.json所载提交，唯一solver修改是允许当前已准备配置的kmesh（20或24），保护同一server内不换网格。脚本以数据根运行。
