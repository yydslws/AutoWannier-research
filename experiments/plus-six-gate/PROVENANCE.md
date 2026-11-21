# 复现与当前状态

规则先提交为8ec8305，随后才执行existing.py，未重算任何旧终点、未修改求解器。已有数据来自spread-form-formal/results.json的log、16网格记录，输入配置来自其registration.json；这两个文件SHA256保存在existing-ratios.json。只按Omega_log作选择，原standard Ω另存在JSON/Excel供核对。现有material级结果用三种子均值，15个配对逐种子比值单列。

在仓库根source `/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh`，用`$AW_PYTHON experiments/plus-six-gate/existing.py`重建已有五材料Markdown/JSON/Excel，不运行优化或评分。`inventory.py`只读21个代表性来源路径的元数据并列缺失文件和哈希。目录清点不是全服务器穷尽证明，不将重叠扫描根目录的同一文件重复计作独立材料。原始有界扫描还检查/home/public、/home/public1和课程目录；遇到大量重复结构/分子时停止，并对代表性目录定点核验。

旧docs/data-locations.json指向/share/lws/projects/autowannier，其路径当前不在w003挂载。部分可读原始输入名为hamiltonians.h5而非hamiltonians_pred.h5；清点明确记录两种名字，没有仅凭命名判缺失。主要不足包括磁性CrI3、CNT/碳链一维体系、三维回归算例、无Ef和未登记目标。C2DB只有结构压缩包，无H/S。候选及证据见data-inventory.json，尚不能核验至少5个未用过的合格新材料。

register-points.py生成固定seed=2026112201的1000个二维留出点，并验证不与16网格或固定224开发点重合；已有文件时拒绝替换。点哈希在holdout-registration.json。没有生成参考谱，没有启动新材料优化，尚无selection-before-scoring.json或新材料留出结果。

当前第一项已交付，第二项待可访问材料路径/物理目标元数据。缺少数据时不编造前瞻命中率，也不将旧五材料、不同超胞、扰动结构或同材料训练快照冒充5个新材料。新材料A的固定自动定义见README（历史A参数无法直接迁移）；若用户提供既定A和目标规则，应先更新登记再跑。
