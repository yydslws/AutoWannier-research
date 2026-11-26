# 现有24×24端点合并（只读开发记录）

[完整26材料对比与结论](RESULTS.md)、[逐材料误差/Ω/排名/差值](comparison.csv)、[129个候选全部评分](candidates.csv)、[汇总](summary.json)。

不跑新训练、不重算能谱或评分，只读原final24全目标已选配置的四个随机端点，以及逐级初始化的单个端点。25材料各5候选；BP无逐级端点，仅4候选。所有有限有效端点参与最小Ω选择，包含未收敛时限端点，精确并列按原种子顺序优先。开发误差最低候选仅作事后核验，不改变选择。

“接近最低”报告原始绝对/相对差及多种阈值；描述性门槛为绝对差≤0.1 meV或相对差≤10%，不是预注册统计检验。25/26满足，GaTe是明显反例。严格最低仅5/26，绝对差≤0.01 meV有22/26。

数据目录：`/home/public/dftcourse3/liwensheng/autowannier-data/wannier-merged-endpoints-dev-20261126`。`provenance.json`保存输入文件哈希。独立核验26组最小Ω、候选最低误差、候选数和缓存评分映射全部通过。

```bash
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" tools/merge_wannier_endpoint_pool.py \
 --base "$AW_DATA/wannier-bootstrap-dev-20261126" \
 --output "$AW_DATA/wannier-merged-endpoints-dev-NEW"
```
