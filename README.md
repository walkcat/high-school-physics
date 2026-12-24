# high-school-physics

上海高中物理导师技能包（Minis / Claude skill）：识别照片 → 研究对象与过程分析 → 受力/过程/图像实时绘制（matplotlib）→ SymPy 计算与量纲验证 → 九节报告 + 变式练习。覆盖高一到高三及高考复习，优先适配沪教版与上海高考题型。

## 安装（Minis）

```sh
cd /var/minis/skills
git clone https://github.com/walkcat/high-school-physics.git
```

更新：`git -C /var/minis/skills/high-school-physics pull`

目录结构：`SKILL.md`、`references/`（条件→规律对照表、绘图手册、报告模板）、`scripts/`（plot_mech.py / plot_kin.py / plot_wave.py / plot_em.py / plot_misc.py / verify.py / ocr_prep.py / hsp_style.py）、`templates/`（39 份 JSON 样例）、`fonts/`。

## 依赖

python3 + sympy + numpy + matplotlib（scipy 可选）。

## 常用命令

```sh
S=./scripts
python3 $S/plot_mech.py fbd templates/mech_fbd.json --out fbd.png
python3 $S/plot_em.py charged templates/em_charged.json --out cg.png
python3 $S/verify.py incline --m 2 --theta 30 --mu 0.25 --g 10 --L 4
python3 $S/verify.py atom --E_high 21.79e-19 --E_low 0
```
