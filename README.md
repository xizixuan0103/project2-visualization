# Project 2 · Iris 分类器可视化（Classifier Visualization）

用 Matplotlib 展示训练好的分类器在 Iris 数据集上“预测了什么”，并用 2D 决策区域、
3D 决策平面、3D 概率体三种视角回答这个问题。本仓库同时包含 **可复现的代码**、
**9 个输出文件（6 张核心图 + 3 个扩展输出）** 和 Task #4 的自选扩展（保存权重的训练过程回放）。

> 所有绘图坐标都使用 **厘米原值**；图中文字一律英文，因此不需要配置中文字体。
> 所有模型只在 `main.py` 中拟合，`tasks.py` 只负责“画”。

---

## 1. 交付物对照表

| 任务 | 幻灯片 | 代码 | 输出图 | 一句话说明 |
| --- | --- | --- | --- | --- |
| Task #1-A | 43–46 | `tasks.plot_regions` | `logistic_regions.png`<br>`forest_regions.png` | 2D 预测区域 + 150 朵真实鸢尾花 |
| Task #1-B | 47–49 | `tasks.plot_probabilities` | `logistic_probabilities.png`<br>`forest_probabilities.png` | 每个物种一张 0–1 概率图，共用色标 |
| Task #2 | 50–52 | `tasks.plot_boundary_3d` | `boundary_3d.png` | 二分类模型 `P(virginica)=0.5` 平面 |
| Task #3 | 53 | `tasks.plot_probability_3d` | `probability_3d.png` | 3D 特征立方体内的概率探针 |
| Task #4（自选扩展） | 54–57 | `extension.py` + `tasks.draw_frame` | `learning_progress.png`<br>`learning_curves.png`<br>`learning_animation.gif` | 回放 301 个保存的训练状态 |

---

## 2. 环境

```bash
python -m pip install -r requirements.txt
```

* Python ≥ 3.10（本机实测 **3.14.6 / Anaconda**）。
* 依赖镜像实测版本：`numpy 2.4.6`、`matplotlib 3.11.0`、`scikit-learn 1.9.0`、`Pillow 12.3.0`。
* 无图形界面也能跑：`main.py` 与 `extension.py` 都强制使用 `matplotlib.use("Agg")`。
* Iris 由 scikit-learn 自带（`load_iris`），**不需要下载任何数据**。

---

## 3. 复现步骤（三条命令）

```bash
# 0) 进入仓库目录
cd project2-visualization-student

# 1) 安装依赖
python -m pip install -r requirements.txt

# 2) 生成 6 张核心图（若 tasks.py 还有 TODO 会打印并让 --completed 以退出码 1 结束）
python main.py --completed
#    → logistic validation accuracy 0.9111…
#    → forest   validation accuracy 0.9555…
#    → SAVED logistic_regions / logistic_probabilities / forest_regions /
#      forest_probabilities / boundary_3d / probability_3d
#    → Unfinished plotting calls: 0

# 3) 生成 Task #4 扩展输出
python extension.py                 # 完整回放（含 61 帧 GIF）
python extension.py --no-gif        # 只出静态图，更快
python extension.py --stride 10     # 每 10 个 epoch 一帧
```

`--out` 可改输出目录（默认 `outputs/`）：`python main.py --completed --out figs`。

校验点：`python main.py --completed` 的**退出码必须是 0**；
`outputs/` 里应出现下表中的 9 个文件。

---

## 4. 输出文件清单

| 文件 | 任务 | 图上应看到什么 |
| --- | --- | --- |
| `outputs/logistic_regions.png` | 1-A | 两个**直线型**（半平面）区域边界；setosa 完全分离，versicolor/virginica 交界处有错分点 |
| `outputs/forest_regions.png` | 1-A | 同一网格上的**阶梯状**边界；多出若干小台阶与孤岛 |
| `outputs/logistic_probabilities.png` | 1-B | 3 面板，概率随花瓣长/宽**平滑**线性变化；0.5 白色虚线 |
| `outputs/forest_probabilities.png` | 1-B | 3 面板，概率呈**块状平台**（树投票的离散结果） |
| `outputs/boundary_3d.png` | 2 | 100 朵非 setosa 花朵 + 紫色半透明平面 `P(virginica)=0.5`；轴为 x₂/x₃/x₄ (cm) |
| `outputs/probability_3d.png` | 3 | 17³ 探针点云，颜色 = `P(virginica)`（0–1），叠加不透明实测花朵 |
| `outputs/learning_progress.png` | 4 | 8 个 epoch 的决策区域快照，标题含该 epoch 的验证准确率 |
| `outputs/learning_curves.png` | 4 | `learning_history.csv` 的训练/验证准确率曲线（未重算） |
| `outputs/learning_animation.gif` | 4 | 61 帧（每 5 epoch）的边界演化动画 |

> 图由 `main.py` 以 `dpi=160`（扩展图 150/100）保存，尺寸固定，重跑结果完全一致。

---

## 5. 固定实验设置（复现的关键）

`main.py` 是给定的流水线，本仓库未修改它。以下参数决定了所有图的数字：

| 项目 | 取值 |
| --- | --- |
| 数据 | `load_iris()`，150 朵 × 4 特征 |
| 2D 特征 | `X = data[:, 2:4]`，即花瓣长 x₃、花瓣宽 x₄（**原始 cm**） |
| 划分 | `train_test_split(test_size=0.3, stratify=y, random_state=42)` → **105 训练 / 45 验证** |
| 标准化 | `StandardScaler` **只在训练行上 fit**，验证行与网格都用同一个 scaler 变换 |
| 网格 | `xx: 0.6–7.3 (160 点)`、`yy: −0.1–2.8 (120 点)`，`meshgrid` 后 `np.c_[xx.ravel(), yy.ravel()]` |
| 分类器 | `LogisticRegression(max_iter=500)`；`RandomForestClassifier(n_estimators=100, random_state=42)` |
| 3D 数据 | `y > 0` 的 **100 朵**，特征顺序 `[x₂ 萼片宽, x₃ 花瓣长, x₄ 花瓣宽]`，**原始单位** |
| 3D 模型 | `LogisticRegression(max_iter=1000)`，`classes_ == [1, 2]` → `predict_proba` 的**第 2 列**才是 P(virginica) |
| 扩展数据 | `data/learning_states.npz`：`weights (301, 2, 3)`、`biases (301, 3)`；`data/learning_history.csv`：301 行/列 `epoch, train_accuracy, val_accuracy` |

**为什么网格坐标和散点坐标能对上**：网格本身就是厘米原值，散点用 `X` 原值，两者单位一致；
只有送进模型前才做 `scaler.transform`。

**W 的形状约定**：`weights[e]` 是 `(输入 2, 输出 3)`，因此前向是 `Z_std @ W + b`（不是 `W.T`）。

---

## 6. 代码结构与实现要点

```
project2-visualization-student/
├── main.py              # 给定流水线：数据、划分、拟合、绘制调度（未修改）
├── tasks.py             # ★ 4 个绘图函数 + Task #4 的 draw_frame
├── extension.py         # ★ Task #4 驱动脚本：回放、拼图、GIF
├── requirements.txt
├── data/
│   ├── learning_states.npz    # 301 个 (W, b)
│   └── learning_history.csv   # 301 个 epoch 的准确率
├── task-sources/        # 4 份课程课件 PDF（版权原因未上传，本地保留）
└── outputs/             # 运行后生成（9 个文件）
```

`tasks.py` 中的函数（每个都有 docstring 说明参数、单位与设计理由）：

| 函数 | 关键实现 |
| --- | --- |
| `plot_regions` | `contourf` 类别色块（levels `−0.5/0.5/1.5/2.5`）+ 虚线类边界 + 白边散点 + 物种图例 |
| `plot_probabilities` | 3 面板共用 `vmin=0, vmax=1` 与 21 级等值线；每面板独立 colorbar；0.5 处白色虚线 |
| `plot_boundary_3d` | 由 `w·x+b=0` 反解 `x4 = −(b + w₂x₂ + w₃x₃)/w₄`；平面用 `np.ma.masked_outside` 裁到 z 轴范围，避免溢出坐标盒 |
| `plot_probability_3d` | 17³ 探针网格 → `predict_proba[:, 1]` → `scatter(c=…, vmin=0, vmax=1)`；实测花朵不透明叠加 |
| `draw_frame` | 接收 `{'weights','biases','scaler'}`，标准化后 softmax，**不重新训练**；把保存状态画成一帧决策区域 |

---

## 7. Task #4 扩展：保存权重的训练回放

**问题**：静态的最终决策边界看不出“模型是怎么学出来的”，也无法解释为什么逻辑回归只能
画出一条直线。

**做法**：`data/learning_states.npz` 里保存了 softmax 分类器每个 epoch 的 `(W, b)`（共 301 组，
输入是**标准化后的** `[花瓣长, 花瓣宽]`）。`extension.py` 复用 `main.py` 完全相同的
train/val 划分与 scaler，把每组 `(W, b)` 送进 `tasks.draw_frame` 画出当时的决策区域，并对照
`learning_history.csv` 里记录的准确率。

**读者能看到什么**：

* epoch 0：只有 0.27 准确率，边界几乎和真实分布无关；
* epoch 5–30：setosa 先被分出，versicolor/virginica 边界仍在移动（0.64 → 0.71）；
* epoch 60–120：三条边界收敛到数据间隙，验证准确率到 0.93；
* epoch 200–300：边界基本不动，验证准确率稳定在 **0.91–0.93**，训练准确率约 0.97 —— 说明剩余误差
  来自两类在花瓣尺寸上的**真实重叠**，而不是拟合不足。

这也解释了 Task #1 中的错分点：逻辑回归的假设空间只有线性边界，重叠区内的花注定会被错分；
随机森林用轴对齐的阶梯边界换取更高的验证准确率（0.9556）。

复现：`python extension.py`（`--no-gif` 可跳过 GIF）。

---

## 8. 结果数字（可自行重跑核对）

| 指标 | 数值 |
| --- | --- |
| 逻辑回归验证准确率（45 朵留出集） | **0.9111**（41/45） |
| 随机森林验证准确率（45 朵留出集） | **0.9556**（43/45） |
| 回放模型的验证准确率（末 epoch） | 0.91 |
| 核心图数量 / 扩展输出数量 | 6 / 3 |

> 注意两套评估口径不同：2D 任务在 **45 朵留出花**上评估；3D 任务是**全部 100 朵**非 setosa
> 数据拟合后画出的**模型几何视图**，不对应留出集准确率。

---

## 9. 提交前自检清单

- [ ] `python -m pip install -r requirements.txt` 无报错
- [ ] `python main.py --completed` 退出码 0，打印 `Unfinished plotting calls: 0`
- [ ] `outputs/` 含全部 9 个文件，且已逐张人工检查轴/单位/颜色/图例
- [ ] `python extension.py` 可重现扩展输出（GIF 61 帧）
- [ ] 报告正文 < 5 页（不含封面），图中我的贡献用红色标出
- [ ] 报告里给出本仓库链接，仓库为 public
- [ ] `tasks.py` / `extension.py` 注释与 docstring 完整

---

## 10. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 图中中文变方框 | 图内文字全部是英文，正常不会有此问题；若自行添加中文，需设置 `SimHei` 等字体 |
| `Unfinished plotting calls: 6` | `tasks.py` 仍是 starter 版本，四个函数还在 `raise NotImplementedError` |
| `--completed` 退出码 1 | 同上，或某个绘图函数抛异常（先看 `TODO`/traceback） |
| 没有弹窗只有文件 | 脚本使用 `Agg` 后端，图只写到 `outputs/` |
| GIF 生成慢 | 61 帧逐帧渲染，约 10–20 s；用 `--no-gif` 或 `--stride 10` |
| 想换输出目录 | `python main.py --completed --out figs` |

---

## 11. 参考资料与贡献说明

* 课件：课程平台发布的 Task-1～Task-4（对应幻灯片 43–57），版权原因未随本仓库上传。
* 仓库：[github.com/xizixuan0103/project2-visualization](https://github.com/xizixuan0103/project2-visualization)。
* 本人完成的部分：`tasks.py` 中 4 个绘图函数与 `draw_frame`、`extension.py` 全部逻辑、
  9 张输出图的检查与报告中的对比分析；`main.py`、`data/`、`task-sources/` 为课程提供。
