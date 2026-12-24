# 从偏好反馈中学习三维定位视角 · 十轮实验

本目录是《深度学习》课程的实拍 RGB-D 实验。请使用 `rgbd-10` 分支的 `real/`。旧版六轮实验保留在 `rgbd-grounding`，根目录早期仿真与本实验分开。

**先看第 9 轮。** 下载本分支后双击 `real/viewer.html` 可以离线查看 R0 至 R10 的五种子平均测试结果和种子 11 的训练记录。完整运行后，打开 `replay.html`，选择“请找到最右边的玻璃杯”，对比 R8 和 R9。验证集均值提高，但厨房里这一条测试查询的 IoU 从 0.9275 降至 0。用 `results/switches.csv` 核查同一条指令在验证帧上的相反变化。示例在实验结束后挑选，整组数据没有筛选。

## 从公开数据训练和核验

Windows 的完整流程可在安装 64 位 Python 3.12 后双击 `run.cmd`。首次需联网下载 TUM 数据、Mask R-CNN 和 CLIP 权重。测试以 CPU 为主。不同设备可能改变临界检测框及近似并列的排序，请记录依赖版本。下列命令适用于新环境。

```bash
git clone --branch rgbd-10 --single-branch https://github.com/Ring-Roxin/deep-learning.git
cd deep-learning/real
python -m venv .venv
# Windows PowerShell 用 .\.venv\Scripts\Activate.ps1
# Linux/macOS 用 source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python extract.py
python reproduce.py
python visibility.py
python audit.py
python control.py
python verify10.py
python robustness.py
python gallery.py
```

中断续传用 `python extract.py --resume`。变更检测参数、标定或词典后请在新目录中完整提取。公开仓库不附逐帧缓存或原始照片。配套私有复现包另有冻结特征，解压后安装 NumPy 并运行 `python offline.py`，即可从头初始化排序器、重训主实验与对照。离线入口读取的目标点保留率仅用于训练后核对，不需要下载模型。原图推理与离线重训的边界见说明文件。

## 从一句话定位

```bash
python locate.py --frame livingroom_14 --query "帮我找台灯左侧的椅子。"
python locate.py --rgb data/livingroom_14_image.png --depth data/livingroom_14_depth.png --query "帮我找台灯左侧的椅子。" --out fresh
```

在 `reproduce.py` 导出种子 11 的权重后，第一行读取缓存，第二行只看图像、标定和查询。新输入须为已对齐的彩色图与单通道毫米深度图，自有相机还需提供 `--intrinsics fx fy cx cy`。输出 JSON 给出视角、相机参数、预测实例、中心和三维框。新输入还输出带颜色的 `prediction.ply`、`view.png`、`prediction.png` 和有候选时的 `mask.png`。语句用 32 类中英文词典和左右规则解析。CLIP 接收英文名词提示，空间条件由原相机坐标系的 x 分量判定。

## 九个环节分别在哪里

|环节|实现与证据|
|---|---|
|三维输入|`vision.unproject` 将 TUM 毫米深度转为米制 XYZ，剔除无深度像素。Mask R-CNN 提出实例。|
|候选视角|`vision.cameras` 从实例中心产生原位、左右、上移和两侧近景。|
|特征|`vision.raster` 深度缓冲保留点索引。几何统计包含保留率、面积、居中度和填充率，融合版还对六视角候选裁剪计算 CLIP 余弦分数。|
|神经选角|`policy.features / forward / choose` 用 20→16→1 的共享网络排序。几何消融只有 10 维。|
|反馈|`experiment.fit_loop` 每个训练问题只取当前首选和一个不同的随机备选的标注点集 IoU。|
|偏好|`feedback` 每行存首选、备选、两者奖励和胜者。绝对差不超过 1e-6 时胜者记为 -1。|
|更新|`policy.loss_grad / update` 实现成对逻辑损失，学习率 0.25，每轮全批量更新五步。|
|验证|`fit_loop` 只在验证均值严格提高时接受候选，未通过则回退。测试集不参与筛选。|
|下一轮|`results/training.json.gz` 存十一个保留状态、逐轮反馈及更新日志。`reproduce.py` 重放奖励、梯度更新、验证决策和测试视角。|

## 复核与解释

按公开帧名排序，从 0 编号后模 6。余数 1、4、5 为训练，2 为验证，0、3 为测试。154 帧中 139 帧产生 477 条模板查询，按训练／验证／测试分别为 223／82／172。5 个种子为 11、22、33、44、55。帧名互斥，房间身份可能重复。使用 [TUM 公开基准](https://github.com/tum-vision/rgbd_scribble_benchmark/tree/466a42d4ec2df23cd9e4feb2824fa31e1eec6a7f)，Hazirbas 等，2018。可见实例来自语义标注八连通分量，限定至少 600 个有效深度点。基准不提供本实验的中文指代表达，不能把结果当作 ScanRefer 或 SeeGround 复现成绩。

|方法|平均点集 IoU (%)|点集 Acc@.25 (%)|点集 Acc@.50 (%)|
|---|---:|---:|---:|
|固定原视角|23.69|31.98|24.42|
|随机视角|21.20|28.14|21.63|
|纯几何网络|23.69|31.98|24.42|
|六视角最高 CLIP|23.58|31.98|23.84|
|六视角多数表决|23.92|32.56|24.42|
|固定采样训练|27.78|38.02|29.42|
|随机偏好加验证|27.65|37.33|28.72|
|取消验证回退|28.10|38.49|29.77|
|完整闭环|27.92|38.26|29.53|
|按标注择优，仅供诊断|35.94|48.26|38.37|

### 复核十轮记录

- `results/rounds.csv` 含每轮偏好数、验证前后得分、损失、是否保留和候选更新范数。回退时范数可以非零，实际保留权重与上一轮相同。每组每种子每轮 223 次配对，最多查 446 条训练奖励。融合组先计算六视角视觉信息。仅固定反馈预算没有消除额外视觉成本。
- `results/training.json.gz` 保存全部反馈和保留权重。种子 11 的 `11-0-loop` 在第 1、6、9 轮接受更新，其余回退。五个种子合计 20/50 次通过验证。十轮共 4,270 个有效偏好。种子 11 的训练索引 88 从 (V0,V5) 变成 (V5,V2)。
- `results/timeline.csv` 记录每轮汇总。`results/switches.csv` 列出保留模型相对上轮的选角变化，含验证与测试，均在训练结束后计算。`results/audit10.json` 复核两种可见性门槛、种子 11 的更新，以及按 45 个有查询的测试帧整组重采样 10,000 次的配对区间。测试集只用于报告，本文已看过第 6 轮结果，延长训练是后续分析。
- 第 10 轮融合排序比原视角高 4.23 个百分点，比固定采样仅高 0.14 个百分点，后者的 95% 区间为 [−0.09, 0.42]。第 6 轮均值为 28.17%，第 10 轮降至 27.92%。定位 IoU ≥ 0.25 且保留目标点 60% / 80% 时，闭环通过率为 35.81% / 32.21%，原视角均为 31.98%。阈值不影响训练。
- `control.py` 保留平局筛选，交叉检验真实或随机偏好与是否回退。四格的结果保存在 `results/signal.json`。`robustness.py` 另用种子 101 至 150 对比递归与固定采样，结果保存在 `results/extra_seeds.json`。这项追加检验复用了原有帧，不能当作新数据集上的独立验证。
- 所有测试帧都来自单帧实拍深度图，投影不能补回背面。60 条测试查询没有合格候选，另有 29 条在全部视角中均未选中合格候选。应先区分候选缺失、匹配失败与排序失败。

本项目使用 AI 辅助检索、实现、复跑、统计与写作。实拍数据取自 TUM RGB-D Scribble Benchmark，请遵守上游数据与权重条款。
