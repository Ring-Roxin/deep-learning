# 在真实 RGB-D 点云上学习语言条件视角选择

本目录是 `rgbd-grounding` 分支的实拍实验。仓库根目录和 `main` 保留早期仿真版本。课程报告请引用 [实拍实验目录](https://github.com/Ring-Roxin/deep-learning/tree/rgbd-grounding/real)。

![实测曲线](curve.svg)

## 先看结果

下载本分支后双击 `real/viewer.html`，离线切换训练轮次和可见性阈值。它只含汇总值。重新运行后打开 `real/replay.html`，可以比较六个案例的各轮选择、六个候选视角、点云投影、标注和预测。

- [一次完整的核验记录](https://github.com/Ring-Roxin/deep-learning/actions/runs/51378773566) 使用先前的 154 份模型输出重训，独立计算 172 × 6 个点集 IoU，并重新推理一张未参与训练的 RGB-D 帧。运行日志记录聚合结果。先前六个分片中有一个遇到接口限流，补跑后检查了全量文件名。
- 从原始帧复跑需要连接 GitHub、PyTorch 和 Hugging Face 下载基准与模型。Python 3.12、CPU 即可。Windows 安装带 py 启动器的 Python 3.12，双击 `real/run.cmd`。首次运行耗时主要在权重下载和视觉推理。运行脚本会复用现存同名帧，请在新目录执行干净重跑。

## 从原始输入运行

```bash
git clone --branch rgbd-grounding --single-branch https://github.com/Ring-Roxin/deep-learning.git
cd deep-learning/real
python -m venv .venv
# Linux / macOS 用 source .venv/bin/activate
# Windows PowerShell 用 .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python extract.py
python reproduce.py
python visibility.py
python audit.py
python gallery.py
```

macOS 安装 torch 时可直接用默认 PyPI 索引。已测试的完整视觉路径使用 Ubuntu CPU。中断恢复用 `python extract.py --resume`。在修改检测参数、词典或标定后请移除该选项完整重算。每条记录包含六个相机、几何量、冻结的 CLIP 分数和可供独立检验的标签。名称清单和模型版本须匹配，任何缺帧均会终止。不同硬件的浮点差异可改变接近并列的检测框与排名。固定缓存后比较迭代轨迹最直接。

已有本地 frozen.json.gz 时只需 NumPy，就能单独重训全部五个种子及对照。

```bash
python experiment.py --input frozen.json.gz --out rerun
python experiment.py --input frozen.json.gz --out rerun_geom --kind geometry
```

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
|下一轮|`results/training.json.gz` 存七个保留状态、逐轮反馈及更新日志。`reproduce.py` 重放奖励、梯度更新、验证决策和测试视角。|

## 复核与解释

按公开帧名排序，从 0 编号后模 6。余数 1、4、5 为训练，2 为验证，0、3 为测试。154 帧中 139 帧产生 477 条模板查询，按训练／验证／测试分别为 223／82／172。5 个种子为 11、22、33、44、55。帧名互斥，房间身份可能重复。使用 [TUM 公开基准](https://github.com/tum-vision/rgbd_scribble_benchmark/tree/466a42d4ec2df23cd9e4feb2824fa31e1eec6a7f)，Hazirbas 等，2018。可见实例来自语义标注八连通分量，限定至少 600 个有效深度点。基准不提供本实验的中文指代表达，不能把结果当作 ScanRefer 或 SeeGround 复现成绩。

|方法|平均点集 IoU (%)|点集 Acc@.25 (%)|点集 Acc@.50 (%)|
|---|---:|---:|---:|
|固定原视角|23.69|31.98|24.42|
|随机视角|21.20|28.14|21.63|
|纯几何网络|23.69|31.98|24.42|
|六视角最高 CLIP|23.58|31.98|23.84|
|六视角多数表决|23.92|32.56|24.42|
|固定采样训练|27.70|38.02|29.30|
|随机偏好加验证|26.67|36.16|27.56|
|取消验证回退|28.21|38.60|29.88|
|完整闭环|28.17|38.49|29.88|
|用标注挑最优视角，仅供诊断|35.94|48.26|38.37|

固定采样组每轮从原视角和新随机备选收集反馈，网络仍然训练。完整闭环根据上轮权重改变首选。相同反馈次数下二者仅差 0.47 个百分点。单视角与闭环的差距还包含多视角推理成本。精确定位和保留原始目标表面是两个要求。以点集 IoU ≥ 0.25 且原始目标有效点保留率达标定义联合成功，门槛从 60% 提到 80% 时，闭环从 35.93% 降到 32.33%，原视角均为 31.98%。同帧配对重采样区间由 `audit.py` 输出。

- 在 `results/rounds.csv` 中筛选 `11-0-loop`，第 2 轮训练损失下降但验证持平，权重回退。五个种子一共接受 18 次更新。
- `results/predictions.csv` 记录每轮、每个种子和各对照的选择与得分。`metrics.json` 给出汇总。`geom/` 是几何消融。阈值只在测试后改变，训练奖励固定。
- 六幅视图来自单次深度测量，无法补出背面和被彻底挡住的东西。60 条测试查询连最优候选也达不到 0.25，另有 29 条虽有合格实例，六视角都未选对。改进候选召回与语言匹配是更直接的下一步。
- 所有成功和失败示例均来自真实运行，案例为事后选取。图像和逐帧缓存按需在本地生成，请遵循上游数据及权重使用条件。

## 追加对照

在主实验后，运行 `python control.py` 交叉检验偏好方向与验证回退。脚本先验证三组已有方法的全部测试选择与主实验一致，再补充随机偏好且无回退的一组。保留真实偏好时，启用与关闭回退的 mIoU 分别为 28.17% 和 28.21%。随机偏好时分别为 26.67% 和 22.89%。所有组仍然用真实 IoU 筛掉平局，不能把任一组称为完全无标注。该探索性分析使用同一测试划分。
