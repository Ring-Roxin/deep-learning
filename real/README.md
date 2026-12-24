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
python extend.py
python study.py
python display_test.py
python audit_study.py
python explore.py
python gallery.py
```

中断续传用 `python extract.py --resume`。变更检测参数、标定或词典后请在新目录中完整提取。公开仓库不附逐帧缓存或原始照片。配套私有复现包另有冻结特征，解压后安装 NumPy 并运行 `python offline.py`，即可从头初始化排序器、重训主实验与对照。离线入口读取的目标点保留率仅用于训练后核对，不需要下载模型。原图推理与离线重训的边界见说明文件。

## 补充实验与论文核验

`extend.py` 在上述主实验后运行。Windows 的 `run.cmd` 已经包含这一步。若已有本分支原十轮版本生成的 `real/frozen.json.gz` 和完整的 `real/results/`，不必重新提取图像。在仓库根目录使用已安装 NumPy 的环境运行以下命令，重做补充实验并核对论文。

```bash
python verify_all.py --from-results
```

若使用 `real/run.cmd` 建立的 Windows 环境，请在仓库根目录执行 `.\real\.venv\Scripts\python.exe verify_all.py --from-results`。若在 `real/` 下手动跑完上面的主实验，也可以直接执行 `python ../verify_all.py --from-results`。复验会重写补充实验的输出文件，不会调整主实验权重。

**离线复验。** 配套的离线复现包另附 `real/frozen.json.gz`、`real/reference_metrics.json` 和 `real/reference_visibility.json`。这三项数据不随 GitHub 源码发布。安装 Python 3.12 和 NumPy 2.3.5，使用包含这三项文件的目录结构，在根目录执行 `python verify_all.py`。这会从初始权重训练排序器，再做补充实验和核验，不会重跑视觉提取。两个核验脚本按论文使用的观测检查具体数值，请勿加 `-O`。若从原图重新提取后核验失败，请先比较帧、检测候选、依赖版本和模型权重。保留实际运行结果用于排查。

|论文中的问题|运行后可查看的文件，均位于 `real/results/`|
|---|---|
|上一轮的选择会改变下一轮反馈吗？|图 8 可用 `training.json.gz` 中 `11-0-loop` 的 `feedback[0][88]` 与 `feedback[1][88]` 核查。严格核验后 `figure_data.json` 汇总图 1、8 至 11、15 的记录。|
|递归采样能否稳定超过固定采样？|图 12 的 `rotations.csv` 列出 3 组划分 × 5 个种子，`rotations_by_round.csv` 记录 R0 至 R10 的两组轨迹。每条查询在每个种子下只做一次留出测试。|
|“看清”的门槛会改变结论吗？|图 13 的 `threshold_curve.csv` 在相同预测上计算 0% 至 100% 共 101 个门槛。定位 IoU 至少为 0.25 且保留率达标才计联合成功。|
|选角前加限制有什么代价？|表 XII 的 `posthoc_predictions.csv` 按方法、种子和查询保存 6,020 条记录。`supplement.json` 给出反馈覆盖、区间及案例。推理只使用预测候选的保留率，标注保留率仅用于事后评价。|

在论文使用的观测上，递归组有 4,270 对有效偏好，固定组有 4,133 对，去重后两组均覆盖 135 条训练查询。三个划分按查询数合并，递归与固定组的平均点集 IoU 分别为 27.49% 和 27.60%。主划分中，把判分门槛从 60% 提到 80%，递归组相对原视角的联合成功率增益从 3.84 缩至 0.23 个百分点。若在推理时另加 80% 的预测保留率限制，递归组严格联合成功率提高 1.63 个百分点，点集 mIoU 降低 2.88 个百分点。轮换划分和推理限制均为追加分析，训练集之间存在重叠。

## 记忆消融与可交互回放

完成上面的训练后，打开 `real/results/study/trace.html`。第一屏对应划分 A、种子 11、训练查询 27。第 5 轮 V5 优于 V0。第 6 轮保留历史后，备选从 V1 换成 V5。清空历史时，这条样本给出了相反的偏好。页面可切换全部 223 条训练查询，也可以在第三屏拖动看清门槛。

研究问题、方法定义和预算见 [STUDY.md](STUDY.md)。原始均匀采样 U、优先比较不同预测编号 D、叠加查询记忆 M 各有两组，0 表示固定训练首选，1 表示按本轮权重重排。固定组也更新网络。三组划分下，每种方法共读取 364,500 个训练奖励。六组均使用相同的十轮终点，测试查询只在权重确定后评价。结果属于已有数据的探索性追加实验。

|文件，均在 `results/study/` 中|用途|
|---|---|
|`report.json`、`tests.csv`、`splits.csv`|比较各策略在不同种子、帧划分与文件名前缀留出下的分数|
|`heldout.csv.gz`|逐条核查测试视角、实例和定位 IoU。命中只按点集 IoU 判断。`report.json` 内 `acc25` 和 `acc50` 给出两个门槛的命中率与配对区间。60% 和 80% 可见性仅为展示诊断。|
|`iterations.csv`|各轮奖励读取数、偏好对数、历史替换数、损失与验证决定。分叉行从 R6 开始，累计覆盖数也从分叉点重新统计|
|`trace.json`|划分 A 种子 11 的 70 轮详细记录。pairs 的列依次为首选、随机备选、异实例处理后的备选、最终备选及两项实测奖励|
|`display.csv`、`display.json`|核对定位、是否补图、独立匹配和真实保留率，使用原五个种子的主划分|
|`trace.html`|由 `explore.py` 按本次结果生成的离线回放页|

若已有 `extend.py` 生成的结果，可在 `real` 中依次执行 `python study.py`、`python display_test.py`、`python audit_study.py` 和 `python explore.py`。总入口 `verify_all.py` 和 Windows 批处理已接入上述步骤。无需重复运行。

核验程序在内存副本中分别改动一个奖励值和一次接受决定，确认两项都能被检测到，不改动磁盘日志。只有 A 划分种子 11 的 70 轮执行了独立反向传播重放，其他运行核对汇总指标、预算及分组。普通换视角与补充原图展示的证据含义不同。把已选掩码画回原图可以增加覆盖率，但不保证原图上的匹配器会单独选中同一物体。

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

## 三维定位中的自动反馈和错误记忆

新增两项实验。原有实验继续使用点集 IoU 作为训练反馈，追加实验在偏好训练与验证时不读取目标 IoU 或源点坐标。两个任务从不同的输入出发。

- 语言任务 L 仍用 TUM 的 154 张实拍深度图和六个虚拟投影。训练指令来自检测类名，测试集沿用原模板。定位达标以点集 IoU ≥ 0.25 为准，另报 0.50。检测与图文编码器已有预训练，测试任务的制作也使用了标注。
- 实拍任务 P 在红色厨房、纸箱、餐厅之间轮流训练、验证、测试。每个场景五帧，用源图局部纹理在四张其他实拍图中找同一个三维点。10 cm 为主半径，另报 5、2 cm。这项任务只验证多视角几何，不是自然语言定位。
- 设计见 PROTOCOL.md，个人方向判断见 prediction.md。查看首次得分后追加 persistent 持续误判对照及语言任务按帧与种子配对重采样。测试集未用于挑轮次，全部运行十轮。相同数据上的追加分析不能替代全新场景的确认性研究。

### 运行新增实验

在 real 目录运行以下命令。先按下文从公开 TUM 数据生成 frozen.json.gz。旧的 run.cmd 跑到原实验回放为止，新增实验另行执行。新脚本不会改写旧实验的数值结果。

    python run_blind.py --download

首次下载三个公开仓库的指定样例，共 43 个小文件，约 8.4 MB。网络可用时会依据 views.json 按版本、文件长度和 Git 对象校验值核对。可中断后重试。来源包括 [TSDF Fusion Python](https://github.com/andyzeng/tsdf-fusion-python)、[KinFu](https://github.com/andyzeng/tsdf-fusion/tree/master/old-version) 与 [《视觉 SLAM 十四讲》](https://github.com/gaoxiang12/slambook2/tree/master/ch5/rgbd)。实拍数据的使用遵循上游条款。代码库不存放采集图像或模型权重。

配套离线包已有 TUM 冻结观测、三组多视角匹配和缩略图，安装 NumPy 2.3.5 后执行以下命令。重新提取实拍特征时还需 Pillow，包中提供版本说明。

    python run_blind.py

### 从训练到核验

1. capture.py 以每个场景 5 个 RGB-D 帧的相机位姿构造公共坐标系。8 × 6 网格从有深度的纹理位置选取查询。保留原始 640 × 480 像素坐标，图像显示和纹理描述使用半分辨率。源点坐标只写入 test_xyz.npy。餐厅采用 joinMap.cpp 的标定和四元数约定。
2. detach.py 只从白名单提取训练帧信息，使用删除标注及重新配对标注的两项检查。生成的请求列表中仅保留可见的测试文本和索引。run_blind.py 在临时工作目录只复制三个代码文件与六个输入文件。该过程为逻辑隔离，未施加系统权限沙箱。
3. blind.py 只根据训练与验证分数进行迭代。输出十轮记录、所有测试选择和校验文件后才启动 score_blind.py。后者独立读取参考答案、检查文件完整性、复算结果。运行 audit_blind.py 核对逐轮配对、参数更新、验证门槛、错误注入和按组差异。执行 exhibit.py 构建无需服务器的回放页。
4. 打开 results/blind/lab.html。首屏按顺序寻找首个比初始候选好的例子，可切换到失败例。实拍页固定种子 11，方法对照与错误记忆页汇总所有种子。旧版回放存在时也在此页提供。查看 rounds.csv、predictions.csv.gz、trace.json.gz、scored.json 和 paired.json 分别核对训练、每条预测、示例权重、统计和差值。对照表的第二至第四项为百分比。详见 PROTOCOL.md。
5. 字段对照为 first 随机排列首项或原相机，direct 直接最大化融合分，rawphoto 和 rawgeom 为直接选取单项最高分。dynamic 和 fixed 无记忆，memory 和 memfixed 有记忆。appearance 和 agreement 分别只用第一项或第二项评分训练并验证，保留全部输入特征。random 打乱偏好方向，保留真实的代理验证。flip_refresh、flip_lock、clean_lock 和 persistent 分别指单次干扰随后刷新、单次干扰首次写入锁定、无干扰锁定和持续错误。指标为冻结观测上的探索性结果。
