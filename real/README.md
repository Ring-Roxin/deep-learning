# 三维视觉定位中的视角选择与记忆纠错

《深度学习》课程期末实验，配套论文《递归自我改进研究综述与三维视觉定位中的视角选择》。优化对象为视角排序网络。检测器与图文编码器保持冻结，历史记录影响后续训练的比较对象。

**[下载并解压实验分支](https://github.com/Ring-Roxin/deep-learning/archive/refs/heads/rgbd-10.zip)**　·　[03_三维定位_交互回放.html](03_三维定位_交互回放.html)　·　[逐轮核验代码](check_replay.py)

双击 `real/03_三维定位_交互回放.html` 可离线操作。GitHub 网页展示的是下方动图，下载后的 HTML 已内置图像和实验记录。

[![实拍选角的成功、失败与排序恢复，截自回放页](replay-preview.gif)](03_三维定位_交互回放.html)

## 1. 先核对一个训练决定

在“原始十轮”页点击“回到锅的例子”。第 5 轮结束后，两个分支从相同权重出发。第 6 轮查询 27 的首选均为 V0。

| 记忆处理 | 实际比较 | 两项定位 IoU | 偏好 | 整轮验证 mIoU | 参数处理 |
|---|---|---|---|---|---|
| 保留历史 | V0 与 V5 | 0.3283 与 0.3499 | V5 | 34.50% → 34.25% | 回退 |
| 清空后重建 | V0 与 V1 | 0.3283 与 0.0265 | V0 | 34.50% → 34.99% | 保留 |

逐条对齐第 6 轮的 223 条查询后，首选与随机备选完全一致。保留历史改变了 30 个最终备选，其中 10 个平局变为有效偏好，6 个由首选胜转为备选胜，14 个仍为备选胜。两分支分别有 134 和 124 对有效偏好。执行下方的 `check` 命令可复算这些计数。\n\n记忆改变了这条查询的训练信号。最终是否接受更新取决于整批训练后的验证集均值。本例能证明记忆参与了下一轮采样，单条记录无法解释整批更新的收益。

以下命令均从 `real/` 执行。核验与查询跟踪仅用 Python 3.12 标准库，不下载模型。

```bash
python pipeline.py check
python pipeline.py trace --query 27
```

- `check` 解析 HTML 中的结构化记录，核对 718 个实拍源点、6 种环境划分、15 种策略、70 轮训练记录和阈值统计。它检查记录内部一致性，不能替代从原始数据重新训练。
- `trace` 可查看索引 0 至 222 的训练查询。M1 保留历史，reset 清空后重新积累，disable 禁用历史。种子为 11，汇总值与单种子需分开比较。
- 安装 NumPy 后运行 `python test_view_policy.py -v` 可检验参数更新、下一轮采样、固定首选对照、平局、回退和故意改错记录的检测。受控测试输入只用于验证实现。

## 2. 从公开数据复现

### Windows

安装 64 位 Python 3.12 及 py 启动器。在本目录打开 PowerShell，运行以下命令完成主实验、论文图表核对、代理反馈与实拍点匹配。

```powershell
.\run.cmd all
```

若仅需主实验，双击 `run.cmd`。首次运行会建立 `.venv`，下载依赖、TUM 数据及预训练权重。支持 CPU。成功后主实验生成 `replay.html`，完整实验还会生成 `results/blind/lab.html`。程序不覆盖随仓库发布的 03 回放。

### Linux、macOS 或已有 Python 环境

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# Linux CPU 可先使用 PyTorch CPU 源安装下面两个包，macOS 跳过这一行
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python pipeline.py all
```

| 命令 | 前提与用途 |
|---|---|
| `python pipeline.py main` | 提取 RGB-D 特征，训练主模型及对照，生成并核验图表 |
| `python pipeline.py verify` | 已完成 main 时，重跑补充分析、记忆对照和图表核验 |
| `python pipeline.py blind` | 已完成 main 时，下载多视角样例，隔离训练与评测，生成纠错回放 |
| `python pipeline.py blind --cached` | 已生成本地多视角特征后重复实拍与代理反馈实验 |
| `python pipeline.py all` | 依次执行 main 和 blind，内含图表核验 |

以上训练会写入当前工作目录下的结果文件，请在新解压的副本中运行。不要开启 Python 的 `-O` 优化选项。网络中断后可重新执行 main，其中提取步骤使用 `--resume`。若从原图重算时参考值核验失败，请保留实际输出，并核对依赖版本、检测候选和各帧划分。仓库未附原始训练图像、模型权重或冻结训练缓存。

## 3. 闭环的九个环节

| 环节 | 实现及核验依据 |
|---|---|
| 三维场景输入 | [vision.py](vision.py) 中的 `unproject` 将对齐的 RGB-D 像素反投影为米制坐标 |
| 候选视角生成 | `cameras` 生成 6 个相机位姿，`raster` 保留深度缓冲与原始点索引 |
| 特征提取 | [policy.py](policy.py) 的 `features` 计算 10 维几何与 10 维匹配特征 |
| 网络选择 | `forward` 和 `choose` 用共享的 20 → 16 → 1 网络为各视角评分 |
| 自动反馈 | [experiment.py](experiment.py) 的 `sample_views` 选择两个视角，`preference_pairs` 只查询两项奖励 |
| 偏好构造 | 按点集 IoU 确定胜者。分差不超过 1e-6 时记录为 −1，跳过该对 |
| 参数更新 | `policy.update` 对有效偏好做 5 步全批量梯度更新，学习率为 0.25 |
| 性能验证 | `fit_loop` 按独立验证集平均 IoU 筛选模型。提高超过 1e-10 时接受，其余回退 |
| 下一轮迭代 | 保留的参数决定下一轮首选。固定采样对照仍训练网络，始终用初始策略采样 |

主实验自动读取已有标注，没有逐轮人工评分。代理反馈实验另用可观测的图文与几何信号。训练与测试数据隔离见 [detach.py](detach.py)、[run_blind.py](run_blind.py) 与 [score_blind.py](score_blind.py)。运行框架与梯度算法固定，系统不会自主改写训练程序。

## 4. 论文数据与反例

| 论文位置 | 记录（相对 `results/`） | 核对要点 |
|---|---|---|
| 表 V、图 8 | `timeline.csv`、`training.json.gz` | 五种子合计 50 次更新提议，20 次接受。键 `11-0-loop` 的第 88 号训练样本在 R1、R2 的首选由 V0 变为 V5 |
| 图 10、表 VIII | `switches.csv`、`metrics.json` | R9 验证通过，厨房玻璃杯的测试 IoU 却从 0.9275 降为 0。主划分点集 Acc@.25 从 31.98% 升至 38.26%，固定采样已达到 38.02% |
| 图 12 | `rotations.csv` | 动态采样减固定采样的 mIoU 差值从主划分 +0.14 变为三划分汇总 −0.11 个百分点 |
| 图 13、表 XI | `threshold_curve.csv` | 860 次预测中定位命中 329 次，附加 60% 与 80% 可见性条件后分别为 308 和 277 次 |
| 表 XIV–XVII | `study/trace.html`、`study/report.json` | 比较首选策略与历史记忆，检查 R5 之后的分支 |
| 表 XVIII–XXIII | `blind/scored.json`、`blind/rounds.csv`、`blind/lab.html` | 红色厨房 #4 的误差从 16.32 降至 1.53 cm，#80 从 4.12 增至 43.18 cm。点匹配与语言定位是两个独立任务 |

主划分使用 154 帧 TUM RGB-D 数据生成的 477 条模板查询，训练、验证和测试分别为 223、82、172 条。种子为 11、22、33、44、55。帧划分不保证房间互斥。单帧重投影无法恢复未观察到的表面。三组真实相机序列只用于实拍点匹配。

## 5. 进一步核验

- [实验细节与数据来源](EXPERIMENTS.md) · [记忆实验设计](STUDY.md) · [代理反馈实验设计](PROTOCOL.md) · [预测记录](prediction.md)
- [原始实验版本](https://github.com/Ring-Roxin/deep-learning/tree/57a5a9ab3b653eeb0425fe645a1e60789e769164/real) 保留初版实现。本分支新增离线演示、统一入口、逐轮跟踪与测试。
- AI 工具参与资料整理、编程、测试与写作。论文的实证范围限于公开数据及文中列出的任务与对照。
