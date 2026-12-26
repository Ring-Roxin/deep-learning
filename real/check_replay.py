"""离线核对已发布的交互回放。仅用标准库，不执行 HTML 里的脚本。"""
from collections import Counter
import base64
import itertools
import json
import math
from pathlib import Path

DEMO = Path(__file__).resolve().with_name("03_三维定位_交互回放.html")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_replay(path=DEMO):
    page = path.read_text(encoding="utf-8")
    body = page.split("const D=", 1)[-1]
    payload, end = json.JSONDecoder().raw_decode(body)
    suffix = body[end:]
    require(suffix.startswith(',OLD="'), "缺少原始实验回放")
    encoded = suffix.split('"', 2)[1]
    inner = base64.b64decode(encoded, validate=True).decode("utf-8")
    study, _ = json.JSONDecoder().raw_decode(inner.split("const data=", 1)[-1])
    return payload, study


def check_matches(data):
    """逐条检查实拍场景、候选视角、选择编号与三维误差。"""
    require(len(data["images"]) == 3, "实拍环境数量不符")
    for photos in data["images"]:
        require(len(photos) == 5, "每个环境应有 5 帧")
        for photo in photos:
            image = base64.b64decode(photo, validate=True)
            require(image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"), "缩略图不完整")
    require(len(data["m"]) == len(data["err"]) == 718, "实拍样本缺失")
    groups = {k: set() for k in "012"}
    for index, (record, errors) in enumerate(zip(data["m"], data["err"])):
        scene, source, x, y, targets, coordinates = record
        groups[str(scene)].add(str(index))
        require(len(coordinates) == len(errors) == 4, f"候选数量异常 #{index}")
        require(sorted([source, *targets]) == list(range(5)), f"重复帧 #{index}")
        require(all(math.isfinite(e) and e >= 0 for e in errors), f"距离异常 #{index}")
        for u, v in [(x, y), *coordinates]:
            require(0 <= u < 640 and 0 <= v < 480, f"坐标越界 #{index}")
    splits = {"".join(p) for p in itertools.permutations("012")}
    require(set(data["view"]) == splits, "跨场景划分不完整")
    methods = set(data["overall"]["P"]["overall"])
    require(len(methods) == 15, "实拍策略数量不符")
    for split, choices in data["view"].items():
        require(set(choices) == methods, f"策略不完整 {split}")
        for method, predictions in choices.items():
            require(set(predictions) == groups[split[-1]], f"测试集不匹配 {split}/{method}")
            require(all(i in range(4) for i in predictions.values()), f"候选越界 {split}/{method}")
    for sample, before, after in [(4, 16.32, 1.53), (80, 4.12, 43.18)]:
        e = data["err"][sample]
        selected = data["view"]["120"]["memory"][str(sample)]
        require((round(e[0], 2), round(e[selected], 2)) == (before, after),
                f"表 XXI 实拍误差不符 #{sample}")


def check_memory(data):
    for task, denominator, restored in [("L", 6975, 6103), ("P", 3560, 3309)]:
        series = data["overall"][task]["memory"]["flip_refresh"]
        require(len(series) == 10, f"{task} 纠错轨迹不完整")
        for step, row in enumerate(series, 1):
            counts = [row[k] for k in ("correct", "tied", "wrong")]
            require(min(counts) >= 0 and sum(counts) == row["contaminated"] == denominator,
                    f"{task} 第 {step} 轮记录总数不符")
            require(math.isclose(row["rate"], 100 * counts[0] / denominator),
                    f"{task} 第 {step} 轮恢复率不符")
        require(series[-1]["correct"] == restored, f"{task} 表 XXII 纠错数不符")


def check_rounds(study):
    """根据逐查询奖励复算有效偏好数，并沿验证分支追踪实际保留状态。"""
    require(len(study["tasks"]) == 223, "训练查询数量不符")
    runs = study["runs"]
    require(set(runs) == {"U0", "U1", "D0", "D1", "M0", "M1", "reset", "disable"},
            "训练分支不完整")
    for name, rows in runs.items():
        fork = name in {"reset", "disable"}
        prior = runs["M1"][4]["val_retained"] if fork else runs["M1"][0]["val_old"]
        start = 6 if fork else 1
        require(len(rows) == 11 - start, f"{name} 轮数异常")
        for step, row in enumerate(rows, start):
            tag = f"{name}/R{step}"
            require(row["round"] == step and len(row["pairs"]) == 223, f"{tag} 配对缺失")
            # 每对包含首选、两步备选、最终备选及两项反馈。保存精度为小数点后六位。
            useful = sum(abs(a - b) > 1e-6 for _, _, _, _, a, b in row["pairs"])
            require(useful == row["useful"], f"{tag} 有效偏好数不符")
            require(row["val_old"] == prior, f"{tag} 未继承保留的验证分数")
            accepted = row["val_trial"] > prior + 1e-10
            require(bool(row["accepted"]) == accepted, f"{tag} 验证决定不符")
            if accepted:
                prior = row["val_trial"]
            require(row["val_retained"] == prior, f"{tag} 回退或保留记录不符")
    curve = study["series"]["loop"]
    require(len(curve) == 101 and all(a >= b for a, b in zip(curve, curve[1:])), "阈值曲线异常")
    require([curve[i] for i in (0, 60, 80)] == [329, 308, 277], "图 13 的联合成功次数不符")


def branch_effect(study):
    """在分支第一次更新之前，用相同的首选与随机备选隔离记忆的影响。"""
    kept = study["runs"]["M1"][5]
    reset = study["runs"]["reset"][0]
    require(kept["round"] == reset["round"] == 6, "分支轮次错位")
    require(kept["val_old"] == reset["val_old"], "分支起点不同")

    def sign(pair):
        gap = pair[4] - pair[5]
        return 0 if abs(gap) <= 1e-6 else (1 if gap > 0 else -1)

    transitions = Counter()
    examples = []
    for i, (before, after) in enumerate(zip(reset["pairs"], kept["pairs"], strict=True)):
        require(before[:3] == after[:3] and before[4] == after[4], f"配对前提不一致 #{i}")
        if before[3] == after[3]:
            require(before == after, f"同一视角反馈不一致 #{i}")
            continue
        change = sign(before), sign(after)
        transitions[change] += 1
        if change == (1, -1):
            examples.append(i)
    require(sum(transitions.values()) == kept["overrides"] == 30, "历史替换数不符")
    require(transitions == {(0, -1): 10, (1, -1): 6, (-1, -1): 14}, "第 6 轮偏好转移不符")
    require(kept["useful"] - reset["useful"] == transitions[0, -1], "有效对数差异不符")
    return transitions, examples


def main():
    data, study = read_replay()
    check_matches(data)
    check_memory(data)
    check_rounds(study)
    changes, queries = branch_effect(study)
    print(f"第 6 轮的 {sum(changes.values())} 次替换：{changes[0, -1]} 次解除平局，"
          f"{changes[1, -1]} 次由首选胜变为备选胜，{changes[-1, -1]} 次仍为备选胜。")
    print("由首选胜变为备选胜的查询序号", queries)
    print("PASS  718 个实拍点，6 种环境划分，15 种策略，70 轮训练记录。")
    print("表 XXI   #4 与 #80 的定位误差已核对。")
    print("表 XXII  排序恢复率：语言 87.50%，实拍 92.95%。")
    print("图 13    定位命中 329 次，附加 60% / 80% 可见性后为 308 / 277 次。")
    print("核验范围为回放内的记录与论文参考值。未重新提取特征或训练模型。")


if __name__ == "__main__":
    main()
