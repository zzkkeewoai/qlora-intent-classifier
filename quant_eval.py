"""
quant_eval.py —— 量化精度损失评测（fp16 vs GGUF q4_K_M）

【为什么写这个脚本】
    README 的「已知局限」第 2 条写着：量化精度损失未实测。
    这个脚本就是补那一块——把同一批测试样本喂给量化模型，和 fp16 的
    准确率做对比。没有这个对比，就不能说"量化几乎不掉点"。

【当前状态：待运行】
    本地没有 GGUF 模型文件（见 gguf_loader.py 的 FileNotFoundError 提示），
    也没有 fp16 权重，所以**本脚本尚未在本地跑出过真实数字**。
    本文件不包含任何编造的结果。

【运行前提】
    1. GGUF 模型文件（Colab 训练后用 convert_hf_to_gguf.py + llama-quantize 产出）
    2. pip install llama-cpp-python
    3. 测试集 data/intent_test.json（仓库里已有）

【用法】
    # 只测量化侧（fp16 结果从 Colab 拿，填进 FP16_BASELINE）
    python quant_eval.py --gguf output/gguf_model/qwen2.5-7b-q4_K_M.gguf

    # 如果 fp16 侧也能在本机跑（需要 GPU），可加 --fp16 走 transformers 路径
    python quant_eval.py --gguf xxx.gguf --fp16 output/merged_model
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Windows 终端默认 GBK，输出中文/符号会崩（ood_test.py 就踩过这个坑）
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ----------------------------------------------------------------------
# fp16 基线：从 Colab 的评测结果填入。
# 在没填之前保持 None，脚本会明确提示"无法对比"，而不是拿一个假数字算差值。
# ----------------------------------------------------------------------
FP16_BASELINE = None  # 例如 0.86 表示 86%


def load_test_set(path: str):
    """读取测试集，返回 [(query, label), ...]"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"测试集不存在: {path}")
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for r in rows:
        q = r.get("query") or r.get("text") or r.get("input")
        lab = r.get("label") or r.get("intent") or r.get("output")
        if q and lab:
            out.append((q, lab))
    return out


def eval_gguf(model_path: str, samples):
    """用 GGUF 模型跑一遍测试集"""
    from src.inference.gguf_loader import GGUFClassifier

    clf = GGUFClassifier(model_path)
    clf.load()
    if getattr(clf, "_model", None) is None:
        print("⚠️  llama-cpp-python 不可用或模型未加载，无法评测")
        print("    安装：pip install llama-cpp-python")
        return None

    correct = 0
    wrong = []
    for i, (q, label) in enumerate(samples, 1):
        pred = clf.classify(q)["intent"]
        if pred == label:
            correct += 1
        else:
            wrong.append((q, label, pred))
        if i % 50 == 0:
            print(f"    已评测 {i}/{len(samples)} ...")

    acc = correct / len(samples)
    print(f"\n量化模型（GGUF q4_K_M）准确率: {correct}/{len(samples)} = {acc:.2%}")

    if wrong:
        print(f"\n错例（前 10 条）:")
        for q, label, pred in wrong[:10]:
            print(f"    真实={label:<8} 预测={pred:<8} | {q[:34]}")
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description="量化精度损失评测")
    ap.add_argument("--gguf", required=True, help="GGUF 模型路径")
    ap.add_argument("--test", default="data/intent_test.json", help="测试集路径")
    ap.add_argument("--fp16", default=None, help="fp16 模型目录（可选，需要 GPU）")
    args = ap.parse_args()

    if not os.path.exists(args.gguf):
        print(f"❌ GGUF 模型不存在: {args.gguf}")
        print("   本项目本地没有模型文件，需先从 Colab 下载。")
        print("   所以这个脚本目前是「待运行」状态——不要在没有模型的情况下")
        print("   编造任何量化精度数字。")
        return 1

    samples = load_test_set(args.test)
    print(f"测试集: {args.test}  共 {len(samples)} 条\n")

    acc_q = eval_gguf(args.gguf, samples)

    print("\n" + "=" * 64)
    print("量化精度损失对比")
    print("=" * 64)
    print(f"  fp16  基线: {'未提供' if FP16_BASELINE is None else f'{FP16_BASELINE:.2%}'}")
    print(f"  q4_K_M 实测: {'评测失败' if acc_q is None else f'{acc_q:.2%}'}")

    if acc_q is not None and FP16_BASELINE is not None:
        delta = acc_q - FP16_BASELINE
        print(f"  精度变化: {delta:+.2%}")
        print("  解读：这就是「量化掉了多少点」的真实数字，可以直接写进 README。")
    elif acc_q is not None:
        print("\n  ⚠️  fp16 基线未填，无法算差值。")
        print("      去 Colab 用同一测试集跑一遍 fp16，把结果填进本文件顶部的")
        print("      FP16_BASELINE 常量，再重跑本脚本。")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
