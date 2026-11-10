# Joule MJ1 MSCC：cell 1 / RPT200

本目录保存一次连续 1000 圈的 P2D 运行。输入来源、11D/7D 参数、显式状态假设和 solver 设定见 `inputs.json`；一次准备过程见 `preparation.json`；每个 action branch/cycle 的原始 Gymnasium 结果见对应 JSON；全量完成、失败与未尝试状态见 `summary.json`。

当前状态：`completed`。`summary.json` 核实 1000/1000 圈完成，失败 0、未尝试 0，准备过程完成。reward 固定为 0 且未启用；该等温运行不表示热安全验证，也不发出参数真值或科学判定。它沿用 47012 的 RPT200 同源 11D、100→200 的 7D log10 后验均值、既有隐态/边界假设和动作 `[1.5,1,0.75,0.5]`，不是终点条件 SBI、EOL 或多动作稳定性结果。

文件由 `scripts/joule_mj1_mscc.py` 写入。保留完整 named-event 轨迹及求解 traceback；不得覆盖本目录。
