# Med-Trans-RSI · 最小反馈闭环（课程模拟版）

本目录可独立运行，Python 3.9+，仅用标准库。无需联网、模型、GPU 或病例。
从本地 RSI 项目保留了 harness/agent.py、配置、测试和 run_rsi.run 主循环。
入口仅保留模拟模式。所有质量得分均由解析函数给出，NFE 为按 JCT 规则计算的理论量。
未在本实验中生成任何医学影像。当前策略利用历史调整提案，不修改自身代码。

## 在本目录执行

    python3 -B -m unittest -v harness.test_loop
    python3 -B reproduce.py --out results
    python3 -B run_rsi.py --policy adaptive --output single_demo

输出目录须为新目录。第三行是可选的单次运行，改为 random 可切换策略。
RSI-demo.ipynb 内嵌同一份代码，上传到 Colab 后可直接全部运行，不需要挂载 Drive。
重复运行全部单元会产生新的临时目录。需要保留结果时，下载末尾显示的 ZIP。

## 检查方法

1. adaptive、random 两个目录包含 1337 号种子下的 history.jsonl、best.json 和逐轮提案。基线 Heun 50，另有 10 轮无放回搜索。先比较质量，再比较理论 NFE。
2. intervention 仅将第 1 轮的得分改成 (30, 0.9)，与 adaptive 的第 2 轮提案比较。该组的虚拟达标记录不进入性能统计。
3. grid.csv 独立列出 20 个候选供事后核验。枚举结果不传回策略。
4. seeds.csv 为种子 0 至 99 的 200 次运行。hit 为空表示未找到全局最优。total 含基线。traces.csv 为 2200 条逐轮记录，summary.json 提供汇总。
5. 本次 Python 3.9.6 下的核对值为第 2 轮 Euler 40，干预后 Euler 10。种子扫描中两组分别 100、57 次命中。解释器版本变化可能改变伪随机序列。所有种子共用同一评分面，不能解释为不同病例。

修改实验需同步检查 harness/experiment.json、测试断言和报告，尤其是默认种子和预算。
