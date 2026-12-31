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

## 第二重循环 · 跨任务配置继承

    python3 -B -m unittest discover -v
    python3 -B transfer.py --out transfer-results --shuffles 30

这里的 12 个任务在 harness/tasks.json 中定义。每个任务都使用不同的 Euler 与 Heun 惩罚系数，T01 同原始 demo。若方法系数为 a，步数为 N，则 d=a(10/N)^2，模拟 PSNR 为 30-d，模拟 SSIM 为 0.9-0.02d。固定搜索种子 1337，改变任务的评分函数。任务系数只供评估器和事后核验使用。

- cold 每次从头搜索。warm 把上一任务 warm 最优配置作为本任务首个候选。两组重测基线，首个候选占用 10 轮预算中的一轮。若上一任务只保留基线，则直接按原规则提案。
- 只传递方法和步数，附带来源 ID。每个新任务重置分数、边界和最优状态。轮次 0 的基线不计为候选，计入累计 NFE。若继承方案质量不达标，保留新任务基线并继续搜索。每个任务结束后刷新 memory.json。
- 可用 --tasks next.json --memory-in transfer-results/memory.json --out next-run 接续另一批任务。next.json 沿用 tasks.json 格式，使用新任务 ID。程序只保存上一个 ID，跨批次去重由实验清单负责。
- 首次从空记忆启动时，T01 是共享起点，不计入迁移统计。固定 T01，分别用种子 0 至 29 重排其余 11 项，形成 330 次配对交接。它们重复使用同一任务集合，不代表 330 个独立样本。

### 如何核对

看每个 task_XX 的 incoming.json 和 outgoing.json，再查看 warm/history.jsonl 与 cold/history.jsonl。T03 的 E40 复评未达标，下一轮得到 E45。T10 继承 E30 虽达标却延迟找到 E25，展示负迁移。

pairs.csv 和 shuffled.csv 逐项记录理论 NFE。first_pass 为首个候选达标，best_1 是第一轮结束后保留的配置成本，hit_round 是事后枚举确认首次命中最优的轮次。summary.json 中 mean_hit_round 仅在全部命中时报告。mean_curve 对第 1 到 10 轮保留成本取平均，mean_total 对每任务累计 NFE 取平均。

默认顺序 11 次交接中，首候选达标次数从 2 增至 8，平均首次命中轮次从 5.09 降至 3.64。重排后分别为 5.09 与 4.97 轮，继承组累计 NFE 略高。满预算时两组最终配置成本相同。结论仅覆盖合成任务，改进器规则保持固定。
