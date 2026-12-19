# exp_a5aa785d / b8 / c4 → c7
仓库根运行（生成时输出目录须不存在，复现请换新 c 名）。
```
.venv311/bin/python -B v3b/control3/run.py c6 .16 -.1 1.5 .8 1.5 .025 .1
.venv311/bin/python -B v3b/control3/search.py 0 12
.venv311/bin/python -B v3b/control3/run.py c7 .2 -.1 1.5 .8 1.5 .018 .1
bash v3b/control3/tests.sh c7
```
c6 会话通过但单跑 hip=0.81694 未过 R9。最终搜索先短跑筛 hip，再仅回放会话，断言首次参考平移速度超过 1 前 q 与 c4 逐值相同。hip.jsonl 参数为 excursion,bias,feedback,hip；结果依次为桥延迟帧、跑段最大速度误差及双内收帧数（按 schedule 交错），最后单跑 hip；空为筛掉。其余 jsonl 是早期探索记录（search 为差动反馈，pitch 为共同髋俯仰，short 为增加单跑筛选）。

c7 仅共享 PD 目标残差：快速段髋外展、腿幅速度项及沿参考方向的速度误差限幅反馈，两髋同向修正。无标签/时间分支。完整重跑 7/7，核验标准输出见 c7.log，以 suite summary.json 的最终 gates 为准（几何子报告非最终评分）。
