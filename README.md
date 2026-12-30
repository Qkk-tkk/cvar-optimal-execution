# CVaR 最优执行

怎样用更高的平均执行成本换取更低的尾部风险？

[查看在线作品](https://vwap-execution-study-fmq.ingeniousmeringue16.chatgpt.site/)

## 做了什么

使用 BTC、ETH 的 104,256 根五分钟行情，构造 20 条历史量价路径，每小时重算执行计划。比较 5 种方案，完成 780 组历史与合成压力实验。BTC 小订单测试中，CVaR 方案尾部成本为 95.79bp，历史 VWAP 为 171.35bp；平均成本分别为 5.17bp、1.16bp。

## 文件与运行

先安装 requirements.txt，再运行 python check.py。完整实验依次运行 python run.py、python scenario_snapshot.py、python build.py。数据快照在 data，逐日结果和示例订单在 results。

## 结果边界

成交成本使用模拟假设；6 月数据属于回溯研究，压力事件为合成变换。

新增研究代码使用 AI 辅助开发。
