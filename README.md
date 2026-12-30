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

## 订单扩大后，尾部优势还在吗？

在同一批 30 个交易日内，按母单占历史日均成交量的比例分组，用含余单惩罚的成本重算尾部均值。按 90% 分位截取尾部，BTC 的 2% 订单比历史 VWAP 少 75.56 bp，8% 订单却多 41.91 bp。ETH 两种订单的差值分别为 −61.12 和 +111.89 bp。逐次删除一天并重新确定尾部成员，四组差值方向均保持一致。该检查说明结果对单个日期的敏感程度；新增日期或市场的泛化表现仍待检验。

运行 `python tail_stability.py` 可从逐日成本重算 80%、90%、95% 三档风险水平和逐日删除区间。[完整数学方法](METHODS.md) · [12 组稳定性结果](results/tail_stability.csv)
