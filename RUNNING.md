# 路径情景与CVaR尾部风险下的最优执行
AI辅助研究作品。Python>=3.10，需要NumPy、SciPy。
安装 pip install -r requirements.txt
运行 python check.py
运行 python run.py
运行 python scenario_snapshot.py
运行 python build.py
再次运行 python check.py 核对完整结果。
打开index.html查看离线报告。在线版下载按钮面向已发布文件。
python run.py --smoke仅运行每资产第一个测试日，会覆盖结果；
恢复完整交付需重新运行run.py和build.py。
data为半年交易所原始数据和官方校验，无需网络也能复现。
base_model.py复用前版经过检查的数据读取、因果预测与单点优化。
tail_model.py包含完整路径生成、CVaR目标与解析梯度。
run.py做6月回溯评估和明确标记的合成压力测试。
results含daily.csv、summary.csv、example_decisions.csv、example_trades.csv与report.json。
METHODS.md给出数学表达、样本边界、成本假设和个人贡献说明。
