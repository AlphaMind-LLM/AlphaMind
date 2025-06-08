import inspect
import numpy as np
from operators import rank, ts_rank, ts_delta, signed_power, ts_corr, ts_decay_linear, ts_std_dev, add, subtract, multiply, divide, abs

def factor_0168(data, **kwargs):
    """
    数学表达式: rank(add(multiply(rank(signed_power(ts_delta(ts_rank(close, 10), 5), 3)), subtract(0, 1)), multiply(ts_decay_linear(ts_corr(returns, amount, 40), 20), 0.8), rank(ts_std_dev(divide(abs(subtract(close, open)), close), 10))))
    中文描述: DynamicReversalMomentumVolumeSynergy因子旨在捕捉市场短期反转动能与中长期量价资金协同效应双重特征的股票。它通过结合以下三部分创新性组成：
    
    1.  **短期反转动能与波动率：** (rank(signed_power(ts_delta(ts_rank(close, 10), 5), 3)) * -1) + rank(ts_std_dev(abs(close-open)/close, 10))。
        -   `ts_rank(close, 10)`：计算过去10天收盘价的时间序列排名，捕捉短期价格趋势。
        -   `ts_delta(..., 5)`：计算该排名的5日变化量，反映短期趋势变化速度。
        -   `signed_power(..., 3)`：对变化量进行立方并保留符号，放大趋势反转的信号，使其更敏感。
        -   `rank(...) * -1`：对反转信号进行逆序排名并取负，使得价格短期表现越差（或超涨越明显），且反转势能越大，该部分值越高，以捕捉反转机会。
        -   `ts_std_dev(abs(close-open)/close, 10)`：计算过去10天归一化日内波幅（(close-open)/close的绝对值）的标准差，反映日内波动的稳定性。对其进行排名，旨在识别日内波动相对收敛（标准差小）或释放（标准差大）的股票。

    2.  **资金共振：** `multiply(ts_decay_linear(ts_corr(returns, amount, 40), 20), 0.8)`。
        -   `ts_corr(returns, amount, 40)`：计算过去40天收益率(`returns`)与成交额(`amount`)的相关性，用成交额而非成交量，更准确地反映资金流向与价格变动的协同程度。
        -   `ts_decay_linear(..., 20)`：对上述相关性进行20天的线性衰减加权，赋予近期量价关系更大的权重，提高因子对市场变化的敏感度。
        -   `0.8`：赋予该项权重，调整其对最终因子值的贡献。

    3.  **波动韧性：** `rank(ts_std_dev(divide(abs(subtract(close, open)), close), 10))`。
        -   `abs(subtract(close, open))`：计算日内收盘价与开盘价的绝对差值，代表日内波幅。
        -   `divide(..., close)`：将日内波幅归一化，消除股价差异的影响，得到归一化日内波幅。
        -   `ts_std_dev(..., 10)`：计算归一化日内波幅在过去10天的标准差，反映日内波动率的稳定性或韧性。当价格在短期波动中表现出一定的收敛性（标准差不大），同时其他信号指向反转时，可能预示着更强的动能。
        -   `rank(...)`：对波动率标准差进行排名，识别波动率特征相对独特的个股。

    应用场景：
    1.  捕捉短期反转机会： 因子高值可能指示股票经历短期下跌后出现企稳迹象，或短期超涨后动能衰竭，伴随量价的积极配合，预示反转。
    2.  识别资金主导的趋势： 量价协同部分有助于验证当前价格走势是否得到资金的有效支持，避免假突破。
    3.  结合波动率管理风险： 波动率韧性部分可以帮助筛选出在价格变动时，波动模式健康或具备特定韧性的股票，优化风险收益。
    4.  多维度组合构建： 作为综合性因子，可与其他基本面或估值因子结合，用于构建更稳健、多维度的Alpha策略。

    参数：
    -   短期势能时间序列排名周期：10天
    -   短期势能变化量周期：5天
    -   收益率与成交额相关性周期：40天
    -   相关性线性衰减周期：20天
    -   归一化日内波幅标准差周期：10天
    -   资金共振部分权重：0.8
    """

    # 1. 短期反转动能
    ts_rank_close_10 = ts_rank(data['close'], d=10)
    ts_delta_ts_rank_5 = ts_delta(ts_rank_close_10, d=5)
    signed_power_delta = signed_power(ts_delta_ts_rank_5, y=3)
    part1_momentum = multiply(rank(signed_power_delta, rate=2), subtract(0, 1)) # 逆序排名并取负，捕获反转

    # 2. 资金共振
    ts_corr_returns_amount_40 = ts_corr(data['returns'], data['amount'], d=40)
    linear_decay_corr = ts_decay_linear(ts_corr_returns_amount_40, d=20)
    weighted_volume_synergy = multiply(linear_decay_corr, 0.8)

    # 3. 波动韧性
    abs_daily_range = abs(subtract(data['close'], data['open']))
    normalized_abs_daily_range = divide(abs_daily_range, data['close'])
    std_dev_normalized_range = ts_std_dev(normalized_abs_daily_range, d=10)
    part3_volatility_resilience = rank(std_dev_normalized_range, rate=2)

    # 最终因子组合：将三部分相加，然后进行最终排名
    factor_combined_sum = add(add(part1_momentum, weighted_volume_synergy), part3_volatility_resilience)
    factor = rank(factor_combined_sum, rate=2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()