import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank, ts_sum, sign, divide, adv

def factor_0366(data, **kwargs):
    """
    数学表达式: ((ts_corr(ts_delta(vwap, 1), ts_std_dev(close, 5), 10) + rank(ts_decay_linear(ts_rank(volume, 5), 10))) * (sign(ts_sum(returns, 20)))) * (divide(volume, adv(vol, 20)) > 1 ? 2 : 1)
    中文描述: DynamicVolatilityVolumeTrend (动态波动量能趋势因子) 旨在综合评估股票的短期价格波动、成交量动态变化以及中长期收益趋势，并根据成交量与平均成交量的比率进行动态加权。该因子致力于捕捉那些在特定市场环境下，价格波动与量能趋势协同的股票。创新点体现在以下几个方面：
    1.  **VWAP日变化与收盘价波动相关性**：核心部分计算VWAP的日变化与过去5天的收盘价标准差在10天窗口内的相关性。这与factor_0010和factor_0312类似，但更侧重于VWAP作为 '真实' 价格的变化与收盘价的离散程度之间的关系。高相关性可能表明VWAP的变化与市场整体波动保持一致，反之则可能存在异常。
    2.  **线性衰减成交量排名动量**：引入了成交量在5天内的排名，并进行10天的线性衰减处理，再对其结果进行排名。这借鉴了factor_0221和factor_0099中对成交量排名和线性衰减的应用，强调近期成交量的相对活跃度对当前市场情绪的影响。
    3.  **多周期收益趋势判断**：通过计算过去20天收益率的总和并取符号（`sign(ts_sum(returns, 20))`），为因子引入一个中期趋势的方向性判断。与上一个因子的改进点一致，该方法简洁有效地纳入了趋势信息，避免了噪声。
    4.  **成交量比率动态乘数**：引入一个动态乘数 `(divide(volume, adv(vol, 20)) > 1 ? 2 : 1)`。这个乘数根据当日成交量与过去20日平均成交量（adv20）的比率进行调整。如果当日成交量高于过去20天平均成交量，因子值会翻倍，表明在放量情况下信号强度更高；如果成交量低于或等于平均水平，则权重为1。这借鉴了factor_0099中对成交量的比率考量，并将其作为因子信号的放大器，以突显高成交量下的有效信号。这与上次改进的思路一致，但调整了权重逻辑，使其在活跃交易时提供更强的信号。

    应用场景包括：
    1.  **捕捉强势放量趋势机会**：当因子值显著为正且成交量活跃时，可作为买入信号，表明股票在积极的趋势中，并且受到量能的支撑。
    2.  **识别弱势缩量信号**：当因子值显著为负且成交量较低时，可能预示着下跌趋势中的量能不足，可作为卖出或观望信号。
    3.  **多因子策略集成**：作为一个结合了量价、趋势和波动性的多维度因子，可以有效地与其他互补因子结合，提升选股策略的稳健性和收益。
    """

    # 1. VWAP日变化与收盘价波动相关性
    delta_vwap_1 = ts_delta(data['vwap'], d=1)
    std_dev_close_5 = ts_std_dev(data['close'], d=5)
    corr_vwap_volatility = ts_corr(delta_vwap_1, std_dev_close_5, d=10)

    # 2. 线性衰减成交量排名动量
    ranked_volume_5 = ts_rank(data['vol'], d=5)
    decayed_ranked_volume_10 = ts_decay_linear(ranked_volume_5, d=10)
    ranked_decayed_volume = rank(decayed_ranked_volume_10)
    
    # 3. 多周期收益趋势判断
    sum_returns_20 = ts_sum(data['returns'], d=20)
    trend_signal = sign(sum_returns_20)

    # 4. 成交量比率动态乘数
    adv_vol_20 = adv(data['vol'], d=20)
    volume_ratio = divide(data['vol'], adv_vol_20)
    dynamic_multiplier = np.where(volume_ratio > 1, 2.0, 1.0)

    # 组合因子
    factor = (corr_vwap_volatility + ranked_decayed_volume) * trend_signal * dynamic_multiplier

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
