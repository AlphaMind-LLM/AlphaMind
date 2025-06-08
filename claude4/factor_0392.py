import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_delta, ts_rank, divide, log, ts_std_dev, subtract

def factor_0392(data, **kwargs):
    """
    数学表达式: multiply(rank(ts_decay_linear(ts_corr(vwap, ts_delta(close, 5), 10), 10)), subtract(ts_rank(divide(log(volume), ts_std_dev(returns, 7)), 7), rank(ts_delta(low, 3))))
    中文描述: 该创新因子 DynamicTrendReversalVwap 旨在捕捉价格趋势的延续性、成交量活跃度在风险调整后的强度以及低点反转信号，以识别在健康调整后可能迎来上升的股票。因子结合了时间衰减、相关性、对数化和排名等多种操作，构成如下：

    1. **趋势延续性与VWAP关联性衰减排名 (rank(ts_decay_linear(ts_corr(vwap, ts_delta(close, 5), 10), 10)))**：
       - `ts_corr(vwap, ts_delta(close, 5), 10)`：计算成交量加权平均价（vwap）与过去5日收盘价变化量在10日内的相关性。这部分旨在衡量成交量驱动的价格趋势与实际价格变动的同步性。如果近期VWAP与收盘价变化高度正相关，意味着成交量有效地支持了价格的上涨或下跌趋势。
       - `ts_decay_linear(..., 10)`：对上述相关性进行10日线性衰减处理。赋予最新数据更高的权重，更灵敏地捕捉近期趋势的强度变化。这借鉴了 factor_0161 和 factor_0289 中对时间衰减的运用，强调更近期的信息。
       - `rank(...)`：对衰减后的相关性进行截面排名。标准化处理有助于识别近期趋势延续性相对较强的股票。
       此部分旨识别那些近期VWAP趋势与收盘价变化协同性强且具有短期延续力的股票。

    2. **风险调整后的成交量活跃度比率的时序排名 (ts_rank(divide(log(volume), ts_std_dev(returns, 7)), 7))**：
       - `log(volume)`：对成交量取自然对数以平滑极端值并使其分布更接近正态，更好地反映交易活跃度。这借鉴了 factor_0161 中对成交量的优化。
       - `ts_std_dev(returns, 7)`: 相较于上次迭代的`returns * abs(vwap)`，本次直接使用`returns`的7日标准差作为波动性衡量。这是因为`returns`是直接反映价格变动的指标，其标准差能更纯粹地捕捉短期波动性，避免`abs(vwap)`可能引入的非线性或对有效价格区间的隐含假设，从而降低计算复杂性并可能提高其在捕捉实际波动上的精确度。缩短窗口期到7天是为了更聚焦于短期波动，与动量因子对波动率的运用类似。
       - `divide(log(volume), ts_std_dev(returns, 7))`：将对数化成交量除以风险调整后的短期价格标准差。这个比率旨在衡量在给定风险调整波动下，成交量活跃度的相对强度。较高的比值可能意味着市场在相对高效波动中，交投依然活跃，或者在剧烈波动中，成交量有显著放大，捕获波动与流动性的耦合。
       - `ts_rank(..., 7)`：对上述比率进行7日时间序列排名。这使得该指标能够反映股票自身在历史上，成交量活跃度相对于风险调整波动率的效率。
       此部分旨在识别那些风险调整后成交量活跃度与价格波动性关系良好的股票，尤其偏好在相对稳健波动下仍保持高活跃度的标的。

    3. **低点反转信号排名 (rank(ts_delta(low, 3)))**：
       - `ts_delta(low, 3)`：计算3日最低价差值，旨在捕捉最低价的短期变化。其排名旨在寻找那些最低价近期持续抬升或跌势放缓的股票，预示可能的底部支撑形成或抛压减缓。这部分来源于对factor_0161中`rank(ts_delta(high,3))`的反向思考，关注低位支撑而非高位反转。

    **最终因子构成**：
    该因子通过将“趋势延续性与VWAP关联性衰减排名”与“风险调整后的成交量活跃度比率的时序排名”减去“低点反转信号排名”的结果相乘。这种乘法与减法的组合结构旨在：
    - 筛选出趋势健康、VWAP支撑良好的股票（第一部分）。
    - 在此基础上，偏好那些成交量在风险调整波动率背景下表现活跃/高效，并且最低价出现积极变化的股票，从而识别可能从健康调整中走出，或正在形成有效支撑的股票。

    **应用场景**：
    1. **短期趋势判断与反转捕捉**：高因子值可能预示股票在现有趋势中得到持续支撑，并且在量价关系和内部价格结构上表现出向上突破/企稳迹象。适用于趋势跟踪策略中的“回踩买入”或“蓄势待发”信号。
    2. **量价共振优化与风险考量**：综合了更细致的VWAP、收盘价、成交量和最低价信息，并引入了风险调整的波动率，提供更稳健的量价共振判断。
    3. **多因子模型增强**：可作为现有动量、反转或流动性因子池的补充，尤其适用于需要综合考量价格趋势健康度、成交量有效性、潜在价格支撑和风险调整的策略。
    """

    # 1. 趋势延续性与VWAP关联性衰减排名
    corr_vwap_close_delta = ts_corr(data['vwap'], ts_delta(data['close'], d=5), d=10)
    decay_linear_corr = ts_decay_linear(corr_vwap_close_delta, d=10)
    rank_decay_corr = rank(decay_linear_corr)

    # 2. 风险调整后的成交量活跃度比率的时序排名
    log_volume = log(data['vol'])
    std_dev_returns = ts_std_dev(data['returns'], d=7)

    # 避免除以零或非常小的数导致inf/NaN，可以在ts_std_dev结果上加一个很小的常数
    # 或者在divide中处理，这里假设operators.divide会处理除零问题，或者std_dev不会为0
    volume_volatility_ratio = divide(log_volume, std_dev_returns)
    ts_rank_volume_volatility = ts_rank(volume_volatility_ratio, d=7)

    # 3. 低点反转信号排名
    delta_low = ts_delta(data['low'], d=3)
    rank_delta_low = rank(delta_low)

    # 最终因子构成
    factor = rank_decay_corr * subtract(ts_rank_volume_volatility, rank_delta_low)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
