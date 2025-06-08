import inspect
import numpy as np
from operators import rank, ts_covariance, ts_decay_linear, adv, ts_rank, ts_corr, multiply, ts_sum, ts_delta, subtract, add, log, abs, ts_std_dev, divide

def factor_0363(data, **kwargs):
    """
    数学表达式: divide(subtract(ts_rank(ts_covariance(rank(high), ts_decay_linear(adv(vol, 10), 5), 10), 5), multiply(rank(ts_corr(open, vwap, 15)), ts_sum(ts_delta(close, 3), 5))), add(log(abs(ts_delta(vwap, 1))), ts_std_dev(vwap, 5)))
    中文描述: VolPriceSentimentTrend_VWAPVolatility_Adjusted因子旨在综合捕捉股票的量价动能、市场情绪，并对其进行VWAP波动性的调整。该因子基于factor_0224（VolPriceSentimentTrend）的核心逻辑，通过减去其第二部分来捕捉整体量价情绪趋势，并创新性地引入VWAP的短期波动性和变化率作为分母进行调整。分母部分结合了VWAP的日间变化绝对值的对数和VWAP的短期标准差，旨在量化成交量加权平均价的波动程度和活跃性。通过引入分母，我们认为可以过滤掉那些由VWAP剧烈波动而非真实量价情绪驱动的信号。较高的因子值可能表明良好的量价配合和健康的市场情绪趋势，同时VWAP波动相对稳定；较低的因子值可能暗示量价背离、市场情绪异常，或者VWAP波动剧烈导致信号被稀释或反转。该因子适用于趋势跟踪、动量策略，以及作为多因子模型中的情绪和波动性控制指标。
    参数解释:
    - `data`: 包含股票市场数据的DataFrame，至少包括'high', 'open', 'close', 'vol', 'vwap'等字段。
    """

    # 分子部分 (来自 factor_0224 的核心逻辑)
    # 第一部分：最高价与短期成交额的协方差排名
    # 1. 计算adv(vol, 10) (10日平均成交量)
    adv_vol_10 = adv(data['vol'], d=10)
    
    # 2. 计算adv_vol_10的5日线性衰减
    decay_adv_vol = ts_decay_linear(adv_vol_10, d=5)

    # 3. 计算rank(high)
    rank_high = rank(data['high'])

    # 4. 计算rank_high与decay_adv_vol在10天内的协方差
    covariance_high_vol = ts_covariance(rank_high, decay_adv_vol, d=10)

    # 5. 计算协方差在5天内的序列排名
    first_part = ts_rank(covariance_high_vol, d=5)

    # 第二部分：开盘价/VWAP相关性排名与短期价格累积变化
    # 1. 计算ts_corr(open, vwap, 15)
    corr_open_vwap = ts_corr(data['open'], data['vwap'], d=15)

    # 2. 计算ts_corr(open, vwap, 15)的排名
    rank_corr_open_vwap = rank(corr_open_vwap)

    # 3. 计算ts_delta(close, 3)
    delta_close_3 = ts_delta(data['close'], d=3)

    # 4. 计算ts_sum(delta_close_3, 5)
    sum_delta_close = ts_sum(delta_close_3, d=5)

    # 5. 将第二部分的两个子成分相乘
    second_part = multiply(rank_corr_open_vwap, sum_delta_close)

    # 计算分子：第一部分减去第二部分
    numerator = subtract(first_part, second_part)

    # 分母部分 (创新性地引入VWAP的波动性)
    # 1. 计算VWAP的日间变化绝对值
    delta_vwap_abs = abs(ts_delta(data['vwap'], d=1))

    # 2. 对VWAP变化绝对值取对数，避免极端值影响
    log_delta_vwap = log(delta_vwap_abs)
    
    # 3. 计算VWAP的短期标准差
    std_dev_vwap = ts_std_dev(data['vwap'], d=5)

    # 4. 计算分母：VWAP日间变化绝对值的对数加上VWAP的短期标准差
    # 加上一个很小的常数epsilon，避免log(0)或除以0
    denominator = add(log_delta_vwap, std_dev_vwap + 1e-6)

    # 最终因子值：分子除以分母
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()