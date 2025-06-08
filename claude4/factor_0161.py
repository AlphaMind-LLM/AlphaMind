import inspect
import numpy as np
from operators import rank, divide, multiply, subtract, ts_decay_linear, ts_rank, log, ts_std_dev, ts_delta

def factor_0161(data, **kwargs):
    """
    数学表达式: subtract(multiply(rank(ts_decay_linear(vwap, 10)), ts_rank(divide(log(volume), ts_std_dev(close, 5)), 7)), rank(ts_delta(high, 3)))
    中文描述: 该创新因子旨在捕捉短期量价动量、波动性与价格反转的复合效应。它首先计算过去10日成交量加权平均价(vwap)的线性衰减值的排序，这部分旨在衡量近期价格趋势的强度并赋予近期数据更高权重。然后，计算当日成交量的自然对数与过去5日收盘价标准差的比率的7日时间序列排名，其中对成交量取对数以平滑其极端值，并引入了价格波动性作为衡量市场不确定性或活跃度的指标。接着，将这两部分相乘，形成一个综合性的量价-波动性动量指标。最后，减去最高价3日差值的排序，引入对价格高点反转的考量，旨在识别潜在的顶部反转信号。该因子值较高可能预示着强劲的上升动能、成交量配合以及潜在的价格反转机会。

    应用场景：
    1. 短期趋势跟踪与反转：当因子值较高时，可能预示股票存在短期动量和潜在反转机会，可作为买入信号；反之，当因子值较低时，可能预示下跌动能和潜在反转，可作为卖出信号。
    2. 波动性过滤：结合了波动率信息，有助于在市场波动加剧或平稳时调整策略。
    3. 选股策略：与其他基本面或技术因子结合，筛选出具有特定量价特征的股票。
    """

    # 参考 factor_0046, factor_0016, factor_0059, factor_0061 的思路
    # 基于上次的评估结果，IC均值较低，说明因子捕获市场信号的能力不足，可能原因在于：
    # 1. 简单时序差分可能信号过于噪声。
    # 2. 成交量直接使用可能受到极端值影响过大。
    # 3. 价格反转部分可能与动量部分信号冲突。
    # 4. 未能充分利用价格波动信息。

    # 创新点：
    # 1. 'ts_decay_linear(vwap, 10)' 替代原始的vwap差分，引入时间衰减，赋予近期vwap更高权重，强化趋势捕捉能力，同时降低噪声影响。
    # 2. 'log(volume)' 对成交量进行对数处理，平滑极端成交量数据，使其更稳定地反映交易活跃度，降低少数大额交易的扰动。
    # 3. 'ts_std_dev(close, 5)' 引入近期收盘价标准差，衡量市场波动性，将成交量与波动性结合，以捕捉在特定波动环境下的量价关系。高阶矩因子在研究中被证明是有效的。
    # 4. 'ts_delta(high, 3)' 使用最高价的差值而非收盘价，更直接地捕捉价格高点的变化，可能更能预示短期内的顶部反转，且通过rank处理，更关注相对位置。

    # 1. 计算 ts_decay_linear(vwap, 10)
    vwap_decay = ts_decay_linear(data['vwap'], d=10)
    # 2. 计算 rank(vwap_decay)
    rank_vwap_decay = rank(vwap_decay)

    # 3. 计算 log(volume)
    log_volume = log(data['vol'])
    # 4. 计算 ts_std_dev(close, 5)
    close_std_dev = ts_std_dev(data['close'], d=5)
    # 5. 计算 divide(log(volume), ts_std_dev(close, 5))
    # 避免除以零或非常小的数导致inf/NaN，可以在ts_std_dev结果上加一个很小的常数，或者在divide中处理
    # 这里依赖operators是否处理了0值，如果operators能处理，则无需额外处理
    term_volume_volatility_ratio = divide(log_volume, close_std_dev)
    # 6. 计算 ts_rank(term_volume_volatility_ratio, 7)
    ts_rank_volume_volatility = ts_rank(term_volume_volatility_ratio, d=7)

    # 7. 第一部分：multiply(rank(vwap_decay), ts_rank_volume_volatility)
    term1 = multiply(rank_vwap_decay, ts_rank_volume_volatility)

    # 8. 计算 ts_delta(high, 3)
    delta_high = ts_delta(data['high'], d=3)
    # 9. 计算 rank(ts_delta(high, 3))
    rank_delta_high = rank(delta_high)

    # 10. 最终因子表达式
    factor = subtract(term1, rank_delta_high)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()