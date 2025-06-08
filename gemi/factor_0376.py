import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_std_dev, ts_rank, add, multiply

def factor_0376(data, **kwargs):
    """
    数学表达式: add(rank(ts_decay_linear(ts_corr(close, ts_delta(vwap, 1), 10), 10)), multiply(-1, ts_rank(ts_std_dev(returns, 5), 5)))
    中文描述: 该因子旨在捕捉市场短期价格动量和波动性反转的协同效应，通过综合考量价格与成交量加权平均价的动态关系，以及收益率的波动性。因子表达式由两部分加和构成：

    第一部分（趋势动量衰减信号）：计算收盘价（close）与成交量加权平均价（vwap）1日差分（ts_delta(vwap, 1)，反映日内价格动量）在过去10天的相关性。这个相关性捕捉了收盘价与短期价格动量之间的协同性。然后，对这一相关性序列进行10天的线性衰减处理（ts_decay_linear），使得近期的数据对结果影响更大，最后对衰减后的结果进行跨截面排名（rank）。这一部分衡量了股票近期价格趋势与动量的强度和持续性，衰减处理强调了最近的市场行为。

    第二部分（波动性反转信号）：计算过去5天收益率（returns）的标准差（ts_std_dev(returns, 5)），这代表了股票的短期波动性。然后，对这个波动性序列进行过去5天的时序排名（ts_rank），并取负号。这一部分旨在捕捉波动性的反转信号，通常极端的低波动性可能预示着未来波动性的增加，而高波动性可能预示着波动性的下降。负号处理使得高波动性（高ts_rank值）导致因子值降低，暗示潜在的反转。

    最终，将第一部分和第二部分的标准化结果相加。因子值越高，可能预示着股票具有较强的短期趋势动量和潜在的低波动性反转机会（即波动性可能上升）。因子值越低，可能预示着趋势动量减弱，且波动性可能处于较高水平，暗示潜在的均值回归或价格反转信号。这个因子试图结合动量和波动性的互补信息，寻找新的交易机会。

    应用场景：
    1. 短期趋势跟踪与反转结合：当因子值较高时，可作为短期趋势延续的信号；当因子值较低时，结合市场背景，可能预示着超卖/超买导致的均值回归机会。
    2. 波动性管理：因子中融入了波动性考量，有助于识别波动性处于极端水平的股票，辅助风险控制。
    3. 市场情绪捕捉：价格动量和波动性往往与市场情绪相关，因子可间接反映市场对股票的短期情绪变化。
    """

    # 第一部分：趋势动量衰减信号
    # 1. 计算 vwap 的1日差分
    vwap_delta_1 = ts_delta(data['vwap'], d=1)
    # 2. 计算 close 与 vwap_delta_1 的10日相关性
    corr_close_vwap_delta = ts_corr(data['close'], vwap_delta_1, d=10)
    # 3. 对相关性进行10日线性衰减
    decay_corr = ts_decay_linear(corr_close_vwap_delta, d=10)
    # 4. 对衰减后的结果进行排名
    part1 = rank(decay_corr)

    # 第二部分：波动性反转信号
    # 1. 计算 returns 的5日标准差
    std_dev_returns = ts_std_dev(data['returns'], d=5)
    # 2. 对标准差进行5日时序排名
    ts_rank_std_dev_returns = ts_rank(std_dev_returns, d=5)
    # 3. 对时序排名取负
    part2 = multiply(-1, ts_rank_std_dev_returns)

    # 最终因子计算：两部分相加
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()