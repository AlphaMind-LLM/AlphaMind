import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_std_dev, ts_min, ts_delay, ts_sum, add, subtract, multiply, divide, adv

def factor_0176(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(returns, ts_rank(vol, 5), 10), 10)) * ((close - open) / (add(high, low) / 2 + 0.001))) / (ts_std_dev(vwap, 20) + 0.001)
    中文描述: 这个创新性因子旨在捕捉股票在量价配合下的短期动量反转潜力。它结合了：1. 收益率与成交量排名的相关性（通过线性衰减强调近期数据）；2. 日内价格波动与价格中值的相对强度；3. 长期成交量加权平均价的波动性。

    具体来说，分子第一部分计算了近10天收益率与近5天成交量排名的相关性，并进行10天线性衰减后取排名。这旨在识别近期价格变化是否得到成交量的有效支撑或背离。如果收益率与成交量排名呈正相关，且排名越高，代表量价同向性越强。如果收益率与成交量排名呈负相关，则可能预示反转。

    分子第二部分是日内收盘价和开盘价的差值除以日内高低价均值，这衡量了日内价格变化的相对强度。正值表示日内上涨，负值表示日内下跌。

    分母使用近20天成交量加权平均价（VWAP）的标准差，用于衡量较长期内的价格稳定性。VWAP的标准差越小，表明价格在此期间越稳定，波动越小。

    最终因子值是“收益率与成交量相关性衰减排名”乘以“日内价格相对强度”，再除以“VWAP的长期波动性”。一个高因子值可能表示股票在近期出现量价配合的显著反转信号，且长期价格趋势相对稳定。

    应用场景：
    * **短期反转策略**：寻找因子值偏高或偏低的股票。例如，因子值很高可能表示经历了量价配合的快速上涨后存在回调风险，或量价背离后的反转机会；因子值很低则可能表示量价配合的快速下跌后有反弹潜力。
    * **量价关系强化**：通过结合收益率与成交量排名，筛选出那些量价关系明确的交易机会。
    * **风险控制**：分子中的波动率部分和分母中的VWAP稳定性考量，有助于在识别反转信号的同时，规避过度波动且难以预测的股票。
    """

    # 分子第一部分：收益率与成交量排名的相关性，线性衰减后取排名
    # ts_rank(vol, 5)
    ts_rank_vol_5 = ts_rank(data['vol'], d=5)
    # ts_corr(returns, ts_rank(vol, 5), 10)
    corr_returns_vol_rank = ts_corr(data['returns'], ts_rank_vol_5, d=10)
    # ts_decay_linear(corr_returns_vol_rank, 10)
    decay_corr_returns_vol_rank = ts_decay_linear(corr_returns_vol_rank, d=10)
    # rank(decay_corr_returns_vol_rank)
    ranked_decay_corr = rank(decay_corr_returns_vol_rank)

    # 分子第二部分：日内价格相对强度 ((close - open) / (add(high, low) / 2 + 0.001))
    # (close - open)
    close_minus_open = subtract(data['close'], data['open'])
    # (high + low) / 2
    high_plus_low_half = divide(add(data['high'], data['low']), 2)
    # (add(high, low) / 2 + 0.001)
    denominator_price_strength = add(high_plus_low_half, 0.001)
    # ((close - open) / (add(high, low) / 2 + 0.001))
    daily_price_strength = divide(close_minus_open, denominator_price_strength)

    # 分子组合
    molecule = multiply(ranked_decay_corr, daily_price_strength)

    # 分母：VWAP的长期波动性 (ts_std_dev(vwap, 20) + 0.001)
    # ts_std_dev(vwap, 20)
    vwap_std_dev = ts_std_dev(data['vwap'], d=20)
    # (ts_std_dev(vwap, 20) + 0.001)
    denominator = add(vwap_std_dev, 0.001)

    # 最终因子值
    factor = divide(molecule, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
