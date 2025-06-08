import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_corr, ts_sum, ts_delta, signed_power, ts_std_dev, multiply

def factor_0126(data, **kwargs):
    """
    数学表达式: rank(ts_corr(ts_delta(vwap, 3), ts_sum(vol, 7), 5)) * ts_corr(rank(returns), signed_power(ts_std_dev(close, 10), 2), 6)
    中文描述: 该因子结合了加权平均价的动量、成交量的累积、收益率的排名以及收盘价波动率的高阶信息。它计算了过去5天内，加权平均价在3日延迟后的变化与7日成交量累计值的相关性排名；同时，它还计算了收益率排名与过去10天收盘价标准差平方值的相关性，然后将这两个相关性指标相乘。该因子旨在捕捉市场中价量关系的动态变化，特别是当价格趋势与成交量变化协同或背离时。应用场景：1. 捕捉价量背离：当加权平均价动量与成交量累积的相关性排名较高，同时收益率排名与波动率相关性较低时，可能预示着趋势的延续或反转。2. 寻找稳健的动量：该因子可能识别出那些在动量持续、且波动率得到一定控制的股票。3. 适应性交易策略：通过调整 ts_delta 的周期（3）、ts_sum 的周期（7）、以及 ts_corr 的窗口（5和6），可以适应不同市场周期和趋势类型。
    """
    # 1. 计算 ts_delta(vwap, 3)
    vwap_delta_3 = ts_delta(data['vwap'], d=3)

    # 2. 计算 ts_sum(vol, 7)
    vol_sum_7 = ts_sum(data['vol'], d=7)

    # 3. 计算 ts_corr(vwap_delta_3, vol_sum_7, 5)
    corr_vwap_vol = ts_corr(vwap_delta_3, vol_sum_7, d=5)

    # 4. 计算 rank(ts_corr(vwap_delta_3, vol_sum_7, 5))
    rank_corr_vwap_vol = rank(corr_vwap_vol)

    # 5. 计算 rank(returns)
    rank_returns = rank(data['returns'])

    # 6. 计算 ts_std_dev(close, 10)
    std_dev_close_10 = ts_std_dev(data['close'], d=10)

    # 7. 计算 signed_power(ts_std_dev(close, 10), 2)
    signed_power_std_dev_close = signed_power(std_dev_close_10, 2)

    # 8. 计算 ts_corr(rank(returns), signed_power(ts_std_dev(close, 10), 2), 6)
    corr_returns_volatility = ts_corr(rank_returns, signed_power_std_dev_close, d=6)

    # 9. 将两个部分相乘
    factor = multiply(rank_corr_vwap_vol, corr_returns_volatility)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()