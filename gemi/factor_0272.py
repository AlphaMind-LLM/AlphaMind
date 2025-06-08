import inspect
import numpy as np
from operators import rank, ts_corr, ts_std_dev, ts_delta, ts_decay_linear, ts_rank

def factor_0272(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_std_dev(high, 10), ts_delta(vwap, 5), 15)) < ts_rank(ts_decay_linear(ts_corr(rank(close), ts_corr(vol, open, 5), 7), 10)))
    中文描述: 本创新性因子“DynamicVolatilityTrend”旨在捕捉短期价格波动性与VWAP价格动量之间的关系，并结合收盘价的等级与成交量和开盘价相关性的线性衰减趋势。该因子融合了价格波动、动量和多层量价关系，以识别具有特定动态特征的市场信号。它首先计算过去10日最高价的标准差（衡量短期波动性）与5日VWAP变化量（衡量价格动量）在15日内的相关性，并对该相关性进行排序。这部分旨在寻找价格波动和短期动量之间的协同或背离。接着，因子计算收盘价等级与成交量和开盘价之间5日相关性的线性衰减值，并对该衰减值进行10日的时间排名。这部分通过引入线性衰减，关注近期成交量与开盘价相关性对收盘价等级的影响，并赋予最近数据更高的权重。最后，如果短期波动性与动量相关性的排序小于收盘价等级与衰减相关性的时间排名，则因子值为1，否则为0。当因子值为1时，可能预示着价格波动与动量呈现特定模式（如波动性增加但动量减弱），同时近期量价关系也呈现出特定衰减趋势，这可能指向潜在的市场转折点或趋势强化。
    """
    # 1. 计算 ts_std_dev(high, 10): 过去10日最高价的标准差 (衡量短期波动性)
    std_dev_high = ts_std_dev(data['high'], d=10)

    # 2. 计算 ts_delta(vwap, 5): 5日VWAP变化量 (衡量价格动量)
    delta_vwap = ts_delta(data['vwap'], d=5)

    # 3. 计算 ts_corr(ts_std_dev(high, 10), ts_delta(vwap, 5), 15): 两者在15日内的相关性
    corr_vol_mom = ts_corr(std_dev_high, delta_vwap, d=15)

    # 4. 计算 rank(ts_corr(ts_std_dev(high, 10), ts_delta(vwap, 5), 15)): 对相关性进行排序
    rank_corr_vol_mom = rank(corr_vol_mom)

    # 5. 计算 ts_corr(vol, open, 5): 成交量和开盘价之间5日内的相关性
    corr_vol_open = ts_corr(data['vol'], data['open'], d=5)

    # 6. 计算 rank(close): 收盘价的排序
    rank_close = rank(data['close'])

    # 7. 计算 ts_corr(rank(close), ts_corr(vol, open, 5), 7): 收盘价等级与成交量/开盘价相关性在7日内的相关性
    corr_rank_close_vol_open_corr = ts_corr(rank_close, corr_vol_open, d=7)

    # 8. 计算 ts_decay_linear(... , 10): 对7中相关性进行10日线性衰减
    decay_corr = ts_decay_linear(corr_rank_close_vol_open_corr, d=10)

    # 9. 计算 ts_rank(ts_decay_linear(...), 10): 对衰减值进行10日时间排名
    ts_rank_decay_corr = ts_rank(decay_corr, d=10)

    # 10. 最终因子表达式: rank(...) < ts_rank(...)
    factor = (rank_corr_vol_mom < ts_rank_decay_corr).astype(int)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor

    return data.sort_index()