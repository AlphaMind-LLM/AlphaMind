import inspect
from Deepseekv3.operators import ts_rank, ts_decay_linear, ts_corr, ts_std_dev, rank, ts_delta, add, divide

def factor_0217(data, **kwargs):
    """
    数学表达式: (ts_rank(ts_decay_linear(ts_corr(ts_std_dev(vwap, 20), volume, 15), 10), 5) + rank(ts_delta(add(high, low), 5))) / 2
    中文描述: 该因子旨在捕捉结合了成交量加权平均价（VWAP）波动性与成交量之间的动态相关性及其线性衰减排名，并融合了最高价和最低价均值的短期价格动量排名。具体来说，因子首先计算过去20天VWAP的标准差与成交量在过去15天内的相关性，然后对该相关性序列进行10天的线性衰减加权，并取其在过去5天内的排名；接着，计算过去5天最高价和最低价均值的变化量，并对其进行排名。最后将这两部分相加并除以2。较高的因子值可能预示着VWAP波动相对较大且与成交量呈现特定正相关时（结合线性衰减凸显近期趋势），同时价格均值也呈现积极动量，可能捕捉到市场情绪的活跃和趋势的延续。该因子可应用于：1. 识别具有高波动与成交量同步性的股票，可能预示趋势加强；2. 作为多因子策略的输入，特别是用于捕捉短期市场情绪和价格动量的复合信号；3. 辅助判断市场潜在的超买或超卖区域，尤其是在波动性驱动的市场中。
    """

    # Component 1: Volatility-Volume Correlation with Decay and Ranking
    # 1.1 Calculate ts_std_dev(vwap, 20)
    vwap_std_dev = ts_std_dev(data['vwap'], 20)

    # 1.2 Calculate ts_corr(vwap_std_dev, volume, 15)
    corr_vwap_vol = ts_corr(vwap_std_dev, data['vol'], 15)

    # 1.3 Calculate ts_decay_linear(corr_vwap_vol, 10)
    decayed_corr = ts_decay_linear(corr_vwap_vol, 10)

    # 1.4 Calculate ts_rank(decayed_corr, 5)
    rank_comp1 = ts_rank(decayed_corr, 5)

    # Component 2: Price Momentum Ranking
    # 2.1 Calculate (high + low)
    high_plus_low = add(data['high'], data['low'])

    # 2.2 Calculate ts_delta(high_plus_low, 5)
    delta_price = ts_delta(high_plus_low, 5)

    # 2.3 Calculate rank(delta_price)
    rank_comp2 = rank(delta_price)

    # Combine the two components
    combined_components = add(rank_comp1, rank_comp2)
    factor = divide(combined_components, 2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()