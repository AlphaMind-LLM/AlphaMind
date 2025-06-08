import inspect
from Deepseekv3.operators import ts_decay_linear, ts_delta, ts_std_dev, rank, subtract, sign, ts_corr

def factor_0197(data, **kwargs):
    """
    数学表达式: rank(subtract(ts_decay_linear(ts_delta(close, 2.5), 10.0), ts_std_dev(rank(volume), 15.0))) * sign(ts_corr(open, vwap, 7.0))
    中文描述: 该创新因子结合了收盘价的短期变化趋势、成交量的排名波动性以及开盘价与成交量加权平均价的相关性。首先，计算过去2.5天收盘价的变化，并对其进行10天线性衰减，以捕捉短期趋势的衰减效应。接着，计算成交量排名在过去15天内的标准差，用以衡量成交量波动性的幅度。将线性衰减后的收盘价变化与成交量排名标准差的差值进行全市场排序。同时，计算开盘价与成交量加权平均价在过去7天内的相关性，并取其符号。最后，将排序结果与相关性的符号相乘。该因子旨在识别那些收盘价趋势与成交量波动差异较大，并且开盘价与VWAP表现出特定同步或背离的股票。正值可能表示收盘价趋势衰减较快且成交量排名波动较小，同时开盘价与VWAP同向变化；负值则表示相反情况。
    应用场景：
    1. 捕捉短期价格和成交量行为的复合指标，用于识别市场情绪和资金流动的细微变化。
    2. 结合股票的基本面数据，筛选出可能被低估或高估的股票。
    3. 作为高频交易策略的一部分，利用其对市场微观结构变化的敏感性。
    """
    # 1. 计算 ts_delta(close, 2.5)
    data_ts_delta_close = ts_delta(data['close'], 2.5)
    
    # 2. 计算 ts_decay_linear(ts_delta(close, 2.5), 10.0)
    data_decay_linear_close_delta = ts_decay_linear(data_ts_delta_close, 10.0)
    
    # 3. 计算 rank(volume)
    data_rank_volume = rank(data['vol'])
    
    # 4. 计算 ts_std_dev(rank(volume), 15.0)
    data_std_dev_rank_volume = ts_std_dev(data_rank_volume, 15.0)
    
    # 5. 计算 subtract(ts_decay_linear(ts_delta(close, 2.5), 10.0), ts_std_dev(rank(volume), 15.0))
    data_diff = subtract(data_decay_linear_close_delta, data_std_dev_rank_volume)
    
    # 6. 计算 rank(subtract(ts_decay_linear(ts_delta(close, 2.5), 10.0), ts_std_dev(rank(volume), 15.0)))
    data_rank_diff = rank(data_diff)
    
    # 7. 计算 ts_corr(open, vwap, 7.0)
    data_ts_corr_open_vwap = ts_corr(data['open'], data['vwap'], 7.0)
    
    # 8. 计算 sign(ts_corr(open, vwap, 7.0))
    data_sign_corr = sign(data_ts_corr_open_vwap)
    
    # 9. 最终因子表达式
    factor = data_rank_diff * data_sign_corr

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()