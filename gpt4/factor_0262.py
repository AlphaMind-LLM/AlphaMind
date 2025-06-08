import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_delta, ts_std_dev, divide, subtract, multiply

def factor_0262(data, **kwargs):
    """
    数学表达式: subtract(multiply(ts_rank(ts_decay_linear(ts_corr(rank(ts_delta(vwap, 1)), ts_corr(vol, total_mv, 10)), 7), 7), rank(ts_std_dev(divide(subtract(high, low), open), 15))), ts_corr(rank(close), rank(ts_delta(returns, 5)), 10))
    中文描述: 该因子旨在捕捉市场中VWAP价格变动与量能和市值的协同性、高低价差日内波动率，以及长期收盘价动量衰减之间的复杂关系。它通过整合多维度的市场信号，试图识别出潜在的结构性变化和交易机会。具体计算分为两个主要部分：第一部分（'V-MV协同波动'）首先计算VWAP日度变化量的截面排名，并与成交量和总市值（而非成交额，引入总市值考量公司规模对量价关系的影响）的10日相关性进行7日衰减相关性分析，再进行7日时间序列排名，以反映价格趋势与量价和市值协同的动态强度。接着，它与过去15天内基于开盘价的日内高低价差比率的标准差的截面排名相乘，以衡量与波动性和不确定性相关的因素（使用开盘价作为基准，关注开盘情绪下的日内波动）。第二部分（'长期动量扭曲'）则着重于长期价格动量的扭曲。它计算过去10天内，收盘价的截面排名与过去5日收益率变化量截面排名之间的相关性。最终，因子将'V-MV协同波动'减去'长期动量扭曲'。较高的因子值可能预示着，在短期VWAP波动与量能和市值协同性较强，且伴随较高的日内波动率，同时长期价格动量出现扭曲（例如衰减或反向），这种复合信号可能预示着市场存在结构性变化，或进入一个高不确定性、潜在反转或新趋势确立的阶段。较低的因子值则可能表明市场行为更加一致和稳定，趋势可能延续。
    """

    # 'V-MV协同波动' 部分
    # 计算VWAP的日度变化量
    vwap_delta = ts_delta(data['vwap'], 1)
    # 对VWAP日度变化量进行截面排名
    rank_vwap_delta = rank(vwap_delta)

    # 计算成交量和总市值的10日相关性 (创新点：引入total_mv替代amount)
    corr_vol_total_mv = ts_corr(data['vol'], data['total_mv'], 10)

    # 对VWAP日度变化量排名与成交量和市值相关性进行7日衰减相关性分析
    decay_corr_vwap_vol_mv = ts_decay_linear(ts_corr(rank_vwap_delta, corr_vol_total_mv, 7), 7)

    # 对衰减相关性进行7日时间序列排名
    ts_rank_vwap_vol_mv = ts_rank(decay_corr_vwap_vol_mv, 7)

    # 计算日内高低价差占开盘价的比例 (创新点：使用open作为基准衡量日内波动，关注开盘情绪)
    daily_range_ratio_open = divide(subtract(data['high'], data['low']), data['open'])

    # 计算日内波动率比例在过去15天内的标准差
    std_dev_volatility_open = ts_std_dev(daily_range_ratio_open, 15)

    # 对标准差进行截面排名
    rank_std_dev_volatility_open = rank(std_dev_volatility_open)

    # 将两部分相乘得到 'V-MV协同波动'
    v_mv_synergy_volatility = multiply(ts_rank_vwap_vol_mv, rank_std_dev_volatility_open)

    # '长期动量扭曲' 部分
    # 计算收盘价的截面排名
    rank_close = rank(data['close'])
    # 计算过去5日收益率变化量
    returns_delta_5 = ts_delta(data['returns'], 5)
    # 对过去5日收益率变化量进行截面排名
    rank_returns_delta_5 = rank(returns_delta_5)

    # 计算收盘价排名与过去5日收益率变化量排名之间的10日相关性 (创新点：捕捉长期动量衰减而非短期动量)
    corr_close_returns_delta_5 = ts_corr(rank_close, rank_returns_delta_5, 10)

    # 最终因子计算： 'V-MV协同波动' 减去 '长期动量扭曲'
    factor = subtract(v_mv_synergy_volatility, corr_close_returns_delta_5)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
