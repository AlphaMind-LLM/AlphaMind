import inspect
import numpy as np
from operators import ts_corr, ts_rank, ts_decay_linear, ts_delta, adv, ts_max, rank, abs, ts_std_dev, divide

def factor_0117(data, **kwargs):
    # Left part: Price Momentum vs. Volume Trend Correlation
    # ts_delta(close, 3): 计算收盘价3日差分，反映短期价格动量
    data_ts_delta_close = ts_delta(data['close'], 3)
    # ts_decay_linear(ts_delta(close, 3), 10): 对短期价格动量进行10日线性衰减
    data_decay_linear_delta_close = ts_decay_linear(data_ts_delta_close, 10)
    # ts_rank(ts_decay_linear(ts_delta(close, 3), 10), 20): 对衰减后的价格动量进行20日排名
    rank_decay_linear_delta_close = ts_rank(data_decay_linear_delta_close, 20)

    # adv(vol, 60): 计算60日成交量均值，反映长期成交量趋势
    data_adv_vol_60 = adv(data['vol'], d=60)
    # ts_rank(adv(vol, 60), 10): 对60日成交量均值进行10日排名
    rank_adv_vol_60 = ts_rank(data_adv_vol_60, 15)

    # ts_corr(rank_decay_linear_delta_close, rank_adv_vol_60, 20): 计算两者20日相关系数
    corr_part = ts_corr(rank_decay_linear_delta_close, rank_adv_vol_60, 20)
    # (-1 * ts_corr(...))
    left_factor_part = -1 * corr_part

    # Right part: Intraday Volatility and Relative Trade Flow
    # abs(open - close): 日内波动幅度
    intraday_vol = abs(data['open'] - data['close'])
    # ts_std_dev(vwap, 5): 5日VWAP标准差，反映VWAP稳定性
    vwap_std_dev = ts_std_dev(data['vwap'], 5)
    # (abs(open - close) / ts_std_dev(vwap, 5)): 日内波动强度相对于VWAP稳定性
    normalized_intraday_vol = divide(intraday_vol, vwap_std_dev)
    # ts_decay_linear(normalized_intraday_vol, 12): 对归一化日内波动进行12日线性衰减
    decay_linear_norm_intraday_vol = ts_decay_linear(normalized_intraday_vol, 12)
    # rank(decay_linear_norm_intraday_vol)
    rank_decay_norm_intraday_vol = rank(decay_linear_norm_intraday_vol, 2)
    # ts_max(rank_decay_norm_intraday_vol)
    ts_max_rank_intraday_vol = ts_max(rank_decay_norm_intraday_vol, 10)

    # volume / adv(amount, 90): 当前成交量与90日平均成交额的比率，反映相对交易流量
    adv_amount_90 = adv(data['amount'], d=90)
    relative_trade_flow = divide(data['vol'], adv_amount_90)
    # ts_decay_linear(relative_trade_flow, 10): 对相对交易流量进行10日线性衰减
    decay_linear_relative_trade_flow = ts_decay_linear(relative_trade_flow, 10)
    # ts_rank(decay_linear_relative_trade_flow, 15)
    ts_rank_decay_relative_trade_flow = ts_rank(decay_linear_relative_trade_flow, 15)

    # max(ts_max_rank_intraday_vol, ts_rank_decay_relative_trade_flow)
    right_factor_part = np.maximum(ts_max_rank_intraday_vol, ts_rank_decay_relative_trade_flow)

    # Combine parts
    factor = left_factor_part + right_factor_part

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()