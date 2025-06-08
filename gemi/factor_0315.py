import inspect
import numpy as np
from operators import rank, ts_corr, ts_min, ts_max, multiply, divide, subtract, add, ts_decay_linear, ts_delta, ts_rank, adv

def factor_0315(data, **kwargs):
    # 价格动量与成交量活跃度背离模块
    # 1. 计算 ts_delta(close, 5)
    data_ts_delta_close_5 = ts_delta(data['close'], 5)
    # 2. 计算 ts_decay_linear(ts_delta(close, 5), 10)
    data_decayed_delta_close = ts_decay_linear(data_ts_delta_close_5, d=10)
    # 3. 计算 rank(ts_decay_linear(ts_delta(close, 5), 10))
    rank_decayed_delta_close = rank(data_decayed_delta_close, rate=2)

    # 4. 计算 adv(volume, 20)
    data_adv20_vol = adv(data['vol'], d=20)
    # 5. 计算 volume / adv(volume, 20)
    data_vol_div_adv20 = divide(data['vol'], data_adv20_vol)
    # 6. 计算 ts_rank(volume / adv(volume, 20), 10)
    data_ts_rank_vol_ratio = ts_rank(data_vol_div_adv20, d=10)
    # 7. 计算 rank(ts_rank(volume / adv(volume, 20), 10))
    rank_ts_rank_vol_ratio = rank(data_ts_rank_vol_ratio, rate=2)

    # 8. 计算 ts_corr(rank_decayed_delta_close, rank_ts_rank_vol_ratio, 7)
    corr_part1 = ts_corr(rank_decayed_delta_close, rank_ts_rank_vol_ratio, d=7)
    # 9. 计算 -1 * corr_part1
    neg_corr_part1 = multiply(-1, corr_part1)

    # 价格相对位置与成交量关系模块
    # 1. 计算 ts_min(low, 12)
    data_ts_min_low = ts_min(data['low'], d=12)
    # 2. 计算 ts_max(high, 12)
    data_ts_max_high = ts_max(data['high'], d=12)
    # 3. 计算 (ts_max(high, 12) - ts_min(low, 12))
    data_diff_high_low = subtract(data_ts_max_high, data_ts_min_low)
    # 4. 计算 (close - ts_min(low, 12))
    data_close_minus_min_low = subtract(data['close'], data_ts_min_low)
    # 5. 计算 ((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12)))
    # 避免除以零，对 data_diff_high_low 进行处理, 设定一个极小值
    data_normalized_price_pos = divide(data_close_minus_min_low, data_diff_high_low.replace(0, np.nan).fillna(1e-6)) 
    # 6. 计算 rank(((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))))
    rank_price_pos = rank(data_normalized_price_pos, rate=2)
    # 7. 计算 rank(volume)
    rank_volume = rank(data['vol'], rate=2)
    # 8. 计算 ts_corr(rank_price_pos, rank_volume, 6)
    corr_part2 = ts_corr(rank_price_pos, rank_volume, d=6)
    # 9. 计算 -1 * corr_part2
    neg_corr_part2 = multiply(-1, corr_part2)

    # VWAP与收盘价相对强弱震荡模块
    # 1. 计算 (vwap - close)
    data_vwap_minus_close = subtract(data['vwap'], data['close'])
    # 2. 计算 rank((vwap - close))
    rank_vwap_minus_close = rank(data_vwap_minus_close, rate=2)
    # 3. 计算 (vwap + close)
    data_vwap_plus_close = add(data['vwap'], data['close'])
    # 4. 计算 rank((vwap + close))
    rank_vwap_plus_close = rank(data_vwap_plus_close, rate=2)
    # 5. 计算 (rank((vwap - close)) / rank((vwap + close)))
    # 避免除以零，对 rank_vwap_plus_close 进行处理, 设定一个极小值
    vwap_oscillator = divide(rank_vwap_minus_close, rank_vwap_plus_close.replace(0, np.nan).fillna(1e-6))

    # 最终因子表达式
    # 确保分母不为零
    denominator = vwap_oscillator.replace(0, np.nan).fillna(1e-6)
    factor = divide(multiply(neg_corr_part1, neg_corr_part2), denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()