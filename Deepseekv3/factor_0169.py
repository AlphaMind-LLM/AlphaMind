import inspect
from Deepseekv3.operators import sign, ts_delta, ts_corr, rank, ts_delay, multiply, add, subtract, ts_max, ts_rank, log

def factor_0169(data, **kwargs):
    """
    数学表达式: ((sign(ts_delta(vol, 2)) * ts_corr(high, ts_delay(close, 1), 5)) + rank(ts_delta(vwap - ts_delay(vwap, 2), 3))) - (ts_max(ts_corr(ts_rank(log(vol + 1), 5), ts_rank(vwap, 5), 5), 3))
    中文描述: 本因子旨在捕捉短期量价动量与潜在反转风险的结合效应。其设计灵感来源于对现有因子中量价关系、趋势动量以及非流动性因子的融合与创新。
    """
    # 第一部分：动量捕捉
    # 1. 计算 sign(ts_delta(vol, 2))
    sign_delta_vol = sign(ts_delta(data['vol'], 2))

    # 2. 计算 ts_corr(high, ts_delay(close, 1), 5)
    delayed_close_1 = ts_delay(data['close'], 1)
    corr_high_delayed_close_5 = ts_corr(data['high'], delayed_close_1, 5)

    # 3. 第一部分的第一项: (sign(ts_delta(vol, 2)) * ts_corr(high, ts_delay(close, 1), 5))
    term1_part1 = multiply(sign_delta_vol, corr_high_delayed_close_5)

    # 4. 计算 ((vwap - ts_delay(vwap, 2)))
    delayed_vwap_2 = ts_delay(data['vwap'], 2)
    vwap_diff_stable = subtract(data['vwap'], delayed_vwap_2)

    # 5. 计算 ts_delta(vwap_diff_stable, 3)
    delta_vwap_diff_stable_3 = ts_delta(vwap_diff_stable, 3)

    # 6. 计算 rank(delta_vwap_diff_stable_3)
    rank_delta_vwap_diff_stable = rank(delta_vwap_diff_stable_3, rate=2)

    # 7. 第一部分总和: (term1_part1 + rank_delta_vwap_diff_stable)
    momentum_term = add(term1_part1, rank_delta_vwap_diff_stable)

    # 第二部分：反转风险修正
    # 1. 计算 log(vol + 1)
    log_vol = log(add(data['vol'], 1))

    # 2. 计算 ts_rank(log(vol + 1), 5)
    ts_rank_log_vol_5 = ts_rank(log_vol, 5)

    # 3. 计算 ts_rank(vwap, 5)
    ts_rank_vwap_5 = ts_rank(data['vwap'], 5)

    # 4. 计算 ts_corr(ts_rank(log(vol + 1), 5), ts_rank(vwap, 5), 5)
    corr_rank_vol_vwap_5 = ts_corr(ts_rank_log_vol_5, ts_rank_vwap_5, 5)

    # 5. 计算 ts_max(corr_rank_vol_vwap_5, 3)
    reversal_correction_term = ts_max(corr_rank_vol_vwap_5, 3)
    
    # 最终因子：动量捕捉部分减去反转风险修正部分
    factor = subtract(momentum_term, reversal_correction_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()