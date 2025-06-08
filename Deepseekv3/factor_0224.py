import inspect
from Deepseekv3.operators import ts_max, subtract, ts_rank, signed_power, ts_delta, ts_decay_linear, indneutralize, adv, ts_corr, multiply, add, rank, reverse, abs

def factor_0224(data, **kwargs):
    # 核心动量与趋势强度捕捉
    # 1. 计算 ts_max(vwap, 20.0)
    max_vwap_20 = ts_max(data['vwap'], d=20.0)
    # 2. 计算 (vwap - ts_max(vwap, 20.0))
    vwap_diff_from_max = subtract(data['vwap'], max_vwap_20)
    # 3. 计算 ts_rank((vwap - ts_max(vwap, 20.0)), 30.0)
    rank_vwap_diff = ts_rank(vwap_diff_from_max, d=30.0)
    # 4. 计算 ts_delta(close, 7.0)
    close_delta_7 = ts_delta(data['close'], d=7.0)
    # 5. 计算 ts_decay_linear(ts_delta(close, 7.0), 10.0)
    decay_linear_close_delta = ts_decay_linear(close_delta_7, d=10.0)
    # 6. 计算 signed_power(ts_rank(...), ts_decay_linear(...))
    momentum_signal = signed_power(rank_vwap_diff, decay_linear_close_delta)

    # 市场关注度与低位反转调节
    # 1. 计算 adv(vol, 90)
    adv_vol_90 = adv(data['vol'], d=90)
    # 2. 计算 indneutralize(high, industry)
    neutral_high = indneutralize(data['high'], data['industry'])
    # 3. 计算 ts_corr(indneutralize(high, industry), adv(vol, 90), 25.0)
    high_adv_corr = ts_corr(neutral_high, adv_vol_90, d=25.0)
    # 4. 计算 ts_decay_linear(ts_corr(...), 25.0)
    decay_linear_corr = ts_decay_linear(high_adv_corr, d=25.0)
    # 5. 计算 ts_rank(ts_decay_linear(...), 15.0)
    attention_rank = ts_rank(decay_linear_corr, d=15.0)

    # 6. 计算 (close * 0.6) + (vwap * (1 - 0.6))
    weighted_avg_price = add(multiply(data['close'], 0.6), multiply(data['vwap'], subtract(1, 0.6)))
    # 7. 计算 ts_delta((close * 0.6) + (vwap * (1 - 0.6)), 5.0)
    delta_weighted_avg = ts_delta(weighted_avg_price, d=5.0)

    # 8. 计算 rank(low)
    rank_low_val = rank(data['low'])
    # 9. abs(ts_rank(rank(low), 15.0))
    abs_ts_rank_low = abs(ts_rank(rank_low_val, d=15.0))
    # 10. reverse(abs(ts_rank(rank(low), 15.0)))
    reversed_abs_ts_rank_low = reverse(abs_ts_rank_low)
    # 11. multiply(ts_delta(...), reverse(abs(...)))
    reversal_component = multiply(delta_weighted_avg, reversed_abs_ts_rank_low)

    # 12. add(attention_rank, reversal_component)
    attention_and_reversal_signal = add(attention_rank, reversal_component)

    # 最终因子：核心动量信号与关注度及反转信号相乘
    factor = multiply(momentum_signal, attention_and_reversal_signal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()