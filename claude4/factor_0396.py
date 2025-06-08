import inspect
import numpy as np
from operators import add, subtract, multiply, divide, rank, ts_delta, ts_corr, ts_sum, ts_std_dev, ts_scale, ts_decay_linear, ts_rank, ts_delay, adv, sign, inverse

def factor_0396(data, **kwargs):
    # 1. 短期价格反转信号
    delta_close_5 = subtract(data['close'], ts_delay(data['close'], d=5))
    rank_delta_close = rank(delta_close_5)

    # 2. 资金流轨迹与成交量协同
    rank_vol = rank(data['vol'])
    delay_vwap_3 = ts_delay(data['vwap'], d=3)
    rank_delay_vwap = rank(delay_vwap_3)
    corr_vol_vwap = ts_corr(rank_vol, rank_delay_vwap, d=10)

    # 3. 市场广度与交易活跃度趋势差异
    ts_rank_vwap_10 = ts_rank(data['vwap'], d=10)
    adv_amount_10 = adv(data['amount'], d=10)
    ts_rank_adv_amount_10 = ts_rank(adv_amount_10, d=10)
    diff_ts_ranks = subtract(ts_rank_vwap_10, ts_rank_adv_amount_10)
    sign_diff_ts_ranks = sign(diff_ts_ranks)

    # 4. 波动率规避
    std_dev_returns_20 = ts_std_dev(data['returns'], d=20)
    denominator = add(1, std_dev_returns_20)

    # 组合因子
    part1_2_sum = add(rank_delta_close, corr_vol_vwap)
    numerator = multiply(part1_2_sum, sign_diff_ts_ranks)
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
