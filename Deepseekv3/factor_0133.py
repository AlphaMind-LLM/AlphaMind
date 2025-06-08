import inspect
import os
import sys
pd = __import__('pandas')
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_rank, ts_min, adv, add, ts_delta, abs, subtract

def factor_0133(data, **kwargs):
    # 1. 计算 adv10
    adv10 = adv(data['vol'], d=10)

    # 2. 计算 ts_rank(vwap, 7.3)
    ts_rank_vwap = ts_rank(data['vwap'], d=7.3)

    # 3. 计算 ts_rank(adv10, 25.1)
    ts_rank_adv10 = ts_rank(adv10, d=25.1)

    # 4. 计算 ts_corr(ts_rank(vwap, 7.3), ts_rank(adv10, 25.1), 9.6)
    ts_corr_vwap_adv = ts_corr(ts_rank_vwap, ts_rank_adv10, d=9.6)

    # 5. 计算 ts_decay_linear(ts_corr(ts_rank(vwap, 7.3), ts_rank(adv10, 25.1), 9.6), 7.5)
    decay_corr_vwap_adv = ts_decay_linear(ts_corr_vwap_adv, d=7.5)

    # 6. 计算 rank(ts_decay_linear(ts_corr(ts_rank(vwap, 7.3), ts_rank(adv10, 25.1), 9.6), 7.5))
    rank_decay_corr_vwap_adv = rank(decay_corr_vwap_adv)

    # 7. 计算 add(open, close)
    open_close_sum = add(data['open'], data['close'])

    # 8. 计算 ts_delta(add(open, close), 2)
    delta_open_close_sum = ts_delta(open_close_sum, d=2)

    # 9. 计算 abs(ts_delta(add(open, close), 2))
    abs_delta_open_close_sum = abs(delta_open_close_sum)

    # 10. 计算 ts_decay_linear(abs(ts_delta(add(open, close), 2)), 7.5)
    decay_abs_delta_open_close_sum = ts_decay_linear(abs_delta_open_close_sum, d=7.5)

    # 11. 计算 rank(ts_decay_linear(abs(ts_delta(add(open, close), 2)), 7.5))
    rank_decay_abs_delta_open_close_sum = rank(decay_abs_delta_open_close_sum)

    # 12. 计算 ts_min(rank(ts_decay_linear(abs(ts_delta(add(open, close), 2)), 7.5)))
    ts_min_rank_decay_abs_delta = ts_min(rank_decay_abs_delta_open_close_sum, d=10) # d=10 is a default value for ts_min

    # 13. 计算 final factor
    factor = subtract(rank_decay_corr_vwap_adv, ts_min_rank_decay_abs_delta)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
