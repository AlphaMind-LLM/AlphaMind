import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_std_dev, sign, ts_delta, log, ts_corr, adv, ts_rank, ts_delay, add, multiply

def factor_0186(data, **kwargs):
    # 1. 自适应波动强度
    # 计算 log(close)
    log_close = log(data['close'])
    # 计算 ts_delta(log(close), 5)
    delta_log_close = ts_delta(log_close, d=5)
    # 计算 sign(ts_delta(log(close), 5))
    sign_delta_log_close = sign(delta_log_close)
    # 计算 log(vol)
    log_vol = log(data['vol'])
    # 计算 sign(ts_delta(log(close), 5)) * log(vol)
    product_signal = multiply(sign_delta_log_close, log_vol)
    # 计算 ts_std_dev(sign(ts_delta(log(close), 5)) * log(vol), 3)
    std_dev_signal = ts_std_dev(product_signal, d=3)
    # 计算 rank(ts_std_dev(sign(ts_delta(log(close), 5)) * log(vol), 3))
    rank_std_dev = rank(std_dev_signal)

    # 2. 量价协同强度
    # 计算 adv(amount)
    adv_amount = adv(data['amount'])
    # 计算 ts_corr(high, adv(amount), 10)
    corr_high_adv_amount = ts_corr(data['high'], adv_amount, d=10)
    # 计算 ts_rank(ts_corr(high, adv(amount), 10), 5)
    ts_rank_corr = ts_rank(corr_high_adv_amount, d=5)

    # 3. 滞后VWAP趋势方向
    # 计算 ts_delta(vwap, 3)
    delta_vwap = ts_delta(data['vwap'], d=3)
    # 计算 ts_delay(ts_delta(vwap, 3), 2)
    delay_delta_vwap = ts_delay(delta_vwap, d=2)
    # 计算 sign(ts_delay(ts_delta(vwap, 3), 2))
    sign_delay_delta_vwap = sign(delay_delta_vwap)

    # 最终因子值
    part1_2_sum = add(rank_std_dev, ts_rank_corr)
    factor = multiply(part1_2_sum, sign_delay_delta_vwap)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()