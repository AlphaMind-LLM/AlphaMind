import inspect
import numpy as np
from operators import ts_decay_linear, ts_corr, signed_power, rank, ts_delay, ts_delta, ts_sum, adv, ts_rank, abs, multiply, subtract, add, divide

def factor_0162(data, **kwargs):
    """
    数学表达式: Rank((TS_Decay_Linear(TS_Corr(Signed_Power((Low * 0.9 + Close * 0.1), 0.5), (Volume / Adv10), 10), 5) * (1 - Rank(TS_Delay(TS_Delta(Close, 3), 3)))) - (TS_Rank(TS_Decay_Linear(TS_Corr(TS_Sum(Close, 100) / 100, Volume, 20), 15), 10) * ABS(TS_Delta(VWAP, 5))))
    中文描述: 该因子旨在捕捉股价在长期相对平稳或下跌趋势中，短期快速下跌伴随成交量显著放大的反转机会。因子分为两大部分相减：第一部分“短期低位放量超跌/异动信号”用于识别短期内价格跌至低位，并伴随相对放大的成交量，且短期跌势有加速迹象的股票；第二部分“长期趋势稳定性与成交量背离信号”用于筛选掉长期趋势不稳定或长期均价与成交量出现异常相关性的股票，并根据短期VWAP波动进行调整。因子值较高时，可能预示股票在经历快速下跌后，出现成交量配合的超跌信号，存在短期反弹机会。可以用于短期反转策略、量价共振确认和市场情绪指标。
    参数:
    close: 当前收盘价
    low: 当前最低价
    volume: 当前成交量
    vwap: 当前成交量加权平均价
    """

    # 第一部分：短期低位放量超跌/异动信号
    # 1. 计算 (Low * 0.9 + Close * 0.1)
    weighted_price = add(multiply(data['low'], 0.9), multiply(data['close'], 0.1))
    
    # 2. 计算 Signed_Power((Low * 0.9 + Close * 0.1), 0.5)
    signed_power_weighted_price = signed_power(weighted_price, 0.5)

    # 3. 计算 Adv10
    adv10_val = adv(data['vol'], d=10)
    
    # 4. 计算 Volume / Adv10
    volume_ratio = divide(data['vol'], adv10_val)

    # 5. 计算 TS_Corr(Signed_Power((Low * 0.9 + Close * 0.1), 0.5), (Volume / Adv10), 10)
    corr_low_vol_ratio = ts_corr(signed_power_weighted_price, volume_ratio, d=10)

    # 6. 计算 TS_Decay_Linear(corr_low_vol_ratio, 5)
    decay_corr = ts_decay_linear(corr_low_vol_ratio, d=5)

    # 7. 计算 TS_Delta(Close, 3)
    delta_close_3 = ts_delta(data['close'], d=3)

    # 8. 计算 TS_Delay(TS_Delta(Close, 3), 3)
    delay_delta_close_3 = ts_delay(delta_close_3, d=3)

    # 9. 计算 Rank(TS_Delay(TS_Delta(Close, 3), 3))
    rank_delay_delta_close_3 = rank(delay_delta_close_3)

    # 10. 计算 (1 - Rank(TS_Delay(TS_Delta(Close, 3), 3)))
    one_minus_rank_delay_delta = subtract(1, rank_delay_delta_close_3)

    # 11. 组合第一部分
    part1 = multiply(decay_corr, one_minus_rank_delay_delta)

    # 第二部分：长期趋势稳定性与成交量背离信号
    # 1. 计算 TS_Sum(Close, 100) / 100
    avg_close_100 = divide(ts_sum(data['close'], d=100), 100)

    # 2. 计算 TS_Corr(TS_Sum(Close, 100) / 100, Volume, 20)
    corr_avg_vol = ts_corr(avg_close_100, data['vol'], d=20)

    # 3. 计算 TS_Decay_Linear(corr_avg_vol, 15)
    decay_corr_avg_vol = ts_decay_linear(corr_avg_vol, d=15)

    # 4. 计算 TS_Rank(TS_Decay_Linear(corr_avg_vol, 15), 10)
    ts_rank_decay_corr_avg_vol = ts_rank(decay_corr_avg_vol, d=10)

    # 5. 计算 TS_Delta(VWAP, 5)
    delta_vwap_5 = ts_delta(data['vwap'], d=5)

    # 6. 计算 ABS(TS_Delta(VWAP, 5))
    abs_delta_vwap_5 = abs(delta_vwap_5)

    # 7. 组合第二部分
    part2 = multiply(ts_rank_decay_corr_avg_vol, abs_delta_vwap_5)

    # 最终因子计算
    factor = rank(subtract(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
