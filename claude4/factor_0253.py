import inspect
import numpy as np
import pandas as pd
from operators import ts_corr, ts_delta, ts_delay, indneutralize, multiply, add, signed_power, ts_decay_linear, abs, inverse, ts_std_dev, rank, adv, divide

def factor_0253(data, **kwargs):
    d1 = kwargs.get('d1', 2)
    d2 = kwargs.get('d2', 2)
    d3 = kwargs.get('d3', 1)
    d4 = kwargs.get('d4', 1)
    d5 = kwargs.get('d5', 5)
    d6 = kwargs.get('d6', 10)
    d7 = kwargs.get('d7', 15)
    d8 = kwargs.get('d8', 20)

    # 分子部分：价格-成交量动量与VWAP的非线性变化
    # ts_corr(ts_delta(close, d1), ts_delay(ts_delta(close, d1), d2)) - 短期收盘价动量
    close_delta = ts_delta(data['close'], d1)
    momentum_corr = ts_corr(close_delta, ts_delay(close_delta, d2))

    # signed_power(ts_delta(vwap, d3), 3) - VWAP的立方变化，放大短期VWAP的剧烈变动
    vwap_delta_cubic = signed_power(ts_delta(data['vwap'], d3), 3)

    # add(momentum_corr, vwap_delta_cubic)
    numerator_base = add(momentum_corr, vwap_delta_cubic)

    # indneutralize(..., data['industry'])
    neutralized_numerator = indneutralize(numerator_base, data['industry'])

    # 分母部分：市场活力与结构稳定性
    # ts_decay_linear(abs(ts_delta(vol, d4)), d5) - 成交量变化衰减
    decayed_vol_delta = ts_decay_linear(abs(ts_delta(data['vol'], d4)), d5)

    # inverse(ts_std_dev(turnover_ratio, d6)) - 换手率标准差的倒数，惩罚波动性
    std_dev_turnover = ts_std_dev(data['turnover_ratio'], d6)
    # 避免除以零，对 std_dev_turnover 进行处理，用一个很小的值代替0
    std_dev_turnover_safe = std_dev_turnover.replace(0, 1e-9)
    inverse_std_dev_turnover = inverse(std_dev_turnover_safe)
    
    # multiply(ts_decay_linear(...), inverse(ts_std_dev(...)))
    volume_stability_component = multiply(decayed_vol_delta, inverse_std_dev_turnover)

    # ts_corr(rank(open), rank(adv(vol, d7)), d8) - 开盘价排名与短期成交额排名相关性
    rank_open_data = rank(data['open'])
    # adv(vol, d7) 计算成交额均值
    adv_vol_data = adv(data['vol'], d7)
    rank_adv_vol_data = rank(adv_vol_data)
    open_adv_corr = ts_corr(rank_open_data, rank_adv_vol_data, d8)
    
    # add(volume_stability_component, open_adv_corr)
    final_denominator = add(volume_stability_component, open_adv_corr)

    # 最终因子 (避免除以零)
    factor = pd.Series(np.nan, index=data.index) 
    valid_final_denom_indices = final_denominator[final_denominator.abs() > 1e-9].index 
    factor.loc[valid_final_denom_indices] = divide(neutralized_numerator.loc[valid_final_denom_indices], final_denominator.loc[valid_final_denom_indices])

    tag = kwargs.get('tag', 'DEFAULT')
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f'F#{factor_name}#{tag}'
    data[factor_col] = factor
    return data.sort_index()