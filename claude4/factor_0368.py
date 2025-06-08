import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, add, multiply, adv, rank, ts_delta, ts_delay, abs, subtract

def factor_0368(data, **kwargs):
    """
    数学表达式: rank(add(ts_decay_linear(ts_corr(ts_rank(close, 7), ts_rank(adv20, 7), 12), 6), multiply(abs(ts_delta(ts_delay(high, 1), 3)), subtract(0, ts_corr(vol, low, 8)))))
    中文描述: VolPriceMomentumCorrection因子旨在捕捉价格和成交量排名的衰减相关性，并结合最高价的滞后变化和成交量与最低价的反向相关性来识别市场动能的潜在修正。该因子由两部分组成：第一部分计算收盘价和短期平均成交额的秩相关性，并进行线性衰减加权，旨在识别量价关系中的潜在趋势和稳定性；第二部分通过计算经过一日滞后的最高价的短期（3日）绝对变化量，并与成交量和最低价在短期内的反向相关性相乘，旨在捕捉价格异常波动和量价关系背离带来的潜在修正信号。最终，将两部分加权合并后进行全局排序。高因子值可能预示着量价关系趋于稳定，同时存在价格过度反应后的修正或反转机会，可用于识别趋势突破、动量延续或反转机会，也可作为机器学习模型的输入特征。
    参数:
    close: 收盘价
    adv: 平均成交额
    high: 最高价
    vol: 成交量
    low: 最低价
    """

    # 第一部分：量价关系的衰减相关性
    # 1. 计算短期平均成交额 (adv20)
    adv20 = adv(data['vol'], 20)

    # 2. 计算收盘价的7日时间序列排名
    ts_rank_close = ts_rank(data['close'], d=7)

    # 3. 计算adv20的7日时间序列排名
    ts_rank_adv20 = ts_rank(adv20, d=7)

    # 4. 计算收盘价排名和成交额排名的12日相关性
    corr_close_adv = ts_corr(ts_rank_close, ts_rank_adv20, d=12)

    # 5. 对相关性进行6日线性衰减
    decayed_corr_signal = ts_decay_linear(corr_close_adv, d=6)

    # 第二部分：价格修正与量价背离信号
    # 1. 计算滞后1日的最高价
    lagged_high = ts_delay(data['high'], d=1)

    # 2. 计算滞后最高价的3日差分，并取绝对值
    abs_delta_lagged_high = abs(ts_delta(lagged_high, d=3))

    # 3. 计算成交量与最低价的8日相关性
    corr_vol_low = ts_corr(data['vol'], data['low'], d=8)

    # 4. 计算-1 * (成交量与最低价的相关性) 来捕捉反向关系
    neg_corr_vol_low = subtract(0, corr_vol_low)
    
    # 5. 将价格修正信号与量价背离信号相乘
    momentum_correction_signal = multiply(abs_delta_lagged_high, neg_corr_vol_low)

    # 组合两个信号
    combined_signal = add(decayed_corr_signal, momentum_correction_signal)

    # 对总和进行全局排序，得到最终因子值
    factor = rank(combined_signal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
