import inspect
import numpy as np
from operators import rank, ts_std_dev, subtract, ts_delta, multiply, ts_corr, add

def factor_0116(data, **kwargs):
    """
    数学表达式: rank(subtract(ts_std_dev(returns, 10), ts_std_dev(returns, 2))) + rank(multiply(ts_delta(close, 5), ts_corr(high, volume, 3)))
    中文描述: VolatilityTrendReversalMomentum因子旨在捕捉波动率的短期趋势反转与价格及成交量动量之间的复合信号。该因子由两部分组成：第一部分，计算近期（10天）收益率标准差与超短期（2天）收益率标准差的差值，并对其进行排序，以识别波动率的短期趋势变化，差值越大可能表明波动率正在从低点回升或高点回落。第二部分，计算收盘价的5天变化量与最高价和成交量在3天内的相关性的乘积，并对其进行排序，以此衡量价格动量与资金流动的协同效应。这两部分的简单加和赋予了该因子综合考量市场动态的能力。因子值越小，可能预示着股票波动率趋势趋于稳定或反转向上，且价格动能与资金流动表现积极，可能代表买入机会。反之，因子值越大，可能意味着波动率持续下降或价格动能减弱，预示着风险。该因子适用于捕捉市场转折点，可用于短线趋势交易或作为机器学习模型的特征，以预测股票的反转或趋势延续。
    """
    # 波动率趋势反转部分
    # 1. 计算 ts_std_dev(returns, 10)
    std_dev_10 = ts_std_dev(data['returns'], 10)
    # 2. 计算 ts_std_dev(returns, 2)
    std_dev_2 = ts_std_dev(data['returns'], 2)
    # 3. 计算 subtract(ts_std_dev(returns, 10), ts_std_dev(returns, 2))
    vol_diff = subtract(std_dev_10, std_dev_2)
    # 4. 对波动率差值进行排序
    rank_vol_diff = rank(vol_diff, rate=2)

    # 价格与成交量动量部分
    # 5. 计算 ts_delta(close, 5)
    delta_close_5 = ts_delta(data['close'], 5)
    # 6. 计算 ts_corr(high, vol, 3)
    corr_high_vol_3 = ts_corr(data['high'], data['vol'], 3)
    # 7. 计算 multiply(ts_delta(close, 5), ts_corr(high, vol, 3))
    momentum_component = multiply(delta_close_5, corr_high_vol_3)
    # 8. 对动量部分进行排序
    rank_momentum_component = rank(momentum_component, rate=2)

    # 9. 组合两部分并求和
    factor = add(rank_vol_diff, rank_momentum_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()