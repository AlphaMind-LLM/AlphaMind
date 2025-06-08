import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_decay_linear, ts_delta, ts_std_dev, ts_corr, ts_rank, add, subtract, multiply, divide, indneutralize, signed_power, adv

def factor_0377(data, **kwargs):
    """
    数学表达式: subtract(divide(rank(ts_decay_linear(ts_delta(indneutralize(close, IndClass.industry), 2.5), 9.0)), add(rank(ts_std_dev(close, 20)), 1e-6)), multiply(signed_power(ts_corr(returns, ts_rank(vol, 6), 11), 0.75), divide(add(close, open), add(high, low))))
    中文描述: 本因子旨在捕捉经过行业中性化处理的短期价格动量/反转趋势与量价关系稳定性的更深层动态。它在参考因子0252的基础上，结合了0176和0122的一些核心思想，旨在构建一个更具鲁棒性和前瞻性的量价动量因子。因子由两部分构成并相减。第一部分借鉴了因子0252的前半段，通过对行业中性化后的收盘价进行差分和线性衰减后排序，并与收盘价的历史标准差排名进行比值，旨在衡量价格趋势的强度及其波动率的相对高低。这里我们对差分和衰减参数进行了微调，并增加了分母的稳定性（加1e-6），以识别更具稳定性和确定性的股价变动。第二部分是创新的关键，它融合了量价关系深度分析和日内价格的微观结构。具体地，它将因子0176中收益率与成交量排名的相关性（经过线性衰减并带符号幂运算强调其方向和强度）与日内价格中轴动量（收盘价加开盘价与最高价加最低价之比）进行乘积。这种组合旨在识别那些不仅有量价配合趋势，且日内价格走势也支持其方向的股票。带符号幂运算的使用使得量价关系的影响是非线性的，而日内价格中轴动量则提供了一个日内价格趋势的微观视角。当因子值较高时，可能表明股票在行业调整后展现出强劲的短期动量或反转潜力，且这种趋势相对稳健，同时量价配合积极，日内上涨动能充足；反之则可能预示下跌风险。该因子创新点在于，它不仅仅是简单的组合，而是通过对结构化元素的重新排列和混合，形成一个更具解释力的复合指标，特别是强调了量价关系的非线性影响和日内价格的瞬时动能。

    应用场景：
    1. 短期动量/反转策略：因子值高可能预示着强劲的上涨动量或由量价支撑的反转，因子值低则反之。
    2. 风险控制：通过波动率和更复杂的量价关系衡量，可以辅助筛选出风险可控且流动性健康的标的。
    3. 多因子模型集成：可作为衡量“复合趋势质量”和“深度量价稳定性”的独立因子，以增强模型的预测能力。

    参数：
    无特定调节参数，所有周期和权重均已预设。
    """

    # 第一部分：行业中性化价格趋势与波动率比值 (借鉴factor_0252)
    # 1. indneutralize(close, IndClass.industry)
    industry_neutralized_close = indneutralize(data['close'], data['industry'])

    # 2. ts_delta(industry_neutralized_close, 2.5)
    delta_neutralized_close = ts_delta(industry_neutralized_close, 2.5)

    # 3. ts_decay_linear(delta_neutralized_close, 9.0)
    decayed_delta_neutralized_close = ts_decay_linear(delta_neutralized_close, 9.0)

    # 4. rank(decayed_delta_neutralized_close)
    rank_trend = rank(decayed_delta_neutralized_close, rate=2)

    # 5. ts_std_dev(close, 20)
    close_std_dev = ts_std_dev(data['close'], 20)

    # 6. rank(ts_std_dev(close, 20))
    rank_close_std_dev = rank(close_std_dev, rate=2)

    # 7. add(rank_close_std_dev, 1e-6) 防止除以0
    denom_part1 = add(rank_close_std_dev, 1e-6)

    # 8. divide(rank_trend, denom_part1)
    part1 = divide(rank_trend, denom_part1)

    # 第二部分：量价关系深度分析与日内价格微观结构 (创新结合factor_0176和日内价格中轴动量)
    # 9. ts_rank(vol, 6) (借鉴factor_0176)
    ts_rank_vol_6 = ts_rank(data['vol'], d=6)

    # 10. ts_corr(returns, ts_rank_vol_6, 11) (借鉴factor_0176，参数微调)
    corr_returns_vol_rank = ts_corr(data['returns'], ts_rank_vol_6, d=11)

    # 11. signed_power(corr_returns_vol_rank, 0.75) (创新：非线性强调量价关系)
    signed_power_corr = signed_power(corr_returns_vol_rank, 0.75)

    # 12. 日内价格中轴动量: (close + open) / (high + low) (创新：捕捉日内微观趋势)
    # 确保分母不为0
    denom_daily_price = add(data['high'], data['low'])
    # 避免除以0，给分母加一个极小值
    denom_daily_price = add(denom_daily_price, 1e-6)
    daily_price_mid_momentum = divide(add(data['close'], data['open']), denom_daily_price)

    # 13. multiply(signed_power_corr, daily_price_mid_momentum)
    part2 = multiply(signed_power_corr, daily_price_mid_momentum)

    # 最终因子：两部分的差值
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()