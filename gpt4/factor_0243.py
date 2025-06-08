import inspect
import numpy as np
from operators import ts_rank, ts_decay_linear, ts_corr, rank, multiply, ts_delta, log, divide, subtract, ts_std_dev, add, ts_product

def factor_0243(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(rank(multiply(ts_delta(vwap, 1), vol)), ts_decay_linear(ts_corr(returns, amount, 10), 5)), 10), 10) * rank(ts_std_dev(divide(subtract(high, low), vwap), 15)))
    中文描述: 本因子旨在融合价格变化、成交量、成交额以及波动率的动态复杂关系。它关注成交量加权平均价(VWAP)的短期变化与成交量的结合强度，并将其与收益率和成交额的长期相关性趋势相结合，同时引入基于VWAP的日内波动率来评估市场不确定性。具体计算步骤如下：首先，计算VWAP的日度变化量与成交量的乘积，然后对其进行截面排名，以捕捉与VWAP相关的短期动能。接着，计算过去10天收益率与成交额的相关性，并对其进行5天线性衰减，以反映不同维度量价关系的长期趋势。将上述VWAP动能排名结果与衰减后的收益率-成交额相关性进行10天相关性分析，并施加10天线性衰减，最后对其进行10天的时序排名。同时，计算日内高低价差占VWAP的比例（作为日内波动率的衡量），并在15天内计算其标准差，再对其进行截面排名。最后，将上述两部分的排名结果相乘，并取负数。因子值越小（负值绝对值越大）可能意味着市场存在较强的下跌动能或不确定性，例如VWAP下跌量增加、量价关系恶化，或波动率持续走高；反之，因子值越大（负值绝对值越小），可能预示着市场上行潜力与波动性趋于稳定。该因子适用于捕捉市场短期趋势反转和价格异动，可应用于趋势跟踪和反转交易策略。
    """

    # 1. 计算VWAP的日度变化量与成交量的乘积
    vwap_delta_vol_product = multiply(ts_delta(data['vwap'], 1), data['vol'])

    # 2. 对乘积进行截面排名 (Part A-1)
    rank_vwap_delta_vol = rank(vwap_delta_vol_product)

    # 3. 计算过去10天收益率与成交额的相关性
    corr_returns_amount = ts_corr(data['returns'], data['amount'], 10)

    # 4. 对相关性进行5天线性衰减 (Part A-2)
    decay_corr_returns_amount = ts_decay_linear(corr_returns_amount, 5)

    # 5. 计算 Part A-1 与 Part A-2 之间在过去10天的相关性
    combined_corr = ts_corr(rank_vwap_delta_vol, decay_corr_returns_amount, 10)

    # 6. 对组合相关性进行10天线性衰减
    decay_combined_corr = ts_decay_linear(combined_corr, 10)

    # 7. 对衰减后的组合相关性在过去10天进行时间序列排名 (Factor Component A)
    ts_rank_component_a = ts_rank(decay_combined_corr, 10)
    
    # 8. 计算日内高低价差占VWAP的比例作为波动率衡量
    daily_range_ratio_vwap = divide(subtract(data['high'], data['low']), data['vwap'])
    
    # 9. 计算日内波动率比例在过去15天内的标准差
    std_dev_volatility_vwap = ts_std_dev(daily_range_ratio_vwap, 15)

    # 10. 对标准差进行截面排名 (Factor Component B)
    rank_std_dev_volatility_vwap = rank(std_dev_volatility_vwap)

    # 11. 将两个组件相乘
    factor_pre = multiply(ts_rank_component_a, rank_std_dev_volatility_vwap)

    # 12. 取负数
    factor = multiply(-1, factor_pre)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()