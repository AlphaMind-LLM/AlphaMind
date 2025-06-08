import inspect
import numpy as np
from operators import add, subtract, multiply, divide, rank, ts_delta, ts_corr, ts_sum, ts_std_dev, ts_scale, ts_decay_linear

def factor_0293(data, **kwargs):
    """
    数学表达式: divide(add(multiply(rank(ts_corr(ts_delta(close, 7), ts_std_dev(returns, 7), 5)), ts_scale(subtract(vwap, open))), rank(ts_corr(ts_decay_linear(returns, 15), ts_sum(vol, 10), 8))), add(1, ts_std_dev(vwap, 20)))
    中文描述: 创新因子VolatilityWeightedMomentumVolumeCorrelation旨在综合考虑价格动量、日内交易行为、量价关联以及波动率规避。该因子分为两大部分并最终进行波动率调整以降低风险敞口。
    第一部分着重于价格动量与短期波动率的关系：首先，计算过去7天收盘价变化与过去7天收益率标准差在5天内的相关性，并对结果进行排名。接着，将这个排名与VWAP减去开盘价的标准化值相乘。这一部分旨在捕捉价格趋势背后隐含的短期波动性信号，并在日内价格运动中寻找异动。
    第二部分聚焦于中长期收益率和成交量累积的协同作用：计算过去15天收益率的线性衰减与过去10天成交量总和在8天内的相关性，并对结果进行排名。这有助于识别那些收益率变动与成交量持续活跃或放量之间具备强关联的股票。
    最终，将这两部分相加后，再除以1加上过去20天VWAP的标准差。通过引入VWAP的波动率进行调整，可以有效规避那些加权平均价格波动剧烈的股票，从而挑选出在量价关系和动量信号健康的同时，具备较低风险特征的投资标的。
    因子值越高，表明股票在短期价格动能、日内动量或中长期量价配合方面表现出色，同时保持较低的VWAP波动率。该因子可应用于：
    1. **多维度趋势识别**：综合价格、成交量和波动率信息，更全面地判断股票趋势的稳健性。
    2. **风险控制型选股**：在筛选具有良好动量和量价共振的股票时，通过波动率调整，降低潜在风险。
    3. **捕捉强劲量价背景下的短期机会**：识别那些价格和成交量协同效应显著，且波动适中的潜在交易机会。
    """

    # 第一部分：价格动量与短期波动率的关系
    # 1. 计算 ts_delta(close, 7)
    delta_close_7 = ts_delta(data['close'], 7)

    # 2. 计算 ts_std_dev(returns, 7)
    std_dev_returns_7 = ts_std_dev(data['returns'], 7)
    
    # 3. 计算 ts_corr(ts_delta(close, 7), ts_std_dev(returns, 7), 5)
    corr_delta_std_dev = ts_corr(delta_close_7, std_dev_returns_7, d=5)

    # 4. 对相关性进行排名
    rank_corr_delta_std_dev = rank(corr_delta_std_dev)

    # 5. 计算 (vwap - open)
    vwap_open_diff = subtract(data['vwap'], data['open'])

    # 6. 对 (vwap - open) 进行标准化
    scaled_vwap_open_diff = ts_scale(vwap_open_diff, d=10) # 修正d参数，确保有效计算

    # 7. 第一部分结果：multiply(rank(...), ts_scale(...))
    part1_numerator = multiply(rank_corr_delta_std_dev, scaled_vwap_open_diff)

    # 第二部分：中长期收益率和成交量累积的协同作用
    # 8. 计算 ts_decay_linear(returns, 15)
    decay_returns_15 = ts_decay_linear(data['returns'], d=15)

    # 9. 计算 ts_sum(vol, 10)
    sum_vol_10 = ts_sum(data['vol'], d=10)

    # 10. 计算 ts_corr(ts_decay_linear(returns, 15), ts_sum(vol, 10), 8)
    corr_decay_vol_sum = ts_corr(decay_returns_15, sum_vol_10, d=8)

    # 11. 对相关性进行排名
    part2 = rank(corr_decay_vol_sum)

    # 分子部分
    numerator = add(part1_numerator, part2)

    # 分母：VWAP的波动率调整
    # 12. 计算 ts_std_dev(vwap, 20)
    std_dev_vwap_20 = ts_std_dev(data['vwap'], 20)

    # 13. 计算 (1 + ts_std_dev(vwap, 20))
    denominator = add(1, std_dev_vwap_20)

    # 最终因子值
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()