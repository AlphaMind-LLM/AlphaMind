import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, ts_rank, ts_std_dev, adv, sqrt, add, ts_min, divide

def factor_0289(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(vwap, ts_delta(high, 1), 6), 25)) * ts_rank(ts_corr(rank(open), adv(vol, 30), 12), 4)) / (add(sqrt(ts_std_dev(returns, 250)), ts_min(vwap, 15)))
    中文描述: 基于参考因子，VolPriceStrengthTrend旨在捕捉短期价格动量、量价同步性以及长期波动和支撑的综合效应。该因子由三部分创新性地组合而成：

    1. **衰减价格强度与高点波动相关性排序**：计算成交量加权平均价(vwap)与最高价一日变化量在过去6天的相关性，并对该相关性进行25天线性衰减处理，最后进行截面排名。这部分借鉴了factor_0101对价格、波动性进行衰减和排序的思路，并结合factor_0072中对vwap和高低价的关注，旨在捕捉近期价格动量与短期剧烈波动的关系，通过衰减突出近期趋势的重要性。

    2. **开盘价与长期成交额相关性的时序排名**：计算开盘价排名与30天平均成交量排名在过去12天的相关性，并对该相关性进行4天时序排名。这部分结合了factor_0122中对开盘价与长期流动性（adv30）相关性的洞察，以及factor_0101中对量价关系时序排名的运用。该项旨在捕捉由开盘情绪驱动的短期价格与长期市场流动性之间的共振趋势。

    3. **波动率与近期低点支撑的调整**：分母是过去250天日收益率标准差的平方根（作为长期波动率的代理）与过去15天vwap最小值的和。这一部分融合了factor_0101中对长期波动率的调整，以及factor_0122中对vwap“近期低点支撑”的考量。通过将长期风险与近期市场支撑水平相结合作为调整项，可以筛选出那些在短期内表现出强劲趋势、量价配合良好，同时具有相对较低长期波动性和较强近期支撑的股票，从而增加因子的鲁棒性。

    应用场景：
    - **动量与价值结合**：高因子值可能预示着股票具有较强的短期动量、良好的量价配合以及相对稳定的长期风险和近期价格支撑，适合作为动量策略的筛选条件。
    - **风险控制**：较低的分母项（低波动率高支撑）可以增加因子值，有助于识别出在市场波动中可能更具韧性的标的。
    - **多因子模型增强**：可作为构建综合量价动量与风险控制多因子模型的核心组成部分，与其他类型因子配合使用，提升预测能力。
    """

    # 部分1: 衰减价格强度与高点波动相关性排序
    delta_high = ts_delta(data['high'], 1)
    corr_vwap_delta_high = ts_corr(data['vwap'], delta_high, d=6)
    decay_linear_corr = ts_decay_linear(corr_vwap_delta_high, d=25)
    rank_decay_corr = rank(decay_linear_corr)

    # 部分2: 开盘价与长期成交额相关性的时序排名
    rank_open = rank(data['open'])
    data['adv30'] = adv(data['vol'], d=30)  # 计算30天平均成交量
    corr_open_adv30 = ts_corr(rank_open, rank(data['adv30']), d=12)
    ts_rank_corr_open_adv30 = ts_rank(corr_open_adv30, d=4)

    # 部分3: 波动率与近期低点支撑的调整
    std_dev_returns = ts_std_dev(data['returns'], d=250)
    sqrt_std_dev_returns = sqrt(std_dev_returns)
    min_vwap_15 = ts_min(data['vwap'], d=15)
    
    # 确保分母不会出现NaN或者过小的值导致除以零或异常值
    denominator = add(sqrt_std_dev_returns, min_vwap_15)
    denominator = denominator.replace(0, np.nan).fillna(1e-6) # 避免除以0

    # 组合计算
    numerator = rank_decay_corr * ts_rank_corr_open_adv30
    factor = divide(numerator, denominator)

    # 清理临时创建的adv30列
    del data['adv30']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()