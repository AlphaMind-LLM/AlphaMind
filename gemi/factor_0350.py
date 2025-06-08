import inspect
import numpy as np
from operators import rank, ts_delta, ts_corr, ts_decay_linear, ts_std_dev, add, subtract, multiply, divide, adv

def factor_0350(data, **kwargs):
    """
    数学表达式: rank(add(add(multiply(rank(ts_delta(vwap, 20)), -1), multiply(ts_decay_linear(ts_corr(returns, adv30, 40), 20), 0.8)), multiply(rank(ts_std_dev(divide(subtract(high, low), vwap), 10)), 0.5)))
    中文描述: 该因子旨在捕捉市场动量、流动性与价格波动之间的协同关系以识别潜在的交易机会。它由三部分创新性组合而成：

    1. 长期VWAP变化反转信号：
       - 计算过去20日成交量加权平均价(vwap)的变化量 (ts_delta(vwap, 20))，以捕捉长期趋势的转变。
       - 对该变化量进行排序 (rank(ts_delta(vwap, 20)))。
       - 将排序后的结果乘以-1 (multiply(..., -1))，旨在识别VWAP长期趋势出现反转的股票，即VWAP变化越负向（下跌），因子值越大，暗示潜在的反弹机会。

    2. 收益率与短期成交额的线性衰减相关性：
       - 计算收益率(returns)与过去30日平均成交额(adv30)在过去40天内的相关性 (ts_corr(returns, adv30, 40))。
       - 对此相关性进行20天的线性衰减加权 (ts_decay_linear(..., 20))，赋予近期相关性更高的权重，以捕捉资金流向与股价变动的即时协同或背离。
       - 将衰减后的相关性乘以0.8 (multiply(..., 0.8))进行权重调整。
       - 创新点：使用adv30而非adv50或adv60，聚焦于中短期流动性与收益率的关系，并采用线性衰减，使得因子对最新市场动态的反应更为敏感。

    3. 归一化日内波动率的标准差排名：
       - 计算每日的最高价与最低价之差除以成交量加权平均价 ((high - low) / vwap)，这代表了归一化后的日内波动幅度，消除不同价格水平股票的绝对波动差异。
       - 计算这个归一化波动幅度在过去10天内的标准差 (ts_std_dev(..., 10))，反映日内波动率的稳定性或变动性。
       - 对此标准差进行排名 (rank(...))，旨在识别近期日内波动率出现显著变化的股票。
       - 将排名结果乘以0.5 (multiply(..., 0.5))进行权重调整。
       - 创新点：使用vwap而非close进行日内波动归一化，更准确地反映实际交易区间内的平均价格水平；缩短标准差计算周期至10天，增强对短期波动性变化的捕捉能力。

    最终，将这三部分加权求和，并对总和进行全局排名。该因子综合考虑了长期价格反转动量、中短期资金流向与价格波动间的协同以及短期波动率的变化，适用于捕捉多维度信号下的投资机会。因子值较高可能预示着股票具有较好的潜在买入机会，而较低的因子值可能暗示潜在卖出或规避风险。

    因子应用场景：
    1. 趋势反转策略：利用长期VWAP变化的反转信号，结合其他信号进行买入或卖出决策。
    2. 资金流向判断：通过收益率与成交额相关性，辅助判断市场资金的活跃度和流向。
    3. 波动率驱动交易：识别市场关注度提升或即将放量的股票，为波动率放大策略提供支持。
    4. 多因子组合：可作为多因子模型中的一个组成部分，提高模型的预测能力和稳定性。

    因子参数：
    - VWAP变化周期：20天
    - Returns与adv30相关性周期：40天
    - Returns与adv30相关性线性衰减周期：20天
    - 归一化日内波动率标准差周期：10天
    """

    # 计算 adv30
    data['adv30'] = adv(data['amount'], d=30)

    # 1. 长期VWAP变化反转信号
    # ts_delta(vwap, 20)
    vwap_delta = ts_delta(data['vwap'], d=20)
    # rank(vwap_delta) * -1
    part1 = multiply(rank(vwap_delta, rate=2), -1)

    # 2. 收益率与短期成交额的线性衰减相关性
    # ts_corr(returns, adv30, 40)
    corr_returns_adv30 = ts_corr(data['returns'], data['adv30'], d=40)
    # ts_decay_linear(corr_returns_adv30, 20) * 0.8
    part2 = multiply(ts_decay_linear(corr_returns_adv30, d=20), 0.8)

    # 3. 归一化日内波动率的标准差排名
    # (high - low) / vwap
    normalized_daily_range_vwap = divide(subtract(data['high'], data['low']), data['vwap'])
    # ts_std_dev(normalized_daily_range_vwap, 10)
    std_dev_normalized_range_vwap = ts_std_dev(normalized_daily_range_vwap, d=10)
    # rank(std_dev_normalized_range_vwap) * 0.5
    part3 = multiply(rank(std_dev_normalized_range_vwap, rate=2), 0.5)

    # 最终组合：三部分加权求和后取排名
    combined_components = add(add(part1, part2), part3)
    factor = rank(combined_components, rate=2)

    # 删除中间变量
    del data['adv30']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
