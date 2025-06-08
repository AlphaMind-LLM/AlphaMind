import inspect
import numpy as np
from operators import rank, ts_corr, ts_decay_linear, ts_delta, subtract, add, divide

def factor_0158(data, **kwargs):
    """
    数学表达式: (rank(ts_corr(ts_decay_linear(returns, 10), ts_delta(divide(subtract(close, open), add(subtract(high, low), 0.001)), 5), 15)) - rank(ts_decay_linear(ts_corr(rank(volume), rank(vwap), 10), 5)))
    中文描述: 该因子旨在捕捉市场价格运动的“效率”与资金流动的“集中度”之间的相对强弱，以识别潜在的市场趋势反转或延续。它将收益率的短期动量与日内交易强度变化趋势的相关性进行排名，并减去资金流动集中度（成交量排名与成交均价排名的相关性）进行线性衰减后的排名。当因子值为正数且较大时，可能暗示价格推动的效率高但资金集中度不高，预示价值重估或趋势延续。当因子值为负数且较小时，可能暗示价格推动更多依赖于资金集中，一旦资金散去，趋势可能反转。
    应用场景:
    1. 趋势判断与反转信号：因子值的剧烈变化可预示市场趋势转变。
    2. 资金行为分析：因子不同分位数反映不同资金参与特征。
    3. 多因子模型构建：作为重要组成部分提升预测能力和多样性。
    """

    # 第一部分: 市场价格运动效率
    # 1. 计算日内交易强度: (close - open) / ((high - low) + 0.001)
    daily_momentum_raw = divide(subtract(data['close'], data['open']), add(subtract(data['high'], data['low']), 0.001))

    # 2. 计算日内交易强度在过去5天内的变化趋势
    # 由于ts_delta是取差值，这里可以直接用原始daily_momentum_raw来计算变化，d=5表示5天前与当前值的差。
    daily_momentum_delta = ts_delta(daily_momentum_raw, 5)

    # 3. 计算过去10天收益率的线性衰减值
    decayed_returns = ts_decay_linear(data['returns'], 10)

    # 4. 计算短期动量与日内交易强度变化趋势在过去15天内的相关性
    corr_price_efficiency = ts_corr(decayed_returns, daily_momentum_delta, 15)

    # 5. 对相关性进行排名
    rank_price_efficiency = rank(corr_price_efficiency)

    # 第二部分: 资金流动集中度
    # 1. 计算成交量排名
    rank_volume = rank(data['vol'])

    # 2. 计算成交均价排名
    rank_vwap = rank(data['vwap'])

    # 3. 计算过去10天成交量排名与成交均价排名间的相关性
    corr_flow_concentration = ts_corr(rank_volume, rank_vwap, 10)

    # 4. 对相关性进行5天线性衰减
    decayed_flow_concentration = ts_decay_linear(corr_flow_concentration, 5)

    # 5. 对衰减后的资金集中度相关性进行排名
    rank_flow_concentration = rank(decayed_flow_concentration)

    # 最终因子值: 两个排名相减
    factor = subtract(rank_price_efficiency, rank_flow_concentration)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
