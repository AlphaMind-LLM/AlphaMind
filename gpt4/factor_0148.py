import inspect
import numpy as np
from operators import ts_min, ts_delay, rank, ts_corr, ts_rank, ts_delta, ts_scale, subtract, add, multiply, divide

def factor_0148(data, **kwargs):
    """
    数学表达式: ((ts_delay(ts_min(low, 5), 5) - ts_min(low, 5)) * rank(ts_corr(open, volume, 10))) + (ts_rank(ts_delta(returns, 3), 5) * ts_scale(vwap, 10))
    中文描述: 这个创新性因子融合了短期价格反转动能、量价相关性以及价格效率指标。它综合考虑了三个关键维度：
    1.  短期反转动能（Price Reversal Momentum）：通过计算过去5天最低价的滞后值与当前最小值的差值，捕捉近期价格下跌的动能变化。若差值为正，说明近期最低价有抬升趋势，预示着潜在的短期反转。
    2.  量价协同排名（Volume-Price Synergy Rank）：使用过去10天开盘价与成交量的相关性进行排序。高的相关性可能表示市场对当前价格的认同度较高，成交量与价格变动趋于一致。
    3.  效率与流动性（Efficiency & Liquidity）：通过过去3天收益率变化的排名，结合过去10天VWAP的标准化排名，反映市场在动量变化中的交易效率和流动性。结合了 factor_0013 和 factor_0122 的元素，以更精细地捕捉市场微观结构。

    因子应用场景：
    *   捕捉短期反弹机会：因子值较高时，可能预示股票在经历一定跌幅后，下跌动能减弱，且量价配合良好，具备较强的短期反弹潜力。
    *   量化选股策略：适用于寻找那些不仅在价格上有反转迹象，同时得到成交量有效支撑的股票，提高反转策略的成功率。
    *   风险管理：因子值持续走低，可能警示股票价格持续疲软，且量价关系恶化，应警惕进一步下跌风险。
    *   结合多维度信息：该因子结合了价格、收益率、成交量和加权平均价等多个维度信息，旨在提供一个更稳健、多角度的择时和选股信号。
    """
    
    # 1. 短期反转动能部分：基于 factor_0051 的价格变化趋势
    # 计算 ts_min(low, 5)
    ts_min_low_5 = ts_min(data['low'], d=5)
    # 计算 ts_delay(ts_min(low, 5), 5)
    ts_delay_ts_min_low_5 = ts_delay(ts_min_low_5, d=5)
    # 计算 (ts_delay(ts_min(low, 5), 5) - ts_min(low, 5))
    price_reversal_momentum = subtract(ts_delay_ts_min_low_5, ts_min_low_5)

    # 2. 量价协同排名部分：基于 factor_0013 的量价相关性，并进行排名
    # 计算 ts_corr(open, volume, 10)
    correlation_open_volume = ts_corr(data['open'], data['vol'], 10)
    # 计算 rank(ts_corr(open, volume, 10))
    volume_price_synergy_rank = rank(correlation_open_volume)

    # 3. 效率与流动性部分：结合 factor_0122 和 factor_0077 的元素
    # ts_rank(ts_delta(returns, 3), 5)
    ts_delta_returns_3 = ts_delta(data['returns'], d = 3)
    returns_delta_rank = ts_rank(ts_delta_returns_3, d = 5)

    # ts_scale(vwap, 10)
    vwap_scaled = ts_scale(data['vwap'], d = 10)
    
    # 计算乘积部分
    part1 = multiply(price_reversal_momentum, volume_price_synergy_rank)
    part2 = multiply(returns_delta_rank, vwap_scaled)
    
    # 最终因子计算
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
