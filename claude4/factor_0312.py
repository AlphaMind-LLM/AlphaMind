import inspect
import os
import sys
import pandas as pd
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_delta, add, ts_corr, ts_rank, ts_std_dev, ts_min, ts_decay_linear, multiply, divide

def factor_0312(data, **kwargs):
    """
    数学表达式: divide(multiply(ts_delta(add(rank(vwap), rank(close)), 5), ts_corr(vol, ts_rank(returns, 10), 15)), add(rank(ts_std_dev(close, 20)), ts_min(ts_decay_linear(turnover_ratio, 12), 10)))
    中文描述: 该因子旨在捕捉股票短期内动量、波动性、流动性以及市场情绪之间的复杂互动关系，突出潜在的反转或加速信号。因子通过一个比值结构来衡量这些信号。分子部分结合了VWAP和收盘价排名之和的短期（5日）变化量与成交量和收益率排名的15日相关性乘积，旨在识别量价配合下，经排名处理的短期动量异动强度。分母部分则将收盘价的20日标准差排名与换手率的12日线性衰减的10日最小值相加，以反映价格波动的稳定性和市场在极端流动性下的承载能力。通过分子和分母的组合，因子试图突出那些在快速动量变化的同时，其内在波动或流动性结构也出现异常，可能预示着短期趋势的反转或加速的股票。创新点在于：1. 结合了rank(VWAP)+rank(Close)的组合排名变化，更细致地捕捉了平均交易成本与收盘价的相对动能，并对其进行delta操作，以识别短期动能的加速度。2. 将成交量与收益率排名的相关性作为衡量量价配合动量成分，而非简单的价格相关性，通过排名的引入，降低极端值影响，关注相对强度。3. 分母结合了收盘价波动率的排名和换手率线性衰减后的最小值排名，更综合地评估了市场承载此类趋势变化的内在稳定性和健康流动性水平的极端情况。4. 采用乘积和求和的复杂比值结构，通过不同维度指标的组合，强化对“异常”信号的识别，并提升因子的鲁棒性。应用场景：1. 短期反转或趋势加速策略：因子值较高可能表明股票在经历强劲动量变化的同时，其市场结构（波动性或流动性）出现不寻常的配合，预示着潜在的交易机会。2. 风险预警：因子极端值可能指示市场情绪或结构出现某种失衡，可作为风险管理和止损的辅助依据。3. 多因子模型补充：作为一个独特的结合了量价、波动和流动性信息的因子，可以为现有模型提供新的信息增益。参数：delta周期（5），相关性周期（15），标准差周期（20），线性衰减周期（12），ts_rank周期（10），ts_min周期（10）。
    """

    # 分子部分
    # 1. 计算 rank(vwap) 和 rank(close)
    rank_vwap = rank(data['vwap'], rate=2)
    rank_close = rank(data['close'], rate=2)

    # 2. 计算 add(rank(vwap), rank(close))
    ranked_vwap_plus_close = add(rank_vwap, rank_close)

    # 3. 计算 ts_delta(add(rank(vwap), rank(close)), 5)
    delta_ranked_vwap_plus_close = ts_delta(ranked_vwap_plus_close, d=5)

    # 4. 计算 ts_rank(returns, 10)
    ts_rank_returns = ts_rank(data['returns'], d=10)

    # 5. 计算 ts_corr(vol, ts_rank(returns, 10), 15)
    corr_vol_ts_rank_returns = ts_corr(data['vol'], ts_rank_returns, d=15)

    # 6. 计算 multiply(ts_delta(add(rank(vwap), rank(close)), 5), ts_corr(vol, ts_rank(returns, 10), 15))
    numerator = multiply(delta_ranked_vwap_plus_close, corr_vol_ts_rank_returns)

    # 分母部分
    # 1. 计算 ts_std_dev(close, 20)
    std_dev_close = ts_std_dev(data['close'], d=20)

    # 2. 计算 rank(ts_std_dev(close, 20))
    rank_std_dev_close = rank(std_dev_close, rate=2)

    # 3. 计算 ts_decay_linear(turnover_ratio, 12)
    decayed_turnover_ratio = ts_decay_linear(data['turnover_ratio'], d=12)

    # 4. 计算 ts_min(ts_decay_linear(turnover_ratio, 12), 10)
    min_decayed_turnover_ratio = ts_min(decayed_turnover_ratio, d=10)

    # 5. 计算 add(rank(ts_std_dev(close, 20)), ts_min(ts_decay_linear(turnover_ratio, 12), 10))
    denominator = add(rank_std_dev_close, min_decayed_turnover_ratio)

    # 确保分母不为0，避免除以零错误
    factor = pd.Series(np.nan, index=data.index)
    valid_denominator_indices = denominator[denominator != 0].index
    factor.loc[valid_denominator_indices] = divide(numerator.loc[valid_denominator_indices], denominator.loc[valid_denominator_indices])

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()