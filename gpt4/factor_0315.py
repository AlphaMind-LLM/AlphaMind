import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_rank, ts_decay_linear, signed_power, subtract, add, ts_arg_max

def factor_0315(data, **kwargs):
    """
    数学表达式: subtract(rank(ts_decay_linear(ts_corr(ts_delta(close, 1), ts_rank(vol, 5), 10), 10)), ts_rank(signed_power(ts_delta(ts_arg_max(close, 20), 5), 0.5), 15))
    中文描述: 该创新因子结合了短期价格动量与成交量结构、长期价格高点回归以及波动率异常捕捉，旨在识别市场中潜在的动量反转机会和价格行为的非线性特征。因子分为两部分：

    第一部分（Momentum-Volume Synergy）: 计算过去1天收盘价的变化量 (ts_delta(close, 1))，代表短期价格动量。对成交量进行5日时间序列排名 (ts_rank(vol, 5))，以反映相对活跃度和交易倾向。然后计算这两者在过去10天内的相关性 (ts_corr(ts_delta(close, 1), ts_rank(vol, 5), 10))，捕捉价格动量与成交量的协同或背离。最后，对相关性结果进行10日线性衰减 (ts_decay_linear(..., 10)) 并进行横截面排名 (rank(...))。这一部分旨在衡量价格短期趋势在成交量配合下的强度和持续性，并赋予近期数据更高的权重。

    第二部分（Reversal-Volatility Glimpse）: 关注长期价格高点的短期波动和回归效应。首先找到过去20天收盘价的最大值出现的相对位置 (ts_arg_max(close, 20))，这可以理解为当前价格相对高点的位置信息。接着计算这个位置信息在过去5天的变化量 (ts_delta(..., 5))，捕捉市场对近期高点的反应速度或回归趋势。对此变化量应用0.5次方的有符号幂次运算 (signed_power(..., 0.5))，旨在平滑极端值并保留方向性，同时放大微小波动的影响。最后，对处理后的结果进行15日时间序列排名 (ts_rank(..., 15))。这一部分试图挖掘价格从近期高点回归时的非线性波动特征，可能反映了市场情绪从乐观转向谨慎或价格的超买状态。

    最终组合: 将第一部分（Momentum-Volume Synergy）的结果减去第二部分（Reversal-Volatility Glimpse）的结果。较高的因子值可能意味着短期价格动量与成交量协同性较强，但市场对近期历史高点的回归或波动特征相对不明显，这可能指示价格动量仍有持续空间，或短期超买状态得到缓解。较低的因子值则可能意味着价格动量与成交量出现背离，同时市场正在经历从高点显著回归或剧烈波动的过程。这可能预示着短期动量可能面临反转压力或需要警惕市场情绪的变化。

    应用场景:
    1. 动量反转策略：当因子值极端时，作为潜在的短期动量反转信号。
    2. 趋势强度判断：结合短期动量与长期高点回归，更全面评估趋势的健康度。
    3. 高波动率警示：通过ts_arg_max的变化量捕捉潜在的高波动区域，辅助风险管理。
    4. 捕捉非线性关系：通过算子组合，挖掘传统线性模型不易发现的市场特征。
    """

    # 第一部分 (Momentum-Volume Synergy):
    # 1. 计算收盘价1日变化量
    delta_close_1 = ts_delta(data['close'], d=1)

    # 2. 对成交量进行5日时间序列排名
    ts_rank_vol_5 = ts_rank(data['vol'], d=5)

    # 3. 计算价格变化量与成交量排名之间的10日相关性
    corr_momentum_volume = ts_corr(delta_close_1, ts_rank_vol_5, d=10)

    # 4. 对相关性进行10日线性衰减
    decayed_corr = ts_decay_linear(corr_momentum_volume, d=10)

    # 5. 对衰减后的结果进行横截面排名
    part1_rank = rank(decayed_corr)

    # 第二部分 (Reversal-Volatility Glimpse):
    # 1. 找到过去20天收盘价最大值出现的相对位置
    ts_arg_max_close_20 = ts_arg_max(data['close'], d=20)

    # 2. 计算位置信息在过去5天的变化量
    delta_ts_arg_max_5 = ts_delta(ts_arg_max_close_20, d=5)

    # 3. 对变化量进行有符号幂次处理 (0.5次方)
    signed_power_delta_max_idx = signed_power(delta_ts_arg_max_5, 0.5)

    # 4. 对处理后的进行15日时间序列排名
    part2_ts_rank = ts_rank(signed_power_delta_max_idx, d=15)

    # 最终因子： 第一部分 减去 第二部分
    factor = subtract(part1_rank, part2_ts_rank)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()