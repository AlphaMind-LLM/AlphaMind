import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, multiply, add, divide, ts_decay_linear, ts_delay, ts_std_dev, ts_rank
import numpy as np

def factor_0168(data, **kwargs):
    """
    数学表达式: multiply(ts_decay_linear(rank(add(returns, multiply(divide(ts_delta(vol, 5), ts_delay(vol, 5)), 0.5))), 5), ts_corr(ts_rank(close, 4.8667), ts_std_dev(high, 10), 10))
    中文描述: 本创新因子旨在捕捉在成交量变化驱动下的价格动量，并结合了价格排序和最高价波动率的相关性，以识别新的趋势启动或稳定上涨的股票。该因子是对factor_0104的“成交量适应性动量”部分和factor_0090/0094的排序及波动率相关性概念的融合与创新。

    因子主体由两部分乘积构成：

    第一部分：成交量适应性调整后的收益率变化值的线性衰减排名（借鉴并简化自factor_0104）
    *   `add(returns, multiply(divide(ts_delta(vol, 5), ts_delay(vol, 5)), 0.5))`：这部分融合了每日收益率与成交量相对变化（5天成交量变化率）的适应性调整，权重为0.5。这意味着当成交量活跃度发生变化时，它对收益率的影响会被放大。它捕获了成交量配合下的收益率变动。
    *   `rank(...)`：对上述适应性调整后的收益率进行全市场排序。
    *   `ts_decay_linear(..., 5)`：对排序结果进行5天的线性衰减加权。这确保了近期表现更好的股票获得更高的权重，有助于因子对市场变化的快速响应。

    第二部分：收盘价的短期时间序列排名与最高价波动率的相关性（借鉴并创新自factor_0090和factor_0104）
    *   `ts_rank(close, 4.8667)`：计算收盘价在过去约5天内的相对排名，反映了收盘价在短期内的趋势强度。这部分借鉴了factor_0090中ts_rank的使用。
    *   `ts_std_dev(high, 10)`：计算过去10天最高价的标准差，衡量了股价上涨过程中的波动性。与factor_0104中使用`low`的波动率不同，这里关注的是“高点”的波动，这对应了价格上涨的稳定性和健康度。
    *   `ts_corr(ts_rank(close, 4.8667), ts_std_dev(high, 10), 10)`：计算收盘价短期时间序列排名与最高价波动率在过去10天内的相关性。这旨在捕捉价格上涨（通过ts_rank衡量）时，其高点波动性（通过ts_std_dev衡量）是如何变化的。如果正相关，可能意味着价格上涨伴随着高点的剧烈波动，上涨不够稳定；如果负相关，则可能意味着价格上涨时，高点波动趋于平稳，暗示上涨基石更坚实。

    **组合效应：**
    本因子通过乘积运算，将“成交量适应性动量”与“短期价格趋势下的最高价波动稳定性”相结合。当第一部分的值较高（成交量修正后的收益率趋势强劲）且第二部分相关性为负（短期价格趋势积极，但高点波动趋于稳定，表明上涨是稳健的）时，因子值可能更大。这预示着股票具有较强的、可持续的上涨动能，且波动风险相对可控。

    **相较于参考因子的创新点：**
    1.  **结构简化与融合：** 本因子简化了factor_0104中第一部分的复杂`ts_delta`运算，直接基于`returns`和`vol`变化进行调整，并只进行一次线性衰减排名。同时，将factor_0090的`ts_rank`概念与factor_0104的`ts_std_dev`/`ts_corr`结合，但将波动率指标从`low`改为`high`，更侧重于上涨过程的质量。
    2.  **波动率选择创新：** 选用`ts_std_dev(high, 10)`而非`ts_std_dev(low, 10)`或`ts_std_dev(close, 10)`，是为了更直接地衡量股价在创出高点时的波动情况，即捕捉“上涨的健康度”。当价格积极上涨时，我们希望最高点的波动是相对可控的，而非跳跃式的。
    3.  **预测逻辑优化：** 之前的因子由于IC为负，表明其可能在反向预测。本次因子在设计上，目标是让两部分的正向值相乘产生更大的因子值，从而指向正向的未来收益。特别是在第二部分，如果`ts_rank(close)`高（短期强劲上涨），且`ts_corr(...)`为负（上涨时最高价波动趋于稳定），这通常被视为积极信号。

    **应用场景：**
    1.  **趋势跟踪策略：** 适用于寻找那些在成交量配合下形成明确上涨动量，且价格上涨具备良好稳定性的股票。
    2.  **稳健上涨信号：** 更侧重于识别那些不仅上涨，而且上涨过程相对“健康”的股票，减少因剧烈波动带来的不确定性。
    3.  **多因子模型拓展：** 作为现有动量和量价因子的创新补充，为策略提供更丰富的维度。

    **参数介绍：**
    -   `ts_delta(vol, 5)`中的5：表示成交量变化率的计算窗口期。
    -   `multiply(..., 0.5)`中的0.5：表示成交量变化率对收益率调整的权重。
    -   `ts_decay_linear(..., 5)`中的5：表示第一部分线性衰减加权的周期。
    -   `ts_rank(close, 4.8667)`中的4.8667：收盘价时间序列排名的计算窗口期。
    -   `ts_std_dev(high, 10)`中的10：最高价标准差的计算窗口期。
    -   `ts_corr(..., 10)`中的10：相关性的计算窗口期。
    """

    # 计算第一部分：成交量适应性调整后的收益率变化值的线性衰减排名
    # 处理ts_delta(vol, 5)出现nan的情况，避免除以0
    data['vol_delta_5'] = ts_delta(data['vol'], 5)
    data['vol_delay_5'] = ts_delay(data['vol'], 5)
    data['vol_change_rate'] = divide(data['vol_delta_5'], data['vol_delay_5'])
    data['vol_change_rate'] = data['vol_change_rate'].replace([np.inf, -np.inf], np.nan)

    adjusted_returns = add(data['returns'], multiply(data['vol_change_rate'], 0.5))
    ranked_adjusted_returns = rank(adjusted_returns)
    decayed_ranked_adjusted_returns = ts_decay_linear(ranked_adjusted_returns, 5)

    # 计算第二部分：收盘价的短期时间序列排名与最高价波动率的相关性
    ts_ranked_close = ts_rank(data['close'], 4.8667)
    std_dev_high = ts_std_dev(data['high'], 10)
    correlation_part = ts_corr(ts_ranked_close, std_dev_high, 10)

    # 将两部分相乘得到最终因子值
    factor = multiply(decayed_ranked_adjusted_returns, correlation_part)

    # 清理中间计算列
    data.drop(columns=['vol_delta_5', 'vol_delay_5', 'vol_change_rate'], inplace=True)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()