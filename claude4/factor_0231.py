import inspect
import numpy as np
from operators import rank, ts_corr, ts_delta, ts_decay_linear, adv, ts_rank, ts_std_dev, add, divide, multiply, sign

def factor_0231(data, **kwargs):
    """
    数学表达式: ((rank(ts_corr(vwap, ts_delta(high + low / 2, 1), 6)) * ts_rank(ts_corr(rank(ts_decay_linear(close, 10)), adv(vol, 20), 10), 5)) / (ts_std_dev(returns, 90) + 1)) * (-1 * sign(ts_corr(close, vol, 5)))
    中文描述: 该因子旨在捕捉市场价格动量、量价关系、日内价格波动，并结合长期波动率和近期量价相关性符号进行综合考量，以识别潜在的多空机会。该因子在参考因子基础上进行创新，主要核心思想和构建逻辑如下：

    1.  **日内高低价中值变化与成交量加权平均价的相关性排序**:
        *   计算 `(high + low) / 2` 的一日变化量 (`ts_delta((high + low) / 2, 1)`)，这更综合地反映了价格的日内波动幅度和方向，避免了单纯使用 `high` 或 `close` 变化的片面性。
        *   计算该变化量与 `vwap` 的6日相关性 (`ts_corr(vwap, ts_delta((high + low) / 2, 1), 6)`)。`vwap` 考量了成交量的影响，因此该相关性能够反映带成交量权重后、日内价格中轴变动的动量。较短的周期（6日）有助于捕捉近期的市场情绪变化。
        *   对该相关性进行排序 (`rank(...)`)，将其标准化至0-1之间，以便于与其他排序指标进行比较和整合。
        *   **创新点**：引入 `(high + low) / 2` 的变化而非单一价格点变化，更全面捕捉日内价格实际动量；保留了 `vwap` 的成交量权重属性，使得价格动量信号更具说服力。

    2.  **衰减收盘价排名与平均成交额长期相关性的时序排名**:
        *   对收盘价进行10日线性衰减处理 (`ts_decay_linear(close, 10)`)，这使得近期收盘价对排名的影响更大 (`rank(ts_decay_linear(close, 10))`)。这种衰减处理在 `factor_0101` 中有所体现，但应用于价格本身后再排名，更强调近期价格在市场中的相对位置。
        *   计算20日平均成交量 (`adv(vol, 20)`)，作为衡量市场活跃度的长期指标。
        *   计算衰减收盘价排名与长期平均成交额的10日相关性 (`ts_corr(rank(ts_decay_linear(close, 10)), adv(vol, 20), 10)`)。这部分旨在捕捉长期量价配合的趋势，即近期股价的相对强弱是否得到长期交易活跃度的支撑。
        *   对该相关性进行5日时序排名 (`ts_rank(..., 5)`)。时序排名衡量了该相关性在自身历史中的相对位置，有助于识别相关性趋势的强度和持续性。
        *   **创新点**：将线性衰减应用于 `close` 后再进行 `rank`，强调了近期价格相对位置的重要性；将该排序价格与 `adv(vol, 20)` 进行更长期的 `ts_corr` (10天)，旨在捕捉更稳定的量价关系，而不是短期噪音。

    3.  **长期波动率和近期量价相关性符号调整**:
        *   `ts_std_dev(returns, 90)`：使用过去90日的日收益率标准差作为分母进行调整，并加1防止除以0。这借鉴了 `factor_0101` 中波动率调整的思路，但采用了更长期的波动率，有助于在更广阔的时间维度上规范化因子值，降低短期噪音的影响。
        *   `(-1 * sign(ts_corr(close, vol, 5)))`：引入近5日收盘价与成交量相关性的符号来调整最终因子的方向和大小。如果近期收盘价和成交量呈正相关（量价齐升），则符号为-1，因子值绝对值变大；如果呈负相关（量价背离），则符号为1，因子值绝对值变小或反向。
        *   **创新点**：引入 `sign(ts_corr(close, vol, 5))` 作为乘数，更动态地根据近期量价关系调整因子信号的强度和方向，强调了“量价共振”的概念。负号的引入使得在量价配合良好（正相关）时，最终因子值保持一致方向（假设为正向信号）。

    **应用场景**：
    *   **趋势与反转融合策略**：因子值高（绝对值大，方向取决于最终符号解读）可能表明股票在价格动量、日内波动和量价配合方面表现优异，可用于趋势跟踪策略。当结合长期波动率发现因子值异常偏离时，也可能预示反转机会。
    *   **风险量化与管理**：通过长期波动率调整，筛选出风险收益比更优的标的。因子值的变化也可作为风险偏好或市场情绪转变的预警信号。
    *   **增强型多因子模型**：作为一个综合性因子，可以与其他基本面、估值或情绪因子结合，构建更稳定和预测性强的多因子投资组合。
    """

    # 部分1: 日内高低价中值变化与成交量加权平均价的相关性排序
    # (high + low) / 2
    mid_price = divide(add(data['high'], data['low']), 2)
    # ts_delta((high + low) / 2, 1)
    delta_mid_price = ts_delta(mid_price, 1)
    # ts_corr(vwap, ts_delta((high + low) / 2, 1), 6)
    corr_vwap_delta_mid_price = ts_corr(data['vwap'], delta_mid_price, d=6)
    # rank(ts_corr(vwap, ts_delta((high + low) / 2, 1), 6))
    rank_corr_vwap_delta_mid_price = rank(corr_vwap_delta_mid_price, rate=2)

    # 部分2: 衰减收盘价排名与平均成交额长期相关性的时序排名
    # ts_decay_linear(close, 10)
    decay_linear_close = ts_decay_linear(data['close'], d=10)
    # rank(ts_decay_linear(close, 10))
    rank_decay_linear_close = rank(decay_linear_close, rate=2)
    # adv(vol, 20)
    adv_vol_20 = adv(data['vol'], d=20)
    # ts_corr(rank(ts_decay_linear(close, 10)), adv(vol, 20), 10)
    corr_rank_decay_adv = ts_corr(rank_decay_linear_close, adv_vol_20, d=10)
    # ts_rank(ts_corr(rank(ts_decay_linear(close, 10)), adv(vol, 20), 10), 5)
    ts_rank_corr_rank_decay_adv = ts_rank(corr_rank_decay_adv, d=5)

    # 部分3: 长期波动率和近期量价相关性符号调整
    # ts_std_dev(returns, 90)
    std_dev_returns = ts_std_dev(data['returns'], d=90)
    # (ts_std_dev(returns, 90) + 1)
    denominator = add(std_dev_returns, 1)

    # ts_corr(close, vol, 5)
    corr_close_vol_5 = ts_corr(data['close'], data['vol'], d=5)
    # sign(ts_corr(close, vol, 5))
    sign_corr_close_vol_5 = sign(corr_close_vol_5)
    # -1 * sign(ts_corr(close, vol, 5))
    sign_multiplier = multiply(-1, sign_corr_close_vol_5)

    # 组合计算
    # numerator = rank_corr_vwap_delta_mid_price * ts_rank_corr_rank_decay_adv
    numerator = multiply(rank_corr_vwap_delta_mid_price, ts_rank_corr_rank_decay_adv)

    # Factor = (numerator / denominator) * sign_multiplier
    factor = multiply(divide(numerator, denominator), sign_multiplier)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
