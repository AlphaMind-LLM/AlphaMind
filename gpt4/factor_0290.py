import inspect
import numpy as np
from operators import rank, ts_std_dev, add, subtract, abs, divide, ts_scale, ts_corr, ts_delta, ts_rank, ts_delay, multiply

def factor_0290(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_std_dev(divide(abs(subtract(open, ts_delay(close, 1))), ts_delay(close, 1)), 15), multiply(ts_scale(ts_corr(vol, ts_delta(close, 1), 25)), add(ts_rank(ts_std_dev(returns, 7), 7), multiply(0.5, ts_delay(ts_rank(ts_std_dev(returns, 7), 7), 1)))))))
    中文描述: OpenGapVolatilityCorrelationRankAugmented 因子旨在深入捕捉开盘跳空缺口相对百分比的波动性、成交量与价格变化相关性，以及近期和滞后收益率波动率排名的多重综合效用，尤其注重动量反转和趋势支撑的持续性和稳定性。它在参考因子 factor_0019 对开盘价的考量基础上，进一步融合了 factor_0017 和 factor_0031 对波动率、相关性、标准化和均值偏离的理念，并在其基础上引入了收益率波动率的当前和滞后排名，以体现市场对风险的认知差异及其延续性。具体计算方式是：首先计算当日开盘价与前一日收盘价差值相对于前一日收盘价的绝对百分比，并计算该百分比序列在过去15天的标准差，以此反映开盘跳空缺口相对幅度的历史波动程度，并进一步延长了回看期以平滑短期高频噪声，强调中期趋势。然后，计算过去25天成交量（vol）与收盘价当日变化量之间（ts_delta(close, 1)）的相关系数，并进行标准化处理。该部分旨在捕捉市场活跃度与当日价格变动强度之间的更长期关联，并加入了标准化，使其在不同股票间更具可比性。最后，计算过去7天收益率的标准差的7天排名，并将其与前一日的该排名（权重为0.5）进行加权求和，这部分量化了股票近期和稍早之前收益波动的相对大小及其“粘性”，并作为权重系数与前一部分结果相乘，以强调那些波动特征显著且具有一定持续性的股票。最终，将开盘缺口波动性与加权后的量价相关因子相加，并对结果取负排名。因子值越大，说明开盘缺口相对波动性高，且量价关系对当日价格变化的动量支撑强，同时近期和稍早前的收益率波动率相对较高且具有一定持续性，这可能预示着市场情绪的剧烈变化或潜在的短期反转、加速机会。该因子可用于识别：1. 具有较高相对开盘跳空波动性特征，且量价关系支撑明确的股票；2. 结合近期和滞后波动率的相对排名，寻找可能出现趋势延续或反转的动量股票；3. 作为多因子模型的一部分，与其他因子结合以优化选股策略，特别是在需要捕捉中期市场异动、风险偏好变化以及动量持续性的场景。
    """

    # 1. 计算 (open - ts_delay(close, 1))
    open_minus_prev_close = subtract(data['open'], ts_delay(data['close'], 1))

    # 2. 计算 abs((open - ts_delay(close, 1)))
    abs_open_minus_prev_close = abs(open_minus_prev_close)

    # 3. 计算 divide(abs((open - ts_delay(close, 1))), ts_delay(close, 1))
    relative_gap = divide(abs_open_minus_prev_close, ts_delay(data['close'], 1))

    # 4. 计算 ts_std_dev(relative_gap, 15)  - 延长回看期
    std_dev_relative_gap = ts_std_dev(relative_gap, 15)

    # 5. 计算 ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)

    # 6. 计算 ts_corr(vol, ts_delta(close, 1), 25) - 延长回看期
    corr_vol_delta_close = ts_corr(data['vol'], delta_close, 25)

    # 7. 计算 ts_scale(ts_corr(vol, ts_delta(close, 1), 25))
    scaled_corr_vol_delta_close = ts_scale(corr_vol_delta_close)

    # 8. 计算 ts_std_dev(returns, 7)
    std_dev_returns = ts_std_dev(data['returns'], 7)

    # 9. 计算 ts_rank(ts_std_dev(returns, 7), 7)
    rank_std_dev_returns = ts_rank(std_dev_returns, 7)

    # 10. 计算 ts_delay(ts_rank(ts_std_dev(returns, 7), 7), 1)
    delay_rank_std_dev_returns = ts_delay(rank_std_dev_returns, 1)

    # 11. 计算 add(ts_rank(ts_std_dev(returns, 7), 7), multiply(0.5, ts_delay(ts_rank(ts_std_dev(returns, 7), 7), 1)))
    weighted_rank_std_dev_returns = add(rank_std_dev_returns, multiply(0.5, delay_rank_std_dev_returns))

    # 12. 计算 multiply(ts_scale(ts_corr(vol, ts_delta(close, 1), 25)), weighted_rank_std_dev_returns)
    scaled_corr_weighted_rank = multiply(scaled_corr_vol_delta_close, weighted_rank_std_dev_returns)

    # 13. 计算 add(std_dev_relative_gap, scaled_corr_weighted_rank)
    sum_expression = add(std_dev_relative_gap, scaled_corr_weighted_rank)

    # 14. 计算 rank(sum_expression)
    ranked_sum = rank(sum_expression)

    # 15. 计算 -1 * rank(sum_expression)
    factor = -1 * ranked_sum

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()