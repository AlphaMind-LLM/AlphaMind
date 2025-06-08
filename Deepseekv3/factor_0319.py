import inspect
from Deepseekv3.operators import rank, add, ts_decay_linear, ts_corr, ts_rank, ts_delta, ts_std_dev, divide, adv, subtract

def factor_0319(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(ts_decay_linear(ts_corr(ts_rank((volume / adv(vol, 20)), 7), ts_delta(vwap, 5), 12), 7), ts_decay_linear(ts_std_dev(high - low, 10), 15))))
    中文描述: 该创新因子旨在通过结合优化后的量价关系指标和更广义的波动性指标，更精确地捕捉短期市场异动和趋势延续性。在上次迭代中，因子F#factor_0007#DEFAULT与factor_0105存在较高的相关性，主要原因是两者均高度依赖于'close-open'的波动性度量。为进一步降低相关性并提升因子独特性，本次优化将波动性指标从'close - open'（日内价差）的标准差扩展到'high - low'（日内振幅）的标准差，以捕捉更全面的日内价格波动范围，并沿用其衰减处理以平滑短期噪声。同时，为了更精细化捕捉量价关系，成交量部分从原始成交量排名改为成交量与过去20天平均成交量比率的排名，参数设置保持一致。因子值越小，表明股票在近期呈现出较低的日内振幅衰减波动性和积极的量价协同趋势，可能预示着更强的上涨潜力和稳定性。该因子可应用于识别具有持续动能和相对稳定性、且具有独特日内波动特征的股票，适合趋势跟踪和多因子模型构建。
    """

    # 1. 计算 adv20
    adv20 = adv(data['vol'], d=20)

    # 2. 计算 (volume / adv20)
    volume_adv_ratio = divide(data['vol'], adv20)

    # 3. 计算 ts_rank((volume / adv20), 7)
    ts_rank_volume_ratio = ts_rank(volume_adv_ratio, 7)

    # 4. 计算 ts_delta(vwap, 5)
    ts_delta_vwap = ts_delta(data['vwap'], 5)

    # 5. 计算 ts_corr(ts_rank((volume / adv20), 7), ts_delta(vwap, 5), 12)
    correlation_term = ts_corr(ts_rank_volume_ratio, ts_delta_vwap, 12)

    # 6. 计算 ts_decay_linear(correlation_term, 7)
    decayed_correlation = ts_decay_linear(correlation_term, 7)

    # 7. 计算 (high - low)
    high_minus_low = subtract(data['high'], data['low'])

    # 8. 计算 ts_std_dev((high - low), 10)
    std_dev_high_low = ts_std_dev(high_minus_low, 10)

    # 9. 计算 ts_decay_linear(std_dev_high_low, 15)
    decayed_volatility = ts_decay_linear(std_dev_high_low, 15)

    # 10. 计算 add(decayed_correlation, decayed_volatility)
    sum_expression = add(decayed_correlation, decayed_volatility)

    # 11. 计算 -1 * rank(sum_expression)
    factor = -1 * rank(sum_expression, 2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data