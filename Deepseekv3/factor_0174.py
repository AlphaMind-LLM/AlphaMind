import inspect
from Deepseekv3.operators import ts_scale, ts_corr, ts_rank, ts_delta, ts_max, ts_min, adv, subtract

def factor_0174(data, **kwargs):
    """
    数学表达式: ts_scale(ts_corr(ts_rank(close, 5), ts_rank(adv20, 10), 10) - ts_delta(ts_max(high, 20) - ts_min(low, 20), 5))
    中文描述: 该因子结合了价格-成交量相关性趋势和长期价格波动率的反转特性。首先，它计算了收盘价排名和20天平均成交额排名在过去10天内的相关性，以衡量短期量价匹配度。然后，计算过去20天最高价和最低价之差（作为衡量价格波动幅度的指标）的5天变化量，捕捉波动率的短期变化。最后，将这两部分相减并进行标准化处理。负值可能表示短期内量价相关性下降，同时波动幅度有扩大的趋势，预示着潜在的超买反转风险或情绪逆转；正值则可能表示量价相关性增强，波动幅度收敛，预示着趋势的延续或超卖反弹机会。
    因子应用场景：
    1. 识别市场情绪反转：因子值由正转负或负转正，可能预示市场情绪发生逆转。
    2. 捕捉超买超卖机会：极端负值可能预示超买，极端正值可能预示超卖。
    3. 辅助趋势跟踪或反转策略：结合价格走势，判断当前趋势的健康度或潜在反转信号。
    """

    # 参考 factor_0027 和 factor_0098，使用 adv 计算平均成交额
    adv20 = adv(data['amount'], d=20)

    # 参考 factor_0070 和 factor_0098，计算 ts_rank(close, 5) 和 ts_rank(adv20, 10)
    ts_rank_close = ts_rank(data['close'], d=5)
    ts_rank_adv20 = ts_rank(adv20, d=10)

    # 参考 factor_0070 和 factor_0098，计算 ts_corr(ts_rank(close, 5), ts_rank(adv20, 10), 10)
    corr_term = ts_corr(ts_rank_close, ts_rank_adv20, d=10)

    # 参考 factor_0023 和 factor_0070，计算长期价格波动幅度 (ts_max(high, 20) - ts_min(low, 20))
    # 这是对传统波动率因子的创新性融合，通过极值差捕捉更直接的波动幅度
    max_high_20 = ts_max(data['high'], d=20)
    min_low_20 = ts_min(data['low'], d=20)
    volatility_range = subtract(max_high_20, min_low_20)

    # 参考 factor_0023，计算波动幅度的短期变化 ts_delta(volatility_range, 5)
    delta_volatility = ts_delta(volatility_range, d=5)

    # 结合两部分，并进行标准化处理，参考 factor_0027
    # 使用 subtract 算子进行相减操作
    combined_term = subtract(corr_term, delta_volatility)
    factor = ts_scale(combined_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()