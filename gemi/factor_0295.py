import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_delta, multiply, subtract, ts_max, ts_std_dev, ts_rank

def factor_0295(data, **kwargs):
    """
    数学表达式: (multiply(rank(ts_decay_linear(ts_corr(open, ts_delta(vwap, 3), 7), 5)), subtract(rank(ts_max(subtract(high, low), 10)), ts_rank(ts_corr(close, ts_std_dev(vol, 15), 5), 10))))
    中文描述: VolPriceAnomalyMomentum因子旨在捕捉开盘量价异动与中短期价格波动动能的结合效应。该因子由两部分的乘积构成。第一部分通过计算开盘价与过去3日VWAP变动的7日相关性，并对该相关性序列进行5日线性衰减后进行排名，以量化开盘时市场对新信息的反应强度及其延续性。这部分融入了factor_0224和factor_0004中对开盘价与VWAP关系的捕捉，并借鉴factor_0095和factor_0224中的线性衰减机制，赋予近期数据更高权重，从而捕捉早盘敏感的市场信号。第二部分则是最高价与最低价之差在过去10天内最大值的排名，减去收盘价与过去15日成交量标准差在过去5天内相关性的时间序列排名。这部分受factor_0010中日内波幅的考量以及factor_0224中价格与成交量波动性相关性的启发，旨在衡量价格的潜在波动幅度和波动性与收盘价的关联程度，后者通过时间序列排名进一步平滑和判断趋势。最终因子值是这两部分的乘积。较高的因子值可能预示着股票在早盘表现出强劲的市场敏感性，并在中短期内保持了健康的波动和量价配合，可能指示着趋势的延续或反弹动能的增强；较低的因子值则可能暗示市场缺乏明确方向，或存在量价背离、趋势减弱的风险。该因子适用于捕捉市场短期和中期的量价异常行为，可用于趋势识别、动量策略或作为异常波动监测的辅助指标。
    """

    # 第一部分：开盘量价异动的衰减相关性排名
    # 参考 factor_0224 和 factor_0004 中对开盘价与VWAP关系的捕捉
    # 参考 factor_0095 和 factor_0224 中的线性衰减机制
    # 1. 计算 ts_delta(vwap, 3)
    delta_vwap_3 = ts_delta(data['vwap'], d=3)
    # 2. 计算 ts_corr(open, ts_delta(vwap, 3), 7)
    corr_open_delta_vwap = ts_corr(data['open'], delta_vwap_3, d=7)
    # 3. 计算 ts_decay_linear(corr_open_delta_vwap, 5)
    decay_corr_open_vwap = ts_decay_linear(corr_open_delta_vwap, d=5)
    # 4. 对衰减相关性进行排名
    part1 = rank(decay_corr_open_vwap)

    # 第二部分：中短期价格波动动能与成交量波动性关联
    # 参考 factor_0010 中日内波幅的考量
    # 参考 factor_0224 中价格与成交量波动性相关性的启发
    # 1. 计算 (high - low)
    high_minus_low = subtract(data['high'], data['low'])
    # 2. 计算 ts_max((high - low), 10)
    ts_max_high_low = ts_max(high_minus_low, d=10)
    # 3. 对ts_max_high_low进行排名
    rank_ts_max_high_low = rank(ts_max_high_low)

    # 4. 计算 ts_std_dev(vol, 15)
    std_dev_vol_15 = ts_std_dev(data['vol'], d=15)
    # 5. 计算 ts_corr(close, ts_std_dev(vol, 15), 5)
    corr_close_std_vol = ts_corr(data['close'], std_dev_vol_15, d=5)
    # 6. 计算 ts_rank(ts_corr(close, ts_std_dev(vol, 15), 5), 10)
    ts_rank_corr_close_std_vol = ts_rank(corr_close_std_vol, d=10)

    # 7. 计算 rank(ts_max(subtract(high, low), 10)) - ts_rank(ts_corr(close, ts_std_dev(vol, 15), 5), 10))
    part2 = subtract(rank_ts_max_high_low, ts_rank_corr_close_std_vol)

    # 最终因子值：第一部分乘以第二部分
    factor = multiply(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
