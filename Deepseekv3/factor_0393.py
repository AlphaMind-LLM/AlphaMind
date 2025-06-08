import inspect
from Deepseekv3.operators import rank, ts_corr, ts_decay_linear, ts_delta, sign, adv, ts_std_dev, ts_delay, add, multiply, \
    subtract, ts_min, ts_rank

def factor_0393(data, **kwargs):
    """
    数学表达式: rank(add(multiply(ts_decay_linear(ts_corr(rank(close - ts_delay(close, 1)), rank(vol), 9), 15), sign(ts_delta(close, 5))), multiply(ts_decay_linear(ts_std_dev(vwap, 10), 12), subtract(ts_rank(ts_corr(high, adv5, 7), 6), ts_rank(ts_min(low, 8), 7)))))
    中文描述: 创新协同因子旨在通过融合短期量价动量衰减、波动率特征、成交额与价格相关性以及价格极端性偏离来捕捉市场中多维度信息。1. **衰减量价动量协同：** 借鉴factor_0329和factor_0035，计算1日收盘价变化排名和成交量排名的9天相关性，并进行15天线性衰减。这部分强调近期价量配合的持续性，并使其对近期市场变化更为敏感。2. **短期趋势方向确认：** 使用5日收盘价变化的符号作为乘数，强化与价量协同部分的关联，确保只在明确的短期趋势方向上累积信号。3. **衰减波动率与交易活跃度敏感性：** 借鉴factor_0389和factor_0079，计算10日VWAP的标准差并进行12天线性衰减，捕捉加权平均价的波动性。将其与一个表示交易活跃度与价格关系的指标相乘，该指标由最高价与5日平均成交额的7天相关性排名减去最低价8天内最小值的7天排名构成，旨在衡量价格相对于活跃度和极端低点的相对强度。通过这些模块的组合，该因子能够识别那些在明确短期趋势下，伴随着协调的量价关系和适度波动，同时具备一定活跃度和远离近期低点的股票。最终对所有分量加和后的结果进行全市场排名，以期获得更好的区分度。该因子可用于趋势跟踪、反转识别和多因子组合构建。
    """

    # ------ 第一部分：衰减量价动量协同与短期趋势确认 ------
    # 1. 计算 (close - ts_delay(close, 1))
    delta_close_1 = subtract(data['close'], ts_delay(data['close'], 1))
    # 2. 计算 rank(close - ts_delay(close, 1))
    rank_delta_close_1 = rank(delta_close_1)
    # 3. 计算 rank(vol)
    rank_vol = rank(data['vol'])
    # 4. 计算 ts_corr(rank(close - ts_delay(close, 1)), rank(vol), 9)
    corr_rank_price_vol = ts_corr(rank_delta_close_1, rank_vol, 9)
    # 5. 计算 ts_decay_linear(ts_corr(rank(close - ts_delay(close, 1)), rank(vol), 9), 15)
    decayed_price_vol_corr = ts_decay_linear(corr_rank_price_vol, 15)

    # 6. 计算 sign(ts_delta(close, 5))
    sign_delta_close_5 = sign(ts_delta(data['close'], 5))

    # 7. 第一部分综合结果: multiply(decayed_price_vol_corr, sign_delta_close_5)
    part1 = multiply(decayed_price_vol_corr, sign_delta_close_5)

    # ------ 第二部分：衰减波动率与交易活跃度/极端价格敏感性 ------
    # 1. 计算 ts_std_dev(vwap, 10)
    std_dev_vwap = ts_std_dev(data['vwap'], 10)
    # 2. 计算 ts_decay_linear(ts_std_dev(vwap, 10), 12)
    decayed_std_dev_vwap = ts_decay_linear(std_dev_vwap, 12)

    # 3. 计算 adv5
    adv5 = adv(data['amount'], d=5)
    # 4. 计算 ts_corr(high, adv5, 7)
    corr_high_adv5 = ts_corr(data['high'], adv5, 7)
    # 5. 计算 ts_rank(ts_corr(high, adv5, 7), 6)
    rank_corr_high_adv5 = ts_rank(corr_high_adv5, 6)

    # 6. 计算 ts_min(low, 8)
    ts_min_low_8 = ts_min(data['low'], 8)
    # 7. 计算 ts_rank(ts_min(low, 8), 7)
    rank_ts_min_low_8 = ts_rank(ts_min_low_8, 7)

    # 8. 计算 subtract(rank_corr_high_adv5, rank_ts_min_low_8)
    activity_extremity_diff = subtract(rank_corr_high_adv5, rank_ts_min_low_8)

    # 9. 第二部分综合结果: multiply(decayed_std_dev_vwap, activity_extremity_diff)
    part2 = multiply(decayed_std_dev_vwap, activity_extremity_diff)

    # ------ 最终因子：两部分相加，再进行全市场排名 ------
    factor = rank(add(part1, part2))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()