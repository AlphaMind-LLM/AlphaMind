import inspect
import numpy as np
from operators import rank, ts_decay_linear, ts_corr, ts_delta, multiply, subtract, ts_max, ts_std_dev, ts_rank, add, divide, adv

def factor_0417(data, **kwargs):
    """
    数学表达式: subtract(multiply(rank(ts_decay_linear(ts_corr(add(open, close), ts_delta(vwap, 3), 7), 5)), subtract(rank(ts_max(divide(subtract(high, low), vol), 10)), ts_rank(ts_corr(close, ts_std_dev(amount, 15), 5), 10))), multiply(-1, ts_corr(rank(open), ts_rank(adv(vol, 10), 10), 10)))
    描述: VolWeightedPriceFlowAnomaly因子旨在捕捉市场深层波动、开盘信息传导效率以及量价关系的反转信号。该因子由两部分相减构成，创新性地整合了价格波动率与成交量的加权处理，并强化了对异常信号的捕捉。第一部分（加权价格波动与情绪传导）：该部分借鉴了factor_0295的开盘情绪捕捉，并进行了创新性处理。首先，计算 (open + close) 与过去3日VWAP变动在7天内的相关性，并对该相关性序列进行5日线性衰减后进行排名。使用 (open + close) 而非单独open，旨在更全面地捕捉开盘与收盘价对VWAP趋势的综合影响，尤其体现盘中整体情绪的延续性。接着，计算日内高低价差与成交量的比值（单位成交量引致的价格波动，反映波动性效率），并取其10日最大值后进行排名。这部分创新性地引入了成交量作为衡量波动效率的分母，而非单纯依靠价格波动，以更精细地识别在低成交量下可能被放大的价格异常波动。最后，减去收盘价与过去15日成交额标准差在5天内相关性的时间序列排名。这里的创新是将对波动性的衡量从成交量标准差扩展到成交额标准差，成交额更能反映实际资金流动引起的波动，而时间序列排名则平滑了短期噪声，强化了对长期趋势中量价协调性的判断。这部分旨在衡量加权价格的潜在波动幅度和波动性与收盘价的关联程度。第二部分（平滑量价背离与市场预期修正）：此部分结合了factor_0002和factor_0077的思想，并进行了平滑化改进。计算过去10天内开盘价排名与经过10日平均成交量（adv(vol, 10)）的时间序列排名之间的相关系数，并取负值。与factor_0002直接使用成交量排名不同，此处对成交量先进行10日平均处理（adv），再进行10日时间序列排名，以进一步平滑瞬时波动，使其更能反映交易量的趋势性强度和资金流向，降低噪声，提升信号稳定性。取负值旨在识别开盘价与平滑后的成交量之间潜在的背离。当负相关性越强，可能意味着市场对开盘价的预期与实际交易行为越不一致，预示着潜在的反转机会或市场情绪的过度波动，尤其是在有长期资金流支撑的情况下。最终，因子值是第一部分减去第二部分。这种减法结构旨在放大核心情绪与波动异常的同时，剔除或反向放大量价背离的信号，使得因子在捕捉趋势与反转之间取得更精妙的平衡。较高的因子值可能预示着股票在开盘阶段表现出加权价格的强烈市场敏感性，同时在价格波动中伴随着成交量的有效性，并且在情绪传导与平滑量价关系中存在利好的异常，这些综合信号可能指示着趋势的延续或反弹动能的增强；较低的因子值则可能暗示市场缺乏明确方向，或存在量价背离、趋势减弱的风险。该因子适用于捕捉市场短期和中期的量价异常行为，可用于趋势识别、动量策略或作为异常波动监测的辅助指标。
    """

    # 第一部分：加权价格波动与情绪传导
    # 1. 计算 (open + close)
    open_close_sum = add(data['open'], data['close'])
    # 2. 计算 ts_delta(vwap, 3)
    delta_vwap_3 = ts_delta(data['vwap'], d=3)
    # 3. 计算 ts_corr((open + close), ts_delta(vwap, 3), 7)
    corr_open_close_delta_vwap = ts_corr(open_close_sum, delta_vwap_3, d=7)
    # 4. 计算 ts_decay_linear(corr_open_close_delta_vwap, 5)
    decay_corr_open_close_vwap = ts_decay_linear(corr_open_close_delta_vwap, d=5)
    # 5. 对衰减相关性进行排名
    part1_sub1 = rank(decay_corr_open_close_vwap)

    # 6. 计算 (high - low) / vol
    high_low_diff_div_vol = divide(subtract(data['high'], data['low']), data['vol'])
    # 7. 计算 ts_max(high_low_diff_div_vol, 10)
    ts_max_high_low_div_vol = ts_max(high_low_diff_div_vol, d=10)
    # 8. 对ts_max_high_low_div_vol进行排名
    rank_ts_max_high_low_div_vol = rank(ts_max_high_low_div_vol)

    # 9. 计算 ts_std_dev(amount, 15)
    std_dev_amount_15 = ts_std_dev(data['amount'], d=15)
    # 10. 计算 ts_corr(close, ts_std_dev(amount, 15), 5)
    corr_close_std_amount = ts_corr(data['close'], std_dev_amount_15, d=5)
    # 11. 计算 ts_rank(ts_corr(close, ts_std_dev(amount, 15), 5), 10)
    ts_rank_corr_close_std_amount = ts_rank(corr_close_std_amount, d=10)

    # 12. 组合part1的第二部分和第三部分
    part1_sub2 = subtract(rank_ts_max_high_low_div_vol, ts_rank_corr_close_std_amount)

    # 13. 最终第一部分为两部分的乘积
    part1_final = multiply(part1_sub1, part1_sub2)

    # 第二部分：平滑量价背离与市场预期修正
    # 1. 计算 rank(open)
    rank_open = rank(data['open'])
    # 2. 计算 adv(vol, 10)
    adv_vol_10 = adv(data['vol'], d=10)
    # 3. 计算 ts_rank(adv_vol_10, 10)
    ts_rank_adv_vol = ts_rank(adv_vol_10, d=10)
    # 4. 计算 ts_corr(rank(open), ts_rank(adv_vol_10, 10), 10)
    corr_rank_open_ts_rank_adv_vol = ts_corr(rank_open, ts_rank_adv_vol, d=10)
    # 5. 取负值
    part2 = multiply(-1, corr_rank_open_ts_rank_adv_vol)

    # 最终因子值：第一部分减去第二部分
    factor = subtract(part1_final, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
