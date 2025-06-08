import inspect
import numpy as np
from operators import rank, ts_covariance, ts_delta, ts_corr, ts_rank, adv, subtract, add, multiply # Ensure all used operators are imported

def factor_0188(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_covariance(rank(ts_delta(close, 3)), rank(ts_delta(vol, 3)), 15))) + (ts_corr(ts_rank(vwap, 7), ts_rank(adv(vol, 7), 7), 12) - ts_corr(ts_rank(vwap, 25), ts_rank(adv(vol, 25), 25), 25))
    中文描述: 该因子旨在捕捉短期价格与成交量变动趋势的协方差，并结合价量关系短期与长期相关性的背离。它融合了参考因子0012对量价协方差的关注，以及0044、0059、0078中对量价趋势、动量和行业中性化处理的思路，但进行了创新性调整。左侧部分计算过去15天收盘价和成交量3日变化量的排序协方差的负数排序，以衡量短期内量价同向变动的强度。负值越大，表示短期量价联动越弱或呈现反向趋势。这部分强调的是价量变动的同步性，而非绝对变化。右侧部分是成交量加权平均价和平均成交额短期（7日）相关性与长期（25日）相关性的差值。这个差值反映了短期量价关系与长期量价关系之间的背离程度。正值表示短期量价联动增强，负值则表示短期量价联动减弱。通过结合短期量价变动的协方差和短期/长期价量相关性的比较，该因子试图识别那些在短期内量价关系出现异常，同时其短期和长期价量联动模式存在显著差异的股票。应用场景：1. 趋势和反转信号：当因子值较高时，可能预示着短期市场情绪混乱，量价关系不稳定，或者短期内量价配合发生显著变化，可能存在短期趋势改变或反转的机会。2. 风险管理：识别价格上涨但成交量不足，或价格下跌但成交量异常放大的股票，这些可能预示着风险积聚或市场操纵。3. 综合评估：作为一个复合因子，可用于多因子模型中，辅助判断股票的内在强度和流动性质量。相对前次因子，本因子将时滞从2日调整为3日，将协方差计算周期从10天调整为15天，使得短期量价关系捕捉更具平滑性。同时，右侧相关性部分，从简单的close/volume转换为vwap/adv(volume)，能够更有效地捕捉价格动态和真实交易活动，并且调整了短期和长期周期，使得捕捉的背离信号更明显，旨在通过更精细的量价耦合来提升因子的有效性。
    """

    # Left part: -1 * rank(ts_covariance(rank(ts_delta(close, 3)), rank(ts_delta(vol, 3)), 15))
    # 1. Calculate ts_delta(close, 3)
    delta_close = ts_delta(data['close'], d=3)
    # 2. Calculate ts_delta(vol, 3)
    delta_vol = ts_delta(data['vol'], d=3)
    # 3. Calculate rank(ts_delta(close, 3))
    rank_delta_close = rank(delta_close)
    # 4. Calculate rank(ts_delta(vol, 3))
    rank_delta_vol = rank(delta_vol)
    # 5. Calculate ts_covariance(rank(ts_delta(close, 3)), rank(ts_delta(vol, 3)), 15)
    cov_rank_deltas = ts_covariance(rank_delta_close, rank_delta_vol, d=15)
    # 6. Calculate rank(ts_covariance(rank(ts_delta(close, 3)), rank(ts_delta(vol, 3)), 15))
    ranked_cov = rank(cov_rank_deltas)
    # 7. Calculate -1 * rank(...)
    left_component = multiply(-1, ranked_cov)

    # Right part: (ts_corr(ts_rank(vwap, 7), ts_rank(adv(vol, 7), 7), 12) - ts_corr(ts_rank(vwap, 25), ts_rank(adv(vol, 25), 25), 25))
    # 1. Calculate adv(vol, 7) and adv(vol, 25)
    adv_vol_7 = adv(data['vol'], d=7)
    adv_vol_25 = adv(data['vol'], d=25)

    # 2. Calculate ts_rank(vwap, 7) and ts_rank(vwap, 25)
    ts_rank_vwap_7 = ts_rank(data['vwap'], d=7)
    ts_rank_vwap_25 = ts_rank(data['vwap'], d=25)

    # 3. Calculate ts_rank(adv(vol, 7), 7) and ts_rank(adv(vol, 25), 25)
    ts_rank_adv_7 = ts_rank(adv_vol_7, d=7)
    ts_rank_adv_25 = ts_rank(adv_vol_25, d=25)

    # 4. Calculate ts_corr(ts_rank(vwap, 7), ts_rank(adv(vol, 7), 7), 12)
    corr_short = ts_corr(ts_rank_vwap_7, ts_rank_adv_7, d=12)

    # 5. Calculate ts_corr(ts_rank(vwap, 25), ts_rank(adv(vol, 25), 25), 25)
    corr_long = ts_corr(ts_rank_vwap_25, ts_rank_adv_25, d=25)

    # 6. Calculate (corr_short - corr_long)
    right_component = subtract(corr_short, corr_long)

    # Final factor: left_component + right_component
    factor = add(left_component, right_component)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
