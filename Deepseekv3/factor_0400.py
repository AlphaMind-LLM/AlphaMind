import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_scale, ts_sum, subtract, multiply, ts_corr, add, rank, signed_power, ts_delta, ts_decay_linear, ts_rank, adv, indneutralize, reverse


def factor_0400(data, **kwargs):
    """
    数学表达式: ts_scale(add(multiply(rank(ts_corr(ts_delta(vwap, 7), ts_decay_linear(vol, 14), 21)), ts_rank(signed_power(ts_sum(returns, 10), 2), 5)), multiply(signed_power(ts_delta(high, 1), 0.75), reverse(rank(ts_corr(indneutralize(low, data['industry']), adv(amount, 90), 30))))))
    中文描述: DynamicVolatilityMomentumAlpha因子旨在全面捕捉股票价格、成交量和行业资金流动的动态特征，特别是关注短期价格与成交量的协同效应、中期收益动量的强度以及长期高低价波动与行业资金流动的逆向关系。该因子由两大部分加权求和并进行标准化。第一部分侧重于短期价格动量与成交量的协同：计算（成交量加权平均价）在7天内的变化量与过去14天成交量线性衰减值在21天内的相关性，并对结果进行排名。该相关性旨在反映当前价格趋势是否得到成交量的有力支持。排名结果再乘以过去10天累计收益平方值在5天内的排名，以此放大那些具有强劲且持续收益股票的影响，并通过平方操作凸显更强的动量。这部分识别由量价共振驱动的短期强势或弱势股票。第二部分则关注长期高低价波动与行业资金流动的逆向关系：计算当日最高价与最低价之差在1天内的变化量的0.75次方，此操作强调价格波动性。然后与行业中性化的最低价和90日平均成交额（作为长期资金活跃度指标）在30天内的相关性排名取负后相乘。这部分旨在识别那些高低价波动突然放大，且其最低价与长期资金流向呈现较低或负相关性的股票，经过反向排名后，高值可能暗示这些股票存在被错误定价或潜在反转的机会。通过融合不同时间尺度的量价信息、非线性波动信号及行业中性化的资金流向，本因子期望能更全面地识别潜在的投资机会，尤其适用于捕捉短期复合动量与长期逆向资金流动的合力点。应用场景包括：1. 捕捉短期复合动量与长期逆向资金流向：识别短期内由成交量驱动的价格趋势，并结合长期资金流向的潜在反转信号。2. 增强选股策略：作为多因子模型中的高级因子，提高选股的准确性和鲁棒性。3. 市场微观结构分析：深入探索价格波动和成交量行为之间的非线性关联。参数解释：ts_corr中d1为vwap变化周期，d2为成交量衰减周期，corr_d为相关性计算周期；ts_delta中d为变化周期；ts_sum中d为收益累积周期；ts_rank中d为排名周期；signed_power中的y为次方数；adv中d为平均成交额周期；indneutralize用于行业中性化处理。
    """

    # 第一部分: 短期价格动量与成交量的协同
    # 1. 计算 ts_delta(vwap, 7)
    vwap_delta_7 = ts_delta(data['vwap'], d=7)

    # 2. 计算 ts_decay_linear(vol, 14)
    vol_decay_14 = ts_decay_linear(data['vol'], d=14)

    # 3. 计算 ts_corr(vwap_delta_7, vol_decay_14, 21)
    corr_price_vol = ts_corr(vwap_delta_7, vol_decay_14, d=21)

    # 4. 计算 rank(corr_price_vol)
    rank_corr_price_vol = rank(corr_price_vol)

    # 5. 计算 ts_sum(returns, 10)
    sum_returns_10 = ts_sum(data['returns'], d=10)

    # 6. 计算 signed_power(sum_returns_10, 2)
    powered_sum_returns = signed_power(sum_returns_10, 2)
    
    # 7. 计算 ts_rank(powered_sum_returns, 5)
    ts_rank_powered_returns = ts_rank(powered_sum_returns, d=5)

    # 8. 计算 multiply(rank_corr_price_vol, ts_rank_powered_returns)
    part1_raw = multiply(rank_corr_price_vol, ts_rank_powered_returns)

    # 第二部分: 长期高低价波动与行业资金流动的逆向关系
    # 1. 计算 (high - low) 的每日变化
    high_low_diff = subtract(data['high'], data['low'])
    delta_high_low_diff = ts_delta(high_low_diff, d=1)

    # 2. 计算 signed_power(delta_high_low_diff, 0.75)
    powered_delta_high_low_diff = signed_power(delta_high_low_diff, 0.75)

    # 3. 行业中性化最低价
    neutralized_low = indneutralize(data['low'], data['industry'])

    # 4. 计算 adv90
    data['adv90_calc'] = adv(data['amount'], 90) # 使用amount而非vol来计算adv

    # 5. 行业中性化adv90
    neutralized_adv90 = indneutralize(data['adv90_calc'], data['industry'])

    # 6. 计算 ts_corr(neutralized_low, neutralized_adv90, 30)
    corr_low_adv_neutralized = ts_corr(neutralized_low, neutralized_adv90, d=30)

    # 7. 计算 reverse(rank(corr_low_adv_neutralized))
    reverse_rank_corr_low_adv = reverse(rank(corr_low_adv_neutralized))

    # 8. 计算 multiply(powered_delta_high_low_diff, reverse_rank_corr_low_adv)
    part2_raw = multiply(powered_delta_high_low_diff, reverse_rank_corr_low_adv)

    # 最终因子: 两部分相加并标准化
    factor = ts_scale(add(part1_raw, part2_raw))

    # 清理中间计算变量
    del data['adv90_calc']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()