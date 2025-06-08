import inspect
from Deepseekv3.operators import ts_scale, ts_corr, rank, ts_std_dev, ts_delta, add, reverse, ts_decay_linear, adv, ts_covariance, multiply

def factor_0374(data, **kwargs):
    """
    数学表达式: ts_scale(multiply(ts_corr(rank(ts_std_dev(ts_delta(add(close, vwap), 5), 10)), reverse(ts_decay_linear(adv(vol, 20), 15)), 10), ts_delta(ts_covariance(high, low, 25), 7)))
    中文描述: VolPriceMomentumConvergenceFactor旨在捕捉价格动量与成交量活跃度的协同效应，并通过高低价区协方差的短期变化，衡量市场内部趋势的收敛性。它首先计算收盘价与成交量加权平均价之和的5日差分，再计算其10日标准差，对结果进行排序，以衡量短期价格波动和重心变化的强弱及相对位置，这融合了factor_0068对vwap和差分的关注以及factor_0326对波动率排名的使用。同时，计算20日平均成交额进行15日线性衰减加权后取负值（reverse），以强调近期成交量的反向趋势，即成交量越小或以越快的速度衰减，该值越大，这借鉴了factor_0267通过反向衰减衡量市场异常动向的理念和本次用户反馈中对'reverse'的创新应用。然后，计算这两者在过去10天内的相关性，以衡量价格聚合动能与成交量反向趋势的匹配程度。其次，该因子创新性地引入了高低价在过去25天内的协方差，旨在捕捉价格区间内部的波动强度和方向性，并计算其在过去7天内的差分，这部分结合了factor_0012中对协方差的运用以及factor_0326中对高低价相关性及差分的考量，以揭示波动模式的短期变化。最后，将这两部分相乘，并通过ts_scale函数将结果标准化到0到1之间，强调因子值的相对强度。较高因子值可能表明短期价格动能与成交量反向（异常）趋势高度协同，且高低价区间内部波动模式的变化显示出趋势的收敛或强化；较低值则可能反映市场动能不足、量价关系混乱或内部波动模式不稳定。应用场景包括：1. 动能共振识别：识别价格合力动能与成交量反向活跃度之间具有健康或异常协同性的股票。2. 市场力量评估：通过内部波动模式的变化，辅助判断市场力量的收敛性或发散性。3. 趋势强度判断：结合因子值高低，辅助判断趋势的健康性和持续性，尤其关注量价背离可能带来的反转或加速信号。
    """

    # 1. 计算收盘价与VWAP之和的5日差分
    price_vwap_sum = add(data['close'], data['vwap'])
    delta_price_vwap = ts_delta(price_vwap_sum, d=5)

    # 2. 计算其10日标准差
    std_dev_delta_price_vwap = ts_std_dev(delta_price_vwap, d=10)

    # 3. 对结果进行排名
    rank_std_dev = rank(std_dev_delta_price_vwap)

    # 4. 计算20日平均成交额
    adv_vol_20 = adv(data['vol'], d=20)

    # 5. 对adv_vol_20进行15日线性衰减加权并取负值
    decayed_adv_vol_reversed = reverse(ts_decay_linear(adv_vol_20, d=15))

    # 6. 计算rank_std_dev和decayed_adv_vol_reversed在过去10天的相关性
    corr_momentum_vol_reverse = ts_corr(rank_std_dev, decayed_adv_vol_reversed, d=10)

    # 7. 计算高低价在过去25天内的协方差
    covariance_high_low = ts_covariance(data['high'], data['low'], d=25)

    # 8. 计算covariance_high_low在过去7天内的差分
    delta_covariance_high_low = ts_delta(covariance_high_low, d=7)

    # 9. 将两部分相乘
    product_term = multiply(corr_momentum_vol_reverse, delta_covariance_high_low)

    # 10. 标准化结果到0到1之间
    factor = ts_scale(product_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
