import inspect
from Deepseekv3.operators import rank, ts_decay_linear, ts_corr, ts_delta, sign, ts_rank, ts_sum, adv, subtract, multiply, abs, ts_arg_max, ts_scale

def factor_0178(data, **kwargs):
    """
    数学表达式: (subtract(rank(ts_decay_linear(sign(ts_corr(ts_delta(close, 1), sign(ts_delta(vol, 1)), 5)), 7)), rank(ts_decay_linear(ts_corr(returns, ts_rank(amount, 10), 6), 8))) * (1.0 - rank(ts_arg_max(abs(returns), 10)))) / (ts_scale(ts_sum(adv(amount, 30), 15)))
    中文描述: 该创新因子旨在结合短期价格趋势与成交量变化的相关性、波动性反转信号以及市场流动性，以识别潜在交易机会。具体计算逻辑如下：

    1. 分子第一部分：计算过去5天收盘价日变化方向与过去1天成交量变化方向的相关性，对结果取符号（sign），并进行7天的线性衰减加权。最后对结果进行排序。这部分旨在捕捉价格趋势是否得到成交量趋势的确认或背离。如果价格上涨或下跌伴随同方向的成交量变化，相关性较高；通过sign函数关注方向一致性。
    2. 分子第二部分：计算过去6天收益率与过去10天成交额排名（ts_rank）的相关性，并进行8天的线性衰减加权。最后对结果进行排序。这部分试图捕捉收益率的波动是否与市场关注度（通过成交额排名衡量）存在联动关系。
    3. 分子第三部分（反转信号）：计算过去10天绝对收益率最大值出现的位置索引的逆序百分比（1.0 - rank(...)），如果近期没有出现极端波动（即绝对收益率最大值出现时间较远），或者反转的强度较大时，该值会更高。这部分旨在引入短期反转或持续性信号。
    4. 最终形成的分子的创新点在于：它将第一部分和第二部分的排序结果做差，得到一个衡量两种量价关系差异的指标。再将此结果与短期反转信号相乘，旨在放大那些在不同量价维度上呈现特定模式（例如，价格与成交量变化方向一致性强但收益率与成交额排名相关性弱，或反之）且伴随短期反转潜力的股票。
    5. 分母：计算过去15天内，每日30天平均成交额的累积求和，并进行标准化。这部分作为流动性和市场关注度的调节项，旨在通过逆向加权，使得在类似分子信号下，流动性较低（但仍具有一定流动性基础）的股票获得更高的因子值，可能捕捉到被忽视或潜在价值重估的机会。标准化分母是为了更好地控制量级。

    应用场景：
    1. 短期反转与趋势跟踪混合策略：因子值较高可能预示着短期内量价关系出现特定组合特征，且有短期反转或趋势延续的潜力。可以根据因子值的正负和绝对值大小判断买入或卖出信号。
    2. 识别被市场低估的交易机会：通过分母的逆向加权，筛选出具备良好因子信号但流动性相对较低的股票，挖掘“价值洼地”。
    3. 高级量价分析：该因子综合了多种量价关系，可用于深入分析市场行为，识别异常现象。
    """

    # 分子第一部分
    # ts_delta(close, 1)
    delta_close = ts_delta(data['close'], 1)
    # ts_delta(vol, 1)
    delta_vol = ts_delta(data['vol'], 1)
    # sign(ts_delta(vol, 1))
    sign_delta_vol = sign(delta_vol)
    # ts_corr(ts_delta(close, 1), sign(ts_delta(vol, 1)), 5)
    corr_cl_sv = ts_corr(delta_close, sign_delta_vol, 5)
    # sign(ts_corr(ts_delta(close, 1), sign(ts_delta(vol, 1)), 5))
    sign_corr_cl_sv = sign(corr_cl_sv)
    # ts_decay_linear(sign(ts_corr(ts_delta(close, 1), sign(ts_delta(vol, 1)), 5)), 7)
    decay_sign_corr_cl_sv = ts_decay_linear(sign_corr_cl_sv, 7)
    # rank(ts_decay_linear(sign(ts_corr(ts_delta(close, 1), sign(ts_delta(vol, 1)), 5)), 7))
    part1_num = rank(decay_sign_corr_cl_sv)

    # 分子第二部分
    # ts_rank(amount, 10)
    rank_amount = ts_rank(data['amount'], 10)
    # ts_corr(returns, ts_rank(amount, 10), 6)
    corr_ret_ra = ts_corr(data['returns'], rank_amount, 6)
    # ts_decay_linear(ts_corr(returns, ts_rank(amount, 10), 6), 8)
    decay_corr_ret_ra = ts_decay_linear(corr_ret_ra, 8)
    # rank(ts_decay_linear(ts_corr(returns, ts_rank(amount, 10), 6), 8))
    part2_num = rank(decay_corr_ret_ra)

    # 分子第三部分 (反转信号)
    # abs(returns)
    abs_returns = abs(data['returns'])
    # ts_arg_max(abs(returns), 10)
    arg_max_abs_returns = ts_arg_max(abs_returns, 10)
    # rank(ts_arg_max(abs(returns), 10))
    rank_arg_max_abs_returns = rank(arg_max_abs_returns)
    # (1.0 - rank(ts_arg_max(abs(returns), 10)))
    reverse_rank_arg_max = subtract(1.0, rank_arg_max_abs_returns)

    # 最终分子
    # subtract(part1_num, part2_num)
    numerator_diff = subtract(part1_num, part2_num)
    # multiply(numerator_diff, reverse_rank_arg_max)
    numerator = multiply(numerator_diff, reverse_rank_arg_max)

    # 分母
    # adv(amount, 30)
    adv_amount_30 = adv(data['amount'], 30)
    # ts_sum(adv(amount, 30), 15)
    sum_adv_amount = ts_sum(adv_amount_30, 15)
    # ts_scale(ts_sum(adv(amount, 30), 15))
    denominator = ts_scale(sum_adv_amount)

    # 最终因子
    factor = numerator / denominator

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()