import inspect
import numpy as np
from operators import rank, ts_corr, ts_sum, multiply, ts_decay_linear, indneutralize, abs, ts_delta, ts_rank, adv, add, subtract, divide, signed_power, log

def factor_0310(data, **kwargs):
    """
    数学表达式: subtract(multiply(-1, ts_sum(rank(ts_decay_linear(ts_corr(indneutralize(vwap, IndClass.sector), signed_power(ts_delta(add(close, open), 2), 2), 10), 15)), 5)), divide(ts_rank(ts_decay_linear(abs(subtract(ts_delta(vwap, 3), ts_delta(close, 3))), 20), 10), add(rank(ts_corr(close, adv20, 10)), ts_rank(abs(returns), 5))))
    中文描述: 本因子旨在捕捉市场情绪与短期价格反转的动态协同，通过融合行业中性化后的量价关系、日内价格行为、以及价格变动一致性、流动性与收益率波动等多个维度进行创新性计算。因子主要由两大部分构成：

第一部分（反转信号源）：首先计算经过行业中性化处理的成交量加权平均价（vwap）与 (close + open) 2日差分平方的相关性，旨在捕捉日内价格行为（开盘价和收盘价之和的变动，衡量日内价格冲击）与成交量加权平均价的协同效应，该差分平方可以视为价格“冲击力”的衡量，并且使用行业中性化处理去除行业层面影响；然后对这个相关性进行15天的线性衰减处理，并对其排名进行5天的负向累加求和。这半部分着重于捕捉经过行业调整后，价格行为与量价关系动态变化中的短期反转或延续信号。通过负向累加，旨在寻找那些近期量价关系异动，并可能发生反转的股票。

第二部分（动量与流动性过滤器）：计算成交量加权平均价和收盘价3日差值之差的绝对值的线性衰减值，并对其进行10日时间序列排名，旨在衡量短期价格变化的一致性与波动持续性。此结果除以收盘价与20日平均成交额的相关性排名，并加上收益率绝对值的5日时间序列排名。这引入了更直接的流动性衡量和短期收益率波动作为组合修正项，以增强因子的解释力，过滤掉纯粹的噪音和不稳定的反转信号，只保留那些在价格行为、流动性和收益率波动层面有一定支撑的反转。

最终，将第二部分作为第一部分的“修正项”或“过滤项”，从第一部分减去第二部分。该因子值越低（负向绝对值越大），可能预示着股票具有更好的未来表现，即存在潜在的买入机会。负号表示该因子值越低，可能预示着股票具有更大的短期反转潜力。 本因子特别关注：
1. 行业中性化和日内价格行为：通过 indneutralize(vwap, IndClass.sector) 和 signed_power(ts_delta(add(close, open), 2), 2) 捕捉剔除行业噪音后的，与日内交易行为紧密相关的量价关系，这有助于识别更纯粹的个股层面异动。
2. 波动差异与一致性：引入 abs(subtract(ts_delta(vwap, 3), ts_delta(close, 3))) 来衡量VWAP和收盘价短期变动的一致性，这能够区分是整体市场趋势下的波动还是单一价格指标的波动。
3. 收益率波动：通过 ts_rank(abs(returns), 5) 引入短期收益率的波动性，筛选出在短期内具有较强波动特点的股票，可能是信号更强烈的反转目标。
4. 衰减与累加：广泛使用 ts_decay_linear 和 ts_sum，使得因子对近期数据敏感，并对短期内的累积表现给出权重。
5. 多维度协同：综合考虑价格、成交量、收益率、市值和行业因素，力求从多个视角捕捉市场微观结构和情绪变动，而非单一维度的信息。

应用场景：
1. 短期反转策略：因子值极低可能预示着股票处于超卖或短期情绪压制状态，具有反转潜力，可作为反向操作的信号，尤其适用于寻找那些在日内有异动但整体趋势或流动性有支撑的反转机会。
2. 趋势强度判断：当因子处于极端值时，结合其他趋势指标，有助于判断当前趋势是否面临转折或过度延伸。
3. 量化选股：适用于构建结合了动量反转和市场流动性因素的综合策略，尤其适用于对市场情绪和交易行为较为敏感的交易策略。
    """

    if 'industry' not in data.columns and 'sector' not in data.columns:
        raise ValueError("必需包含'industry'或'sector'数据用于行业中性化")
    industry_col = 'industry' if 'industry' in data.columns else 'sector'

    # Factor Part 1: 量价协同性与衰减 (反转信号源)
    # 1.1 行业中性化 vwap
    neutral_vwap = indneutralize(data['vwap'], data[industry_col])
    # 1.2 (close + open) 的2日差分平方
    close_plus_open_delta_squared = signed_power(ts_delta(add(data['close'], data['open']), 2), 2)
    # 1.3 行业中性化 vwap 与 (close + open) 2日差分平方的相关性 (d=10)
    corr_part1 = ts_corr(neutral_vwap, close_plus_open_delta_squared, d=10)
    # 1.4 相关性的线性衰减 (d=15)
    decay_corr_part1 = ts_decay_linear(corr_part1, d=15)
    # 1.5 衰减值的排名
    rank_decay_corr_part1 = rank(decay_corr_part1)
    # 1.6 过去 5 天排名的负向累加
    part1_expr = multiply(-1, ts_sum(rank_decay_corr_part1, d=5))

    # Factor Part 2: 价格动量与市场关注度 (动量与流动性过滤器)
    # 2.1 vwap 和 close 3日差值之差的绝对值
    vwap_delta_3 = ts_delta(data['vwap'], d=3)
    close_delta_3 = ts_delta(data['close'], d=3)
    price_diff_abs = abs(subtract(vwap_delta_3, close_delta_3))
    # 2.2 价格变动绝对值的线性衰减 (d=20)
    decay_price_diff = ts_decay_linear(price_diff_abs, d=20)
    # 2.3 衰减后价格变动排名的历史排名 (10)
    ts_rank_decay_price_diff = ts_rank(decay_price_diff, d=10)
    
    # 2.4 20日平均成交额 (adv20)
    adv20_data = adv(data['amount'], d=20)
    # 2.5 close 与 adv20 的相关性 (d=10) 并排名
    corr_close_adv20 = ts_corr(data['close'], adv20_data, d=10)
    rank_corr_close_adv20 = rank(corr_close_adv20)

    # 2.6 收益率绝对值的5日时间序列排名
    ts_rank_abs_returns = ts_rank(abs(data['returns']), d=5)

    # 2.7 Part2 的分母处理，避免除零
    denominator_part2 = add(rank_corr_close_adv20, ts_rank_abs_returns)
    # 替换分母中可能存在的0值，避免除以零，这里用NaN替换，后续运算会跳过
    # denominator_part2 = np.where(denominator_part2 == 0, np.nan, denominator_part2)

    part2_expr = divide(ts_rank_decay_price_diff, denominator_part2)
    
    # 最终因子计算：第一部分减去第二部分
    factor = subtract(part1_expr, part2_expr)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()