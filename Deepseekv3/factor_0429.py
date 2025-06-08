import inspect
from Deepseekv3.operators import rank, ts_delta, ts_decay_linear, ts_std_dev, sign, divide, ts_sum, adv, multiply, subtract, ts_rank, ts_min, add

def factor_0429(data, **kwargs):
    """
    数学表达式: rank(add(multiply(sign(ts_delta(close, 5)), ts_decay_linear(ts_std_dev(vwap, 10), 8)), multiply(ts_decay_linear(divide(ts_sum(vol, 3), adv(vol, 60)), 7), subtract(ts_rank(high, 5), ts_min(low, 5))))) 
    中文描述: 动态动量反转因子旨在通过更精准地捕捉价格变化的方向性、加权平均价波动性的衰减、以及短期成交量活性与价格极端性偏离，以识别市场潜在的趋势反转信号。这个因子融合了趋势跟踪、波动性分析和量价关系：
    1.  **动态价格趋势与波动衰减：** 使用过去5天收盘价变化的符号（`sign(ts_delta(close, 5))`）捕捉短期价格方向。将其与过去10天成交量加权平均价（VWAP）标准差的8天线性衰减值（`ts_decay_linear(ts_std_dev(vwap, 10), 8)`）相乘。这一部分旨在衡量短期趋势的强度及其波动性的变化。衰减的VWAP标准差可以提示波动性从高峰向平稳过渡，这往往是趋势转换或动能耗尽的信号。
    2.  **衰减量价活性与极端价格偏离：** 计算过去3天成交量总和与过去60天平均成交量的比值，并对其应用7天线性衰减（`ts_decay_linear(divide(ts_sum(vol, 3), adv(vol, 60)), 7)`）。这能够捕捉近期成交量相对于长期均值的活跃程度，并强调近期的量价关系。接着，将此结果与最高价的5日时间序列排名（`ts_rank(high, 5)`）减去最低价的5日最小值（`ts_min(low, 5)`）的差值相乘。最高价的排名能够指示近期股价的强势程度，而最低价的最小值则代表了近期的价格支撑。它们的差值衡量了价格在短期内的上升潜力和远离极端低点的能力，结合衰减的量价活性，能够更有效地识别那些在量能配合下具备反转向上或向下潜力的股票。
    3.  **综合与排名：** 将上述两个核心部分相加，并通过全市场排名（`rank`）进行标准化，以提供全市场范围内的可比性。因子值越高，可能预示着更强的买入反转潜力；因子值越低，可能预示着更强的卖出反转潜力。

    因子应用场景：
    *   **趋势反转预测：** 识别那些在短期内价格趋势方向明确，波动性正在衰减，且量价关系和价格极端性偏离指示潜在反转的股票。例如，在下跌趋势中，当VWAP波动性衰减且短期放量，同时股价远离近期低点时，可能预示底部反弹。
    *   **量价行为分析：** 该因子深入分析了量能与价格互动，特别强调近期效应，有助于发现量能异动与价格趋势的共振或背离，如放量突破或缩量回调。
    *   **风险管理与仓位调整：** 作为辅助工具，在关键拐点出现时提供信号，帮助投资者决定是持有、加仓还是减仓，以适应市场动态变化。
    """

    # 1. 动态价格趋势与波动衰减部分
    # ts_delta(close, 5) 捕捉短期价格变化方向
    delta_close_5 = ts_delta(data['close'], 5)
    # sign() 取符号
    sign_delta_close_5 = sign(delta_close_5)
    
    # ts_std_dev(vwap, 10) 计算VWAP的波动性
    std_dev_vwap_10 = ts_std_dev(data['vwap'], 10)
    # ts_decay_linear(std_dev_vwap_10, 8) 应用线性衰减反映近期波动性变化
    decayed_std_dev_vwap = ts_decay_linear(std_dev_vwap_10, 8)

    # multiply() 结合价格方向和波动性衰减
    part1 = multiply(sign_delta_close_5, decayed_std_dev_vwap)

    # 2. 衰减量价活性与极端价格偏离部分
    # ts_sum(vol, 3) 计算短期成交量总和
    sum_vol_3 = ts_sum(data['vol'], 3)
    # adv(vol, 60) 计算长期平均成交量
    adv_vol_60 = adv(data['vol'], d=60)
    # divide() 计算短期与长期成交量比值
    vol_ratio = divide(sum_vol_3, adv_vol_60)
    # ts_decay_linear(vol_ratio, 7) 对成交量比值应用线性衰减
    decayed_vol_ratio = ts_decay_linear(vol_ratio, 7)

    # ts_rank(high, 5) 最高价的5日时间序列排名
    rank_high_5 = ts_rank(data['high'], 5)
    # ts_min(low, 5) 最低价的5日最小值
    min_low_5 = ts_min(data['low'], 5)
    # subtract() 价格极端性偏离
    price_extremity_diff = subtract(rank_high_5, min_low_5)
    
    # multiply() 结合衰减量价活性与价格极端性偏离
    part2 = multiply(decayed_vol_ratio, price_extremity_diff)

    # 3. 综合与排名
    # add() 将两部分相加
    combined_parts = add(part1, part2)
    # rank() 进行全市场排名
    factor = rank(combined_parts)
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()