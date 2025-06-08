import inspect
import os
import sys
# parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_rank, ts_delta, adv, divide, multiply, log

def factor_0273(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(rank(ts_rank(close, 10)), rank(ts_delta(volume, 5)), 8))) * rank(log(divide(adv(vol, 60), adv(vol, 20))))
    中文描述: 该因子旨在捕捉价格动量衰竭与成交量异常变动的结合效应，并筛选出在不同时间窗口内成交额相对异动的股票。因子核心逻辑分为两部分：首先，计算过去10日收盘价时间序列排名与过去5日成交量一阶差分排名在8个周期内的相关性，并对该相关性进行负向排名。这部分旨在寻找价格动量强劲（高ts_rank）但成交量已经开始出现异动（ts_delta(volume)可能处于极端值，如突然放大或萎缩），或者价格动量衰竭（低ts_rank）但成交量仍在持续变动的股票对。负向排名使得相关性越负（例如价格和成交量变动趋势相反），或相关性越小（如果价格动量排名与成交量差分排名都较低），因子值可能越高。其次，计算60日平均成交额与20日平均成交额比值的对数，并进行排名。这部分旨在识别在长期和短期成交额平均值之间存在较大差异的股票，这可能预示着资金行为的变化。最后，将两部分的结果相乘，以强化在价格动量与成交量关系异常且成交额结构发生变化的股票上的信号。
    因子应用场景:
    1. 捕捉短期反转机会：通过结合价格动量和成交量结构变化，识别可能发生价格反转的股票。
    2. 量价背离分析：当价格动量和成交量无法形成合力时，可能预示原有趋势的强度减弱。
    3. 资金异动识别：不同时间窗口的平均成交额比值变化，有助于揭示主力资金或大额交易的变化。
    """
    # 第一部分：价格动量与成交量差分的排名相关性
    # 1. 计算过去10天收盘价的时间序列排名
    ts_rank_close_10 = ts_rank(data['close'], 10)
    # 2. 对ts_rank_close_10进行横截面排名
    rank_ts_rank_close_10 = rank(ts_rank_close_10)

    # 3. 计算过去5天成交量的一阶差分
    ts_delta_volume_5 = ts_delta(data['vol'], 5) # 使用data['vol']表示volume
    # 4. 对ts_delta_volume_5进行横截面排名
    rank_ts_delta_volume_5 = rank(ts_delta_volume_5)

    # 5. 计算两个排名序列在8个周期内的相关性
    corr_ranks = ts_corr(rank_ts_rank_close_10, rank_ts_delta_volume_5, 8)
    # 6. 对相关性结果进行负向排名
    ranked_corr_neg = multiply(-1, rank(corr_ranks))

    # 第二部分：长期与短期平均成交额的比值排名
    # 7. 计算60日平均成交额
    # 假设adv函数接受data['vol'] 作为成交量输入，并自行计算amount
    # 如果adv实际需要amount，则需要修改为adv(data['amount'], 60)
    # 这里我们假设vol和amount是等效的使用方式，或者adv函数内部会处理
    adv_60 = adv(data['vol'], 60)
    # 8. 计算20日平均成交额
    adv_20 = adv(data['vol'], 20)

    # 9. 计算60日平均成交额与20日平均成交额的比值
    adv_ratio = divide(adv_60, adv_20)
    # 10. 对比值取自然对数
    log_adv_ratio = log(adv_ratio)
    # 11. 对对数结果进行排名
    ranked_log_adv_ratio = rank(log_adv_ratio)

    # 最终因子：两部分的乘积
    factor = multiply(ranked_corr_neg, ranked_log_adv_ratio)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data