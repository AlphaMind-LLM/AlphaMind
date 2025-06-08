import inspect
import os
import sys
pydir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(pydir)
from operators import rank, ts_corr, ts_std_dev, sign, ts_delta, adv, ts_rank, add, multiply

def factor_0206(data, **kwargs):
    """
    数学表达式: (-1 * (rank(ts_std_dev(ts_corr(rank(close), rank(vol), 5), 3)) + sign(ts_delta(vwap, 2)) * ts_rank(adv(amount, 10), 5)))
    中文描述: VolPriceAnomalyMomentum (量价异常异动动量因子) 旨在捕捉市场中由于量价关系异常波动或短期趋势剧烈变化而产生的动量信号。该因子由两部分组成：第一部分是过去5天收盘价排名与成交量排名相关系数在过去3天内的标准差的排名，用于识别量价关系稳定性的异常波动。第二部分是过去2天VWAP（成交量加权平均价）变化方向的符号，乘以过去10天平均成交额的排名的5天时间排名，用于衡量成交量趋势与短期市场方向的结合。最后，将两部分结果相加并取负值，使得因子值越高，表示量价关系异常和/或成交量趋势与短期市场方向的结合越显著，可能预示着潜在的短期反转或持续动量。
    应用场景：
    1. 短期反转策略：因子值极端时，可能指示市场情绪过度，股价短期可能反转。
    2. 捕捉异常波动：识别潜在的市场操纵或信息不对称导致的异常量价行为。
    3. 事件驱动策略：在重大消息发布后，观察该因子变化以评估市场反应的持续性。
    """

    # 第一部分: 量价相关性波动性排名
    # 1. 计算 rank(close)
    rank_close = rank(data['close'])
    # 2. 计算 rank(vol)
    rank_vol = rank(data['vol'])
    # 3. 计算 ts_corr(rank(close), rank(vol), 5) - 过去5天收盘价排名与成交量排名的相关性
    corr_close_vol = ts_corr(rank_close, rank_vol, 5)
    # 4. 计算 ts_std_dev(corr_close_vol, 3) - 相关性数据在过去3天的标准差
    std_dev_corr = ts_std_dev(corr_close_vol, 3)
    # 5. 计算 rank(std_dev_corr) - 相关性标准差的排名，捕捉量价关系稳定性的异常波动
    rank_std_dev_corr = rank(std_dev_corr)

    # 第二部分: 短期市场方向与成交量趋势的结合
    # 1. 计算 ts_delta(vwap, 2) - 过去2天的VWAP变化
    delta_vwap = ts_delta(data['vwap'], 2)
    # 2. 计算 sign(delta_vwap) - VWAP变化方向的符号
    sign_delta_vwap = sign(delta_vwap)
    # 3. 计算 adv(amount, 10) - 过去10天的平均成交额
    avg_daily_amount = adv(data['amount'], 10)
    # 4. 计算 ts_rank(avg_daily_amount, 5) - 过去10天平均成交额的5天时间排名
    ts_rank_avg_amount = ts_rank(avg_daily_amount, 5)
    # 5. 计算 sign(delta_vwap) * ts_rank(avg_daily_amount, 5) - 符号与排名的乘积，衡量趋势与量能
    product_sign_vwap_ts_rank_amount = multiply(sign_delta_vwap, ts_rank_avg_amount)

    # 最终因子值计算
    # 两部分相加
    sum_parts = add(rank_std_dev_corr, product_sign_vwap_ts_rank_amount)
    # 取负值
    factor = multiply(-1, sum_parts)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
