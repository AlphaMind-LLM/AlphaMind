import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_delta, ts_std_dev, ts_decay_linear, ts_sum, signed_power, divide, add, sqrt, ts_max, ts_min, multiply, subtract

def factor_0247(data, **kwargs):
    """
    数学表达式: subtract(multiply(rank(ts_corr(ts_delta(close, 2), ts_std_dev(vwap, 10), 20)), ts_decay_linear(ts_delta(high, 5), 18)), divide(signed_power(ts_sum(vol, 7), 0.5), sqrt(add(ts_max(high, 15), ts_min(low, 15)))))
    中文描述: 该因子旨在捕捉价格波动变化与成交量加权平均价(vwap)趋势之间的相关性，并评估短期成交量对长期价格区间的相对强度。前半部分通过计算收盘价2日变化量与vwap10日标准差的20日相关性排名，并进行线性衰减，旨在识别在vwap波动性增加时，收盘价是否依然保持趋势，从而捕捉动量或趋势延续信号。后半部分计算过去7日成交量总和的0.5次幂，并除以过去15日最高价与最低价之和的平方根，旨在衡量短期成交量活跃度对长期价格区间支撑或压力的影响。因子值越高，可能表明股票在价格波动背景下仍显示出强劲的向上动量或趋势延续性，且短期成交量相对长期价格区间的强度处于相对较低水平，意味着市场情绪更加冷静或上涨趋势更具持续性。适用于：1. 捕捉价格重心在波动背景下的趋势延续性，用于动量策略。2. 评估成交量与价格区间的相对关系，辅助判断买卖力量的平衡。3. 结合其他波动率因子，识别“冷静上涨”或“平静下跌”的股票。
    """
    # 前半部分：捕捉波动与趋势的相关性及动量
    # 收盘价2日变化量
    close_delta_2 = ts_delta(data['close'], d=2)
    # vwap的10日标准差
    vwap_std_dev_10 = ts_std_dev(data['vwap'], d=10)
    # 收盘价变化与vwap标准差的20日相关性
    corr_close_vwap_std = ts_corr(close_delta_2, vwap_std_dev_10, d=20)
    # 相关性排名
    rank_corr = rank(corr_close_vwap_std)
    # 最高价5日变化的线性衰减
    high_delta_5 = ts_delta(data['high'], d=5)
    decay_linear_high_delta = ts_decay_linear(high_delta_5, d=18)

    # 将排名后的相关性与衰减后的最高价变化相乘
    part1 = multiply(rank_corr, decay_linear_high_delta)

    # 后半部分：评估短期成交量与长期价格区间的相对强度
    # 过去7日成交量总和
    ts_sum_vol_7 = ts_sum(data['vol'], d=7)
    # 成交量总和的0.5次幂（平方根）
    power_vol = signed_power(ts_sum_vol_7, 0.5)
    
    # 过去15日最高价与最低价之和
    high_low_sum_15 = add(ts_max(data['high'], d=15), ts_min(data['low'], d=15))
    # 求和的平方根
    sqrt_high_low_sum = sqrt(high_low_sum_15)
    
    # 后半部分比值
    part2 = divide(power_vol, sqrt_high_low_sum)

    # 最终因子：前半部分减去后半部分
    factor = subtract(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()