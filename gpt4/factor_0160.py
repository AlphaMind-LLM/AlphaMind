import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_sum, ts_delta, subtract, multiply, add

def factor_0160(data, **kwargs):
    """
    数学表达式: (-1 * rank(ts_corr(rank(ts_delta(close, 1)), rank(ts_sum(vol, 5)), 20))) + (0.5 * rank(ts_delta(vwap, 9)))
    中文描述: 该因子旨在捕捉价格趋势变化与成交量变动之间的相关性，并结合成交量加权平均价的趋势，以识别市场情绪和动量。前半部分借鉴了factor_0080和factor_0029中对rank和ts_corr的应用，通过计算收盘价1日变化量的排序与过去5日成交量总和的排序之间的20日相关性，并对其进行负向排序，旨在识别放量上涨或缩量下跌的趋势反转信号（相关性越强，负向排序后值越小，代表潜在的反转强度越大）。后半部分借鉴了factor_0052中对ts_delta的应用，通过计算成交量加权平均价在9日的趋势变化，并进行排序，以捕捉短期价格重心的变动。两者结合，试图在量价关系中寻找动量和反转的交叉信号。参数说明：ts_delta(close, 1)表示收盘价的1日变化，ts_sum(vol, 5)表示过去5日成交量总和，ts_corr(..., 20)表示20日相关性窗口，ts_delta(vwap, 9)表示vwap的9日变化。
    """

    # Factor 0080 和 0029 的启发：量价相关性与Trend Reversal
    # 计算收盘价的1日变化量
    close_delta_1 = ts_delta(data['close'], d=1)
    # 对收盘价变化量进行排序
    rank_close_delta_1 = rank(close_delta_1)

    # 计算过去5天的成交量总和
    ts_sum_vol_5 = ts_sum(data['vol'], d=5)
    # 对过去5天成交量总和进行排序
    rank_ts_sum_vol_5 = rank(ts_sum_vol_5)

    # 计算收盘价变化量排名与成交量总和排名之间的20日相关性
    corr_rank_price_vol = ts_corr(rank_close_delta_1, rank_ts_sum_vol_5, d=20)
    # 对相关性进行排序并取负，以便捕捉可能的反转信号
    part1 = multiply(-1, rank(corr_rank_price_vol))

    # Factor 0052 的启发：价格重心变化
    # 计算vwap在9个周期内的变化
    vwap_delta_9 = ts_delta(data['vwap'], d=9)
    # 对vwap变化进行排序
    part2 = multiply(0.5, rank(vwap_delta_9))

    # 结合两个部分
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()