import inspect
import os
import sys
paren_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(paren_dir)
from operators import rank, ts_decay_linear, ts_corr, multiply, add, abs, subtract, ts_rank, adv

def factor_0331(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(rank(close), rank(vol), 10), 5)) * -1) + ts_rank(ts_decay_linear(abs(subtract(rank(vwap), rank(adv20))), 7), 5)

    中文描述: VolPriceMomentumDeviationFactor（成交量价格动量偏离因子）旨在捕捉成交量与价格之间的短期相关性变化以及成交量加权平均价相对于平均成交额的偏离程度。该因子结合了以下两部分：

    1.  **量价相关性动量 (第一部分):** 计算过去10天内收盘价排名与成交量排名的相关性，然后对该相关性进行5天线性衰减加权，并对结果进行横截面排名，最后取负。这部分借鉴了 factor_0015 和 factor_0016 中对量价关系和排名处理的思路。负值意味着如果近期收盘价排名和成交量排名呈负相关（例如，价格上涨但成交量排名下降，或价格下跌但成交量排名上升），且这种负相关在所有股票中排名靠前，则因子值较高。这可能预示着潜在的量价背离，可能导致趋势反转。

    2.  **VWAP与ADV偏离波动性 (第二部分):** 计算VWAP排名与20日平均成交量（ADV20）排名之间差值的绝对值，然后对该绝对值进行7天线性衰减加权，并对结果进行5天时间序列排名。这部分受 factor_0065 和 factor_0070 关于价格偏离和波动性处理的启发。VWAP反映了实际交易成本，而ADV20反映了市场活跃度。VWAP排名与ADV20排名之间的大幅绝对偏离，可能意味着价格与市场活跃度存在异常的匹配或不匹配，结合线性衰减和时间序列排名，旨在捕捉这种异常偏离的短期波动和强度。例如，如果股票的VWAP在市场中排名很高，但其平均成交量却排名很低，这可能暗示一种不健康的上涨或潜在的流动性问题。

    该因子通过上述两个部分的组合，试图识别那些在近期出现量价背离迹象，同时价格与市场活跃度存在异常匹配的股票。高因子值可能预示着该股票短期内存在纠正或反转的动能。

    应用场景：
    *   **反转策略：** 寻找那些因子值较高，可能由于量价背离或价格活跃度异常而面临短期反转机会的股票。
    *   **风险预警：** 极端高值可能提示股票存在潜在的交易失衡或流动性问题，应结合其他因素审慎判断。
    *   **辅助选股：** 作为多因子模型中的一个组成部分，与其他因子结合使用，以捕捉更复杂的市场信号。
    """

    # 第一部分：量价相关性动量
    # 1. 计算 rank(close) 和 rank(vol)
    rank_close = rank(data['close'])
    rank_vol = rank(data['vol'])

    # 2. 计算 ts_corr(rank(close), rank(vol), 10)
    ts_corr_rank_close_rank_vol = ts_corr(rank_close, rank_vol, 10)

    # 3. 计算 ts_decay_linear(ts_corr(rank(close), rank(vol), 10), 5)
    ts_decay_linear_corr = ts_decay_linear(ts_corr_rank_close_rank_vol, 5)

    # 4. 计算 rank(ts_decay_linear(ts_corr(rank(close), rank(vol), 10), 5))
    rank_ts_decay_linear_corr = rank(ts_decay_linear_corr)

    # 5. 计算 (rank(ts_decay_linear(ts_corr(rank(close), rank(vol), 10), 5)) * -1)
    part1 = multiply(rank_ts_decay_linear_corr, -1)

    # 第二部分：VWAP与ADV偏离波动性
    # 1. 计算 adv20
    adv20 = adv(data['vol'], 20)

    # 2. 计算 rank(vwap) 和 rank(adv20)
    rank_vwap = rank(data['vwap'])
    rank_adv20 = rank(adv20)

    # 3. 计算 subtract(rank(vwap), rank(adv20))
    delta_vwap_adv20 = subtract(rank_vwap, rank_adv20)

    # 4. 计算 abs(subtract(rank(vwap), rank(adv20)))
    abs_delta_vwap_adv20 = abs(delta_vwap_adv20)

    # 5. 计算 ts_decay_linear(abs(subtract(rank(vwap), rank(adv20))), 7)
    ts_decay_linear_deviation = ts_decay_linear(abs_delta_vwap_adv20, 7)

    # 6. 计算 ts_rank(ts_decay_linear(abs(subtract(rank(vwap), rank(adv20))), 7), 5)
    part2 = ts_rank(ts_decay_linear_deviation, 5)

    # 组合两部分
    factor = add(part1, part2)

    # 清理中间变量
    del rank_close
    del rank_vol
    del ts_corr_rank_close_rank_vol
    del ts_decay_linear_corr
    del rank_ts_decay_linear_corr
    del part1
    del adv20
    del rank_vwap
    del rank_adv20
    del delta_vwap_adv20
    del abs_delta_vwap_adv20
    del ts_decay_linear_deviation
    del part2

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
