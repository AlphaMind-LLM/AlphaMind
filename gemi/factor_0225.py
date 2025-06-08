import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_corr, ts_sum, ts_decay_linear, ts_rank, ts_delta, adv, log, reverse, multiply

def factor_0225(data, **kwargs):
    """
    数学表达式: ((ts_rank(ts_decay_linear(ts_corr(rank(ts_log(vwap)), ts_sum(adv(vol, 40), 60), 15.0), 10.0), 20.0) - ts_rank(ts_decay_linear(ts_delta(rank(reverse(close)), 5.0), 15.0), 25.0))) * -1)
    中文描述: 该因子旨在捕捉融合了成交额加权平均价(vwap)与成交量趋势的价格动量信号，并结合了反向收盘价变化。第一部分：计算成交额加权平均价(vwap)的自然对数排名与近期长期平均成交额总和（过去60天内40天平均成交量的总和）的相关性，然后对该相关性进行线性衰减和排名。这部分试图识别Vwap与长期成交量趋势的共振关系。第二部分：计算反向收盘价（即-close）的排名后在过去5天的变化量，再对该变化量进行线性衰减和排名。这部分旨在捕捉短期价格反转的信号。最终因子是第一部分的排名减去第二部分的排名，并乘以-1。该因子结合了价格动量、成交量趋势以及短期反转信号，试图更全面地描述市场情绪和资金流动对价格的影响。适用于量化选股，通过因子值高低选择潜在上涨股票；也可用于市场情绪分析和资产配置。
    """

    # First part calculation:
    # 1. Calculate ts_log(vwap)
    ts_log_vwap = log(data['vwap'])

    # 2. Calculate rank(ts_log(vwap))
    rank_ts_log_vwap = rank(ts_log_vwap)

    # 3. Calculate adv(vol, 40)
    adv40_vol = adv(data['vol'], d=40)

    # 4. Calculate ts_sum(adv(vol, 40), 60)
    ts_sum_adv_vol = ts_sum(adv40_vol, d=60)

    # 5. Calculate ts_corr(rank(ts_log(vwap)), ts_sum(adv(vol, 40), 60), 15.0)
    ts_corr_part1 = ts_corr(rank_ts_log_vwap, ts_sum_adv_vol, d=15)

    # 6. Calculate ts_decay_linear(ts_corr_part1, 10.0)
    ts_decay_linear_part1 = ts_decay_linear(ts_corr_part1, d=10)

    # 7. Calculate ts_rank(ts_decay_linear_part1, 20.0)
    rank_expr1 = ts_rank(ts_decay_linear_part1, d=20)

    # Second part calculation:
    # 1. Calculate reverse(close)
    reverse_close = reverse(data['close'])

    # 2. Calculate rank(reverse(close))
    rank_reverse_close = rank(reverse_close)

    # 3. Calculate ts_delta(rank(reverse(close)), 5.0)
    ts_delta_part2 = ts_delta(rank_reverse_close, d=5)

    # 4. Calculate ts_decay_linear(ts_delta_part2, 15.0)
    ts_decay_linear_part2 = ts_decay_linear(ts_delta_part2, d=15)

    # 5. Calculate ts_rank(ts_decay_linear_part2, 25.0)
    rank_expr2 = ts_rank(ts_decay_linear_part2, d=25)

    # Final factor calculation:
    factor = multiply((rank_expr1 - rank_expr2), -1)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
