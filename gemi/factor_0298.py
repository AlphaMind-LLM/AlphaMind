import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import log, ts_delta, rank, add, divide, ts_corr, multiply, ts_rank

def factor_0298(data, **kwargs):
    # Part 1: ((-1 * ts_corr(rank(ts_delta(log(volume), 5)), rank(divide(add(close, open), 2)), 10))
    # 1.1 Calculate log(volume)
    log_volume = log(data['vol'])
    # 1.2 Calculate ts_delta(log(volume), 5)
    ts_delta_log_volume = ts_delta(log_volume, 5)
    # 1.3 Calculate rank(ts_delta(log(volume), 5))
    rank_ts_delta_log_volume = rank(ts_delta_log_volume, rate = 2)
    # 1.4 Calculate (close + open)
    close_plus_open = add(data['close'], data['open'])
    # 1.5 Calculate divide((close + open), 2) (daily average price)
    daily_avg_price = divide(close_plus_open, 2)
    # 1.6 Calculate rank(divide(add(close, open), 2))
    rank_daily_avg_price = rank(daily_avg_price, rate = 2)
    # 1.7 Calculate ts_corr(rank(ts_delta(log(volume), 5)), rank(divide(add(close, open), 2)), 10)
    corr_vol_price_trend = ts_corr(rank_ts_delta_log_volume, rank_daily_avg_price, 10)
    # 1.8 Calculate -1 * ...
    part1_result = multiply(-1, corr_vol_price_trend)

    # Part 2: rank(ts_corr(high, ts_rank(amount, 7), 5))
    # 2.1 Calculate ts_rank(amount, 7)
    ts_rank_amount = ts_rank(data['amount'], 7)
    # 2.2 Calculate ts_corr(high, ts_rank(amount, 7), 5)
    corr_high_amount_rank = ts_corr(data['high'], ts_rank_amount, 5)
    # 2.3 Calculate rank(ts_corr(high, ts_rank(amount, 7), 5))
    part2_result = rank(corr_high_amount_rank, rate = 2)

    # Final Factor: Part1 * Part2
    factor = multiply(part1_result, part2_result)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()