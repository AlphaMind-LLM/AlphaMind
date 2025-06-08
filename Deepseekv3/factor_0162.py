import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from Deepseekv3.operators import ts_delay, ts_min, subtract, divide, indneutralize, ts_sum, signed_power, ts_corr, ts_delta, ts_decay_linear, rank, ts_arg_max, multiply


def factor_0162(data, **kwargs):
    # Component 1: 修改自上次的因子，捕获短期价格动量与波动率
    # (indneutralize(divide(subtract(returns, ts_delay(returns, 1)), ts_std_dev(returns, 20)), data['industry']) / (ts_decay_linear(rank(ts_corr(vwap, ts_delta(high, 1), 60)), 20))) 调整为：
    # (indneutralize(divide(subtract(close, ts_delay(close, 20)), ts_min(close, 20)), data['industry']) / ts_decay_linear(rank(ts_corr(vwap, ts_delta(high, 1), 60)), 20))
    # 这是基于反馈，引入更明确的价格变动幅度与历史低点的比较，同时维持量价相关性的考量
    returns_adjusted = subtract(data['close'], ts_delay(data['close'], 20))
    min_close_20 = ts_min(data['close'], 20)
    # 防止除数为零，对min_close_20进行修正，例如加一个很小的常数或者进行填充
    min_close_20 = min_close_20.replace(0, 1e-6) # 避免除以0，这是一个简单处理，实际应用可能需要更复杂的平滑或条件判断
    momentum_part_raw = divide(returns_adjusted, min_close_20)
    momentum_part = indneutralize(momentum_part_raw, data['industry'])

    corr_vwap_high_delta = ts_corr(data['vwap'], ts_delta(data['high'], 1), 60)
    rank_corr_vwap_high_delta = rank(corr_vwap_high_delta)
    decay_rank_corr = ts_decay_linear(rank_corr_vwap_high_delta, 20)
    # 防止除数为零
    decay_rank_corr = decay_rank_corr.replace(0, 1e-6) # 避免除以0
    
    comp1 = divide(momentum_part, decay_rank_corr)

    # Component 2: 引入 factor_0047 的短期动量与长期波动率比率
    delta_close = ts_delta(data['close'], 1)
    delay_close = ts_delay(data['close'], 1)
    delta_delay_close = ts_delta(delay_close, 1)
    corr_delta = ts_corr(delta_close, delta_delay_close, 250)
    # 避免除数为零
    data_close_filtered = data['close'].replace(0, 1e-6)
    temp_0047_numerator = divide(multiply(corr_delta, delta_close), data_close_filtered)
    
    divide_delta_delay = divide(delta_close, delay_close.replace(0, 1e-6))
    power_divide_delta_delay = signed_power(divide_delta_delay, 2)
    sum_power = ts_sum(power_divide_delta_delay, 250)
    # 避免除数为零
    sum_power = sum_power.replace(0, 1e-6)
    comp2 = divide(temp_0047_numerator, sum_power)

    # Component 3: 引入 factor_0056 的价格偏离VWAP的线性衰减排名反向指标
    close_minus_vwap = subtract(data['close'], data['vwap'])
    ts_arg_max_close = ts_arg_max(data['close'], 30)
    rank_ts_arg_max_close = rank(ts_arg_max_close)
    ts_decay_linear_rank_ts_arg_max_close = ts_decay_linear(rank_ts_arg_max_close, 2)
    # 避免除数为零
    ts_decay_linear_rank_ts_arg_max_close = ts_decay_linear_rank_ts_arg_max_close.replace(0, 1e-6)
    
    division_result_0056 = divide(close_minus_vwap, ts_decay_linear_rank_ts_arg_max_close)
    multiplication_result_0056 = multiply(1, division_result_0056)
    comp3 = subtract(0, multiplication_result_0056)

    # Combine all components (Summation as a way of combining different signals)
    factor = comp1.add(comp2).add(comp3)
    
    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()